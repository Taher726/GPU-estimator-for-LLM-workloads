"""Tests for src/core/calc/performance.py (and its glue with memory/workload).

Run from the repo root:   pytest -v test_performance.py

Models, GPUs and workloads are plain SimpleNamespace stubs, so these tests do
not depend on the GPU catalog or on how ModelSpec is constructed. The JSON
data tests are skipped if the model files cannot be found under src/.

Reference model used in most tests: Llama 3.1 8B in FP16
    weights  = 8B x 2 bytes           = 16 GB
    KV/token = 2 x 32 x 8 x 128 x 2   = 131072 bytes (128 KiB)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.calc import performance as perf
from src.core.calc.hardware import effective_bandwidth_gbs
from src.core.calc.memory import kv_cache_per_token, weights_gb
from src.core.calc.workload import resolve_concurrency
from src.core.constants import BYTES_PER_PARAM, DEFAULT_MAX_NUM_SEQS, GB

LLAMA_KV_BYTES = 2 * 32 * 8 * 128 * 2  # 131072


# --------------------------------------------------------------------------- #
# Stubs
# --------------------------------------------------------------------------- #
def make_model(**kw) -> SimpleNamespace:
    """Llama 3.1 8B by default; override any field."""
    base = dict(
        id="llama3_1_8b", layers=32, kv_heads=8, head_dim=128, hidden_size=4096,
        max_ctx=131072, mla_ratio=1.0, params_b=8.0, active_params_b=8.0,
        is_moe=False, experts=0, experts_per_token=0,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def make_moe(**kw) -> SimpleNamespace:
    base = dict(id="toy_moe", params_b=100.0, active_params_b=20.0,
                is_moe=True, experts=64, experts_per_token=6)
    base.update(kw)
    return make_model(**base)


def make_gpu(**kw) -> SimpleNamespace:
    """A100-80GB-like with NVLink. Set nvlink_gbs=None for a PCIe card."""
    base = dict(id="test_gpu", tflops_bf16=312.0, tflops_int8=624.0,
                tflops_fp8=None, bandwidth_gbs=2039.0, bw_utilization=None,
                nvlink_gbs=600.0)
    base.update(kw)
    return SimpleNamespace(**base)


def make_workload(**kw) -> SimpleNamespace:
    base = dict(input_tokens=1000, output_tokens=500, prefix_hit_rate=0.0,
                ttft_target_s=None, tpot_target_s=None,
                users=None, rps=None, active_ratio=0.1)
    base.update(kw)
    return SimpleNamespace(**base)


# --------------------------------------------------------------------------- #
# memory.kv_cache_per_token (the signature that used to crash)
# --------------------------------------------------------------------------- #
class TestKvCachePerToken:
    def test_llama_value(self):
        assert kv_cache_per_token(32, 8, 128, 2.0) == LLAMA_KV_BYTES

    def test_four_argument_call_still_works(self):
        # backward compatibility: mla_ratio defaults to 1.0 (no compression)
        assert kv_cache_per_token(32, 8, 128, 2.0) == kv_cache_per_token(32, 8, 128, 2.0, 1.0)

    def test_mla_ratio_scales_linearly(self):
        full = kv_cache_per_token(61, 128, 128, 2.0)
        assert kv_cache_per_token(61, 128, 128, 2.0, 0.0176) == pytest.approx(full * 0.0176)

    def test_deepseek_v3_is_about_576_values_per_layer(self):
        # 512 latent + 64 rope = 576 values per layer, 2 bytes each
        per_token = kv_cache_per_token(61, 128, 128, 2.0, 0.0176)
        assert per_token == pytest.approx(61 * 576 * 2, rel=0.01)

    def test_kv_per_token_wrapper_uses_model_fields(self):
        assert perf.kv_per_token(make_model()) == LLAMA_KV_BYTES
        mla = make_model(layers=61, kv_heads=128, mla_ratio=0.0176)
        assert perf.kv_per_token(mla) == pytest.approx(61 * 576 * 2, rel=0.01)

    def test_kv_bytes_fp8_halves_cache(self):
        assert perf.kv_per_token(make_model(), kv_bytes=1.0) == LLAMA_KV_BYTES / 2


# --------------------------------------------------------------------------- #
# peak_flops
# --------------------------------------------------------------------------- #
class TestPeakFlops:
    @pytest.mark.parametrize("dtype", ["fp16", "bf16", "int8", "int4"])
    def test_non_fp8_uses_bf16_peak(self, dtype):
        assert perf.peak_flops(make_gpu(), dtype) == 312e12

    def test_fp8_uses_fp8_rate_when_gpu_has_it(self):
        g = make_gpu(tflops_bf16=989.0, tflops_fp8=1979.0)
        assert perf.peak_flops(g, "fp8") == 1979e12

    def test_fp8_ignored_if_not_above_bf16(self):
        g = make_gpu(tflops_fp8=100.0)  # data error: lower than bf16
        assert perf.peak_flops(g, "fp8") == 312e12

    def test_fp8_on_gpu_without_fp8_falls_back_to_bf16(self):
        assert perf.peak_flops(make_gpu(), "fp8") == 312e12


# --------------------------------------------------------------------------- #
# KV sharding and TP communication
# --------------------------------------------------------------------------- #
class TestParallelism:
    def test_kv_shard_dense(self):
        m = make_model(kv_heads=8)
        assert perf.kv_shard_factor(m, 1) == 1
        assert perf.kv_shard_factor(m, 4) == 4
        assert perf.kv_shard_factor(m, 8) == 8
        assert perf.kv_shard_factor(m, 16) == 8  # capped: cache duplicated beyond kv_heads

    def test_kv_shard_mla_is_replicated(self):
        m = make_model(kv_heads=128, mla_ratio=0.0176)
        assert all(perf.kv_shard_factor(m, tp) == 1 for tp in (1, 2, 8))

    def test_comm_is_zero_for_tp1(self):
        assert perf.tp_comm_time_s(make_model(), make_gpu(), 1, tokens=64) == 0.0

    def test_comm_grows_with_tokens(self):
        m, g = make_model(), make_gpu()
        small = perf.tp_comm_time_s(m, g, 2, tokens=1)
        big = perf.tp_comm_time_s(m, g, 2, tokens=4096)
        assert 0 < small < big

    def test_nvlink_faster_than_pcie(self):
        m = make_model()
        nv = perf.tp_comm_time_s(m, make_gpu(nvlink_gbs=600.0), 2, tokens=1024)
        pc = perf.tp_comm_time_s(m, make_gpu(nvlink_gbs=None), 2, tokens=1024)
        assert nv < pc


# --------------------------------------------------------------------------- #
# TP sizing and replica scaling
# --------------------------------------------------------------------------- #
class TestTpSizesAndReplicas:
    def test_llama_valid_tp_sizes(self):
        # 32 attention heads, 8 KV heads -> divisors of both, up to 8 GPUs
        assert perf.valid_tp_sizes(make_model(), 8) == [1, 2, 4, 8]

    def test_deepseek_like_mla_valid_tp_sizes(self):
        m = make_model(layers=61, kv_heads=128, mla_ratio=0.0176, query_heads=128)
        assert perf.valid_tp_sizes(m, 8) == [1, 2, 4, 8]

    def test_replicas_needed_rounds_up(self):
        assert perf.replicas_needed(1000, 300) == 4
        assert perf.replicas_needed(600, 300) == 2

    def test_replicas_needed_rejects_non_positive(self):
        with pytest.raises(ValueError):
            perf.replicas_needed(0, 300)
        with pytest.raises(ValueError):
            perf.replicas_needed(1000, 0)


# --------------------------------------------------------------------------- #
# MoE parameter read
# --------------------------------------------------------------------------- #
class TestParamsReadPerStep:
    def test_dense_reads_everything(self):
        assert perf.params_read_per_step_b(make_model(), batch=1) == 8.0
        assert perf.params_read_per_step_b(make_model(), batch=512) == 8.0

    def test_moe_batch1_reads_active_params(self):
        assert perf.params_read_per_step_b(make_moe(), 1) == pytest.approx(20.0)

    def test_moe_large_batch_reads_all_params(self):
        assert perf.params_read_per_step_b(make_moe(), 100_000) == pytest.approx(100.0)

    def test_moe_read_is_monotonic_and_bounded(self):
        m = make_moe()
        vals = [perf.params_read_per_step_b(m, b) for b in (1, 2, 4, 16, 64, 256)]
        assert vals == sorted(vals)
        assert all(m.active_params_b - 1e-9 <= v <= m.params_b + 1e-9 for v in vals)

    def test_moe_with_k_equal_E_is_treated_as_dense(self):
        m = make_moe(experts=8, experts_per_token=8)
        assert perf.params_read_per_step_b(m, 1) == m.params_b


# --------------------------------------------------------------------------- #
# Decode: the roofline sanity test
# --------------------------------------------------------------------------- #
class TestDecodeStep:
    CTX = 1250  # 1000 in + 500 out / 2

    def test_batch1_is_memory_bound_and_matches_roofline(self):
        m, g = make_model(), make_gpu()
        s = perf.decode_step(m, g, tp=1, batch=1, ctx_len=self.CTX)
        weights_bytes = weights_gb(8.0, BYTES_PER_PARAM["fp16"]) * GB
        expected = (weights_bytes + self.CTX * LLAMA_KV_BYTES) / (effective_bandwidth_gbs(g) * GB)
        assert s.bottleneck == "memory"
        assert s.mem_s == pytest.approx(expected)
        assert s.comm_s == 0.0
        assert s.tpot_s == pytest.approx(s.mem_s)

    def test_batch64_still_memory_bound_but_slower(self):
        m, g = make_model(), make_gpu()
        s1 = perf.decode_step(m, g, 1, 1, self.CTX)
        s64 = perf.decode_step(m, g, 1, 64, self.CTX)
        assert s64.bottleneck == "memory"
        # KV read at batch 64 is ~10.5 GB on top of 16 GB of weights -> ~1.6x
        assert 1.4 < s64.tpot_s / s1.tpot_s < 1.9
        # but throughput per sequence stays far better than 64 separate decodes
        assert 64 / s64.tpot_s > 20 * (1 / s1.tpot_s)

    def test_tpot_never_decreases_with_batch(self):
        m, g = make_model(), make_gpu()
        t = [perf.decode_step(m, g, 1, b, self.CTX).tpot_s for b in (1, 4, 16, 64, 256)]
        assert t == sorted(t)

    def test_tp2_halves_memory_time_for_gqa_model(self):
        m, g = make_model(), make_gpu()
        s1 = perf.decode_step(m, g, 1, 1, self.CTX)
        s2 = perf.decode_step(m, g, 2, 1, self.CTX)
        assert s2.mem_s == pytest.approx(s1.mem_s / 2)
        assert s2.comm_s > 0

    def test_very_large_batch_becomes_compute_bound(self):
        s = perf.decode_step(make_model(), make_gpu(), 1, 4096, ctx_len=128)
        assert s.bottleneck == "compute"
        assert s.compute_s > s.mem_s

    def test_longer_context_costs_more(self):
        m, g = make_model(), make_gpu()
        short = perf.decode_step(m, g, 1, 32, 500).tpot_s
        long_ = perf.decode_step(m, g, 1, 32, 8000).tpot_s
        assert long_ > short

    def test_mla_model_has_much_smaller_kv_read(self):
        g = make_gpu()
        mha = make_model(layers=61, kv_heads=128, mla_ratio=1.0)
        mla = make_model(layers=61, kv_heads=128, mla_ratio=0.0176)
        a = perf.decode_step(mha, g, 1, 64, 4000)
        b = perf.decode_step(mla, g, 1, 64, 4000)
        assert b.mem_s < a.mem_s

    @pytest.mark.skipif("fp8" not in BYTES_PER_PARAM, reason="fp8 not in BYTES_PER_PARAM")
    def test_fp8_weights_are_read_faster_than_fp16(self):
        m, g = make_model(), make_gpu()
        t16 = perf.decode_step(m, g, 1, 1, self.CTX, dtype="fp16").mem_s
        t8 = perf.decode_step(m, g, 1, 1, self.CTX, dtype="fp8").mem_s
        assert t8 < t16

    def test_tuple_form_matches_dataclass(self):
        m, g = make_model(), make_gpu()
        s = perf.decode_step(m, g, 2, 8, self.CTX)
        assert perf.decode_step_times(m, g, 2, 8, self.CTX) == (s.mem_s, s.compute_s, s.comm_s)


class TestCriticalBatch:
    def test_short_context_has_a_crossover(self):
        m, g = make_model(), make_gpu()
        b = perf.critical_batch_size(m, g, 1, ctx_len=128)
        assert isinstance(b, int) and b > 1
        assert perf.decode_step(m, g, 1, b, 128).compute_s >= perf.decode_step(m, g, 1, b, 128).mem_s
        assert perf.decode_step(m, g, 1, b - 1, 128).bottleneck == "memory"

    def test_huge_context_is_never_compute_bound(self):
        assert perf.critical_batch_size(make_model(), make_gpu(), 1, ctx_len=131072) is None


# --------------------------------------------------------------------------- #
# Prefill
# --------------------------------------------------------------------------- #
class TestPrefill:
    def test_matches_flops_formula_without_attention(self):
        m, g = make_model(), make_gpu()
        t = perf.prefill_time_s(m, g, 1, 1000, include_attention=False)
        from src.core.constants import MFU
        expected = 2 * 8e9 * 1000 / (perf.peak_flops(g, "fp16") * MFU)
        assert t == pytest.approx(expected)

    def test_attention_term_adds_time(self):
        m, g = make_model(), make_gpu()
        with_attn = perf.prefill_time_s(m, g, 1, 8000, include_attention=True)
        without = perf.prefill_time_s(m, g, 1, 8000, include_attention=False)
        assert with_attn > without

    def test_longer_prompt_takes_longer(self):
        m, g = make_model(), make_gpu()
        t = [perf.prefill_time_s(m, g, 1, n) for n in (100, 1000, 10_000)]
        assert t == sorted(t) and len(set(t)) == 3

    def test_prefix_cache_helps_but_is_not_free(self):
        m, g = make_model(), make_gpu()
        full = perf.prefill_time_s(m, g, 1, 4000, prefix_hit_rate=0.0)
        half = perf.prefill_time_s(m, g, 1, 4000, prefix_hit_rate=0.5)
        most = perf.prefill_time_s(m, g, 1, 4000, prefix_hit_rate=0.9)
        assert most < half < full
        assert most > 0.1 * full  # new tokens still attend to the cached prefix

    def test_invalid_prefix_hit_rate_raises(self):
        with pytest.raises(ValueError):
            perf.prefill_time_s(make_model(), make_gpu(), 1, 1000, prefix_hit_rate=1.0)

    def test_tp2_is_faster_on_long_prompt_with_nvlink(self):
        m, g = make_model(), make_gpu()
        assert perf.prefill_time_s(m, g, 2, 8000) < perf.prefill_time_s(m, g, 1, 8000)


# --------------------------------------------------------------------------- #
# Queueing and SLO
# --------------------------------------------------------------------------- #
class TestQueueingAndSlo:
    def test_queueing_factor_values(self):
        assert perf.queueing_factor(0.0) == pytest.approx(1.0)
        assert perf.queueing_factor(0.5) == pytest.approx(2.0)
        assert perf.queueing_factor(0.9) == pytest.approx(10.0)

    def test_queueing_factor_is_clipped(self):
        assert perf.queueing_factor(0.95) == pytest.approx(20.0)
        assert perf.queueing_factor(1.5) == pytest.approx(20.0)
        assert perf.queueing_factor(-1.0) == pytest.approx(1.0)

    def test_meets_slo_passes_without_targets(self):
        p = SimpleNamespace(ttft_s=5.0, tpot_s=1.0)
        ok, problems = perf.meets_slo(p, make_workload())
        assert ok and problems == []

    def test_meets_slo_reports_each_violation(self):
        p = SimpleNamespace(ttft_s=0.8, tpot_s=0.05)
        ok, problems = perf.meets_slo(p, make_workload(ttft_target_s=0.5, tpot_target_s=0.04))
        assert not ok and len(problems) == 2
        assert any("TTFT" in s for s in problems) and any("TPOT" in s for s in problems)

    def test_meets_slo_accepts_exact_target(self):
        p = SimpleNamespace(ttft_s=0.5, tpot_s=0.04)
        ok, _ = perf.meets_slo(p, make_workload(ttft_target_s=0.5, tpot_target_s=0.04))
        assert ok


# --------------------------------------------------------------------------- #
# estimate_performance
# --------------------------------------------------------------------------- #
class TestEstimatePerformance:
    def test_consistency_of_derived_fields(self):
        m, g, w = make_model(), make_gpu(), make_workload()
        r = perf.estimate_performance(m, g, 1, w, batch=8)
        assert r.batch == 8
        assert r.throughput_tok_s == pytest.approx(8 / r.tpot_s)
        assert r.e2e_latency_s == pytest.approx(r.ttft_s + w.output_tokens * r.tpot_s)
        assert r.prefill_time_s == pytest.approx(r.ttft_s)
        assert r.bottleneck in ("memory", "compute")

    def test_batch1_vs_batch64_matches_the_sanity_test(self):
        m, g, w = make_model(), make_gpu(), make_workload()
        r1 = perf.estimate_performance(m, g, 1, w, batch=1)
        r64 = perf.estimate_performance(m, g, 1, w, batch=64)
        assert r1.bottleneck == r64.bottleneck == "memory"
        assert r64.tpot_s > r1.tpot_s
        assert r64.decode_mem_time_s > r1.decode_mem_time_s
        assert r64.throughput_tok_s > 20 * r1.throughput_tok_s

    @pytest.mark.parametrize("tp,batch", [(0, 1), (1, 0), (-1, 4)])
    def test_invalid_tp_or_batch(self, tp, batch):
        with pytest.raises(ValueError):
            perf.estimate_performance(make_model(), make_gpu(), tp, make_workload(), batch)

    def test_unknown_dtype_raises(self):
        with pytest.raises(ValueError, match="Unknown dtype"):
            perf.estimate_performance(make_model(), make_gpu(), 1, make_workload(), 1, dtype="fp3")

    def test_warning_context_exceeded(self):
        m = make_model(max_ctx=1000)
        r = perf.estimate_performance(m, make_gpu(), 1, make_workload(), 1)
        assert any("exceeds the model context" in w for w in r.warnings)

    def test_warning_tp_over_pcie(self):
        r = perf.estimate_performance(make_model(), make_gpu(nvlink_gbs=None), 2, make_workload(), 1)
        assert any("PCIe" in w for w in r.warnings)

    def test_no_pcie_warning_with_nvlink_or_tp1(self):
        r1 = perf.estimate_performance(make_model(), make_gpu(nvlink_gbs=None), 1, make_workload(), 1)
        r2 = perf.estimate_performance(make_model(), make_gpu(), 2, make_workload(), 1)
        assert not any("PCIe" in w for w in r1.warnings + r2.warnings)

    def test_warning_kv_duplicated_when_tp_exceeds_kv_heads(self):
        r = perf.estimate_performance(make_model(kv_heads=8), make_gpu(), 16, make_workload(), 1)
        assert any("duplicated" in w for w in r.warnings)

    def test_no_kv_duplication_warning_for_mla(self):
        m = make_model(kv_heads=1, mla_ratio=0.5625)
        r = perf.estimate_performance(m, make_gpu(), 8, make_workload(), 1)
        assert not any("duplicated" in w for w in r.warnings)

    def test_utilisation_inflates_ttft_and_warns(self):
        m, g, w = make_model(), make_gpu(), make_workload()
        base = perf.estimate_performance(m, g, 1, w, 4)
        busy = perf.estimate_performance(m, g, 1, w, 4, utilisation=0.9)
        assert busy.ttft_s == pytest.approx(base.ttft_s * 10)
        assert busy.tpot_s == pytest.approx(base.tpot_s)  # queueing only affects TTFT
        assert any("80%" in w_ for w_ in busy.warnings)

    def test_moe_data_inconsistency_is_flagged(self):
        # active params so small that non-expert params would be negative
        bad = make_moe(params_b=100.0, active_params_b=1.0, experts=64, experts_per_token=32)
        r = perf.estimate_performance(bad, make_gpu(), 1, make_workload(), 1)
        assert any("inconsistent MoE" in w for w in r.warnings)


# --------------------------------------------------------------------------- #
# Glue with workload.resolve_concurrency
# --------------------------------------------------------------------------- #
class TestWithResolveConcurrency:
    def test_users_route_sets_batch_from_active_users(self):
        m, g = make_model(), make_gpu()
        w = make_workload(users=100, active_ratio=0.1)
        fn = perf.make_perf_fn(m, g, 1, w)
        res = resolve_concurrency(w, fn)
        assert res.batch == 10 and res.converged and not res.saturated
        assert res.perf.batch == 10
        assert res.latency_s == pytest.approx(res.perf.e2e_latency_s)

    def test_users_route_saturates_at_max_batch(self):
        m, g = make_model(), make_gpu()
        w = make_workload(users=1_000_000, active_ratio=0.5)
        res = resolve_concurrency(w, perf.make_perf_fn(m, g, 1, w))
        assert res.saturated and res.batch == DEFAULT_MAX_NUM_SEQS

    def test_rps_route_converges_and_obeys_littles_law(self):
        m, g = make_model(), make_gpu()
        w = make_workload(rps=0.5)
        res = resolve_concurrency(w, perf.make_perf_fn(m, g, 1, w))
        assert res.converged and not res.saturated
        assert res.concurrent_requests == pytest.approx(0.5 * res.latency_s)

    def test_rps_route_flags_saturation_when_demand_is_impossible(self):
        m, g = make_model(), make_gpu()
        w = make_workload(rps=10_000.0)
        res = resolve_concurrency(w, perf.make_perf_fn(m, g, 1, w))
        assert res.saturated and not res.converged

    def test_make_perf_fn_fixes_everything_but_batch(self):
        m, g, w = make_model(), make_gpu(), make_workload()
        fn = perf.make_perf_fn(m, g, 1, w)
        assert fn(4).batch == 4
        assert fn(4).tpot_s == pytest.approx(perf.estimate_performance(m, g, 1, w, 4).tpot_s)


# --------------------------------------------------------------------------- #
# Data checks across the WHOLE model catalog (skipped when src/ is absent)
# --------------------------------------------------------------------------- #
def _all_models() -> list[dict]:
    root = next((p for p in Path(__file__).resolve().parents if (p / "src").is_dir()), None)
    if root is None:
        pytest.skip("repo root with src/ not found")
    models = []
    for f in sorted((root / "src").rglob("*.json")):
        try:
            data = json.loads(f.read_text())
        except ValueError:
            continue
        if isinstance(data, list):
            models += [d for d in data if isinstance(d, dict)
                       and {"layers", "kv_heads", "head_dim"} <= d.keys()]
    if not models:
        pytest.skip("no model JSON found under src/")
    return models


# MLA latent size per model, when it differs from the usual 512 + 64 values.
MLA_VALUES_PER_LAYER: dict[str, int] = {
    "glm5_3_flash": 512,   # GLM MLA latent, no separate RoE buffer counted
    "mistral_small_4": 320, # Mistral MLA variant with a smaller latent
}


class TestModelData:
    def test_mla_ratio_means_576_values_per_layer(self):
        # ratio is relative to full MHA: ratio x 2 x kv_heads x head_dim == latent size
        bad = []
        for d in _all_models():
            r = d.get("mla_ratio")
            if r is None:
                continue
            per_layer = r * 2 * d["kv_heads"] * d["head_dim"]
            expected = MLA_VALUES_PER_LAYER.get(d["id"], 576)
            if abs(per_layer - expected) / expected > 0.02:
                bad.append(f"{d['id']}: {per_layer:.0f} values/layer (expected {expected})")
        assert not bad, "mla_ratio inconsistent with kv_heads/head_dim: " + "; ".join(bad)

    def test_every_deepseek_moe_except_moe16b_declares_mla_ratio(self):
        # Only DeepSeek MoEs are MLA; Mixtral/Qwen MoE entries are correctly non-MLA.
        missing = [d["id"] for d in _all_models()
                   if d["id"].startswith("deepseek")
                   and d.get("type") == "moe"
                   and d["id"] != "deepseek_moe_16b"
                   and d.get("mla_ratio") is None]
        assert not missing, f"DeepSeek MoE models without mla_ratio (KV cache will be overestimated): {missing}"

    def test_every_mla_model_declares_query_heads(self):
        # hidden_size // head_dim is wrong for MLA, so these models must be explicit
        missing = [d["id"] for d in _all_models()
                   if d.get("mla_ratio") is not None and "query_heads" not in d]
        assert not missing, f"MLA models without query_heads: {missing}"

    def test_loader_maps_null_mla_ratio_to_one(self):
        from src.data.models.models import MODELS
        broken = [m.id for m in MODELS.values() if not m.mla_ratio or m.mla_ratio <= 0]
        assert not broken, f"loader produced unusable mla_ratio values: {broken}"
        null_ids = {d["id"] for d in _all_models()
                    if "mla_ratio" in d and d["mla_ratio"] is None}
        for mid in sorted(null_ids):
            assert MODELS[mid].mla_ratio == 1.0, f"{mid}: null mla_ratio must load as 1.0"

    def test_original_llama3_context_is_8k(self):
        by_id = {d["id"]: d for d in _all_models()}
        for mid in ("llama3_8b", "llama3_70b"):
            if mid not in by_id:
                continue
            assert by_id[mid]["max_ctx"] == 8192, f"{mid}: 128K context arrived with Llama 3.1"

    def test_gqa_group_size_is_integral(self):
        bad = [d["id"] for d in _all_models()
               if "attention_heads" in d and d["attention_heads"] % d["kv_heads"] != 0]
        assert not bad, f"attention_heads not a multiple of kv_heads: {bad}"

    def test_sliding_window_fields_come_in_pairs(self):
        bad = []
        for d in _all_models():
            if ("local_layers" in d) != ("sliding_window" in d):
                bad.append(d["id"])
            elif "local_layers" in d and d["local_layers"] > d["layers"]:
                bad.append(d["id"])
        assert not bad, f"local_layers/sliding_window inconsistent: {bad}"