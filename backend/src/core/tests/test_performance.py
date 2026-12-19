import pytest
from src.core.calc.memory import kv_cache_per_token
from src.core.calc.performance import (
    critical_batch_size, decode_step, estimate_performance, meets_slo,
    moe_split, prefill_time_s, queueing_factor, tp_comm_time_s,
    weights_read_bytes,
)
from src.core.types import ModelSpec, Workload
from src.data.gpus import get_gpu

LLAMA_8B = ModelSpec(id="llama3_1_8b", params_b=8, layers=32, kv_heads=8,
                     head_dim=128, hidden_size=4096, max_ctx=131072)
KV = kv_cache_per_token(32, 8, 128, 2)          # 131072 B/token
A100 = get_gpu("A100-80GB")                      # 2039 GB/s, 312 TFLOPS FP16
# MBU = 0.65, MFU = 0.5 (defaults)

# Hypothetical MoE: 100B total, 20B active, 64 experts, top-8
# (consistent: non_expert 8.57B + 8 experts x 1.43B = 20B)
MOE = ModelSpec(id="moe", params_b=100, active_params_b=20, type="moe",
                experts=64, experts_per_token=8, layers=32, kv_heads=8,
                head_dim=128, hidden_size=4096, max_ctx=32768)


# ---- hand-computed decode / prefill values (Llama 3.1 8B on A100 80GB) -------
def test_decode_batch1():
    # (16e9 + 131072*1000) / (2039e9 * 0.65) = 12.17 ms
    s = decode_step(LLAMA_8B, A100, 1, 1000, KV)
    assert s.tpot_s == pytest.approx(0.01217, rel=0.01)
    assert s.bottleneck == "memory"


def test_decode_batch32():
    # (16e9 + 32*131072*2000) / 1325.35e9 = 18.40 ms ; compute = 3.28 ms
    s = decode_step(LLAMA_8B, A100, 32, 2000, KV)
    assert s.mem_s == pytest.approx(0.01840, rel=0.01)
    assert s.compute_s == pytest.approx(0.00328, rel=0.01)
    assert s.bottleneck == "memory"


def test_prefill_1000_tokens():
    # 2*8e9*1000 / (312e12*0.5) = 102.6 ms (without attention term)
    t = prefill_time_s(LLAMA_8B, 1000, A100, include_attention=False)
    assert t == pytest.approx(0.1026, rel=0.01)
    assert prefill_time_s(LLAMA_8B, 1000, A100) > t       # attention adds time


def test_prefill_scales_superlinearly_with_length():
    t1 = prefill_time_s(LLAMA_8B, 4000, A100)
    t2 = prefill_time_s(LLAMA_8B, 32000, A100)
    assert t2 / t1 > 8          # more than linear because of attention


# ---- monotonic / structural properties --------------------------------------
def test_tpot_grows_with_batch():
    t = [decode_step(LLAMA_8B, A100, b, 1000, KV).tpot_s for b in (1, 8, 64, 256)]
    assert t == sorted(t)


def test_throughput_grows_with_batch():
    w = Workload(500, 200, users=10)
    thr = [estimate_performance(LLAMA_8B, A100, w, b, KV).throughput_tok_s
           for b in (1, 8, 64)]
    assert thr == sorted(thr)


def test_tp2_is_faster_than_tp1_at_batch1():
    t1 = decode_step(LLAMA_8B, A100, 1, 1000, KV, tp=1).tpot_s
    t2 = decode_step(LLAMA_8B, A100, 1, 1000, KV, tp=2).tpot_s
    assert t2 < t1
    assert tp_comm_time_s(LLAMA_8B, 1, 1) == 0.0


def test_pcie_comm_slower_than_nvlink():
    assert (tp_comm_time_s(LLAMA_8B, 64, 4, "pcie")
            > tp_comm_time_s(LLAMA_8B, 64, 4, "nvlink"))


def test_prefix_cache_halves_prefill():
    w0 = Workload(2000, 100, users=5)
    w5 = Workload(2000, 100, users=5, prefix_hit_rate=0.5)
    p0 = estimate_performance(LLAMA_8B, A100, w0, 4, KV).prefill_time_s
    p5 = estimate_performance(LLAMA_8B, A100, w5, 4, KV).prefill_time_s
    assert p5 < 0.6 * p0


def test_int4_speeds_up_decode_not_prefill():
    d16 = decode_step(LLAMA_8B, A100, 1, 500, KV, wdtype="fp16").tpot_s
    d4 = decode_step(LLAMA_8B, A100, 1, 500, KV, wdtype="int4").tpot_s
    assert d4 < 0.4 * d16
    assert (prefill_time_s(LLAMA_8B, 1000, A100, wdtype="int4")
            == prefill_time_s(LLAMA_8B, 1000, A100, wdtype="fp16"))


# ---- critical batch ----------------------------------------------------------
def test_critical_batch_short_context():
    # Compute-bound at batch ~146 when the context is short (200 tokens)
    assert critical_batch_size(LLAMA_8B, A100, 200, KV) == pytest.approx(146, abs=3)


def test_critical_batch_long_context_never():
    # At 2000 tokens the KV read per sequence costs more than its compute
    assert critical_batch_size(LLAMA_8B, A100, 2000, KV) is None


# ---- MoE ---------------------------------------------------------------------
def test_moe_split_recovers_totals():
    non_expert, e = moe_split(MOE)
    assert non_expert + 64 * e == pytest.approx(100)
    assert non_expert + 8 * e == pytest.approx(20)


def test_moe_read_batch1_equals_active_params():
    assert weights_read_bytes(MOE, 1, "fp16") == pytest.approx(20e9 * 2)


def test_moe_read_large_batch_approaches_total():
    assert weights_read_bytes(MOE, 2000, "fp16") == pytest.approx(100e9 * 2, rel=0.01)


def test_moe_read_is_monotonic():
    r = [weights_read_bytes(MOE, b, "fp16") for b in (1, 4, 16, 64)]
    assert r == sorted(r)


# ---- misc --------------------------------------------------------------------
def test_queueing_factor():
    assert queueing_factor(0) == 1
    assert queueing_factor(0.5) == pytest.approx(2)
    assert queueing_factor(5) == pytest.approx(20)    # clipped at 0.95


def test_slo_check_and_warnings():
    w = Workload(500, 200, users=10, ttft_target_s=0.01, tpot_target_s=1.0)
    perf = estimate_performance(LLAMA_8B, A100, w, 4, KV)
    ok, problems = meets_slo(perf, w)
    assert not ok and len(problems) == 1 and "TTFT" in problems[0]
    big = Workload(500, 200, users=10)
    p = estimate_performance(LLAMA_8B, A100, big, 4, KV, tp=16)
    assert any("duplicated" in x for x in p.warnings)


def test_e2e_latency_formula():
    w = Workload(500, 200, users=10)
    p = estimate_performance(LLAMA_8B, A100, w, 8, KV)
    assert p.e2e_latency_s == pytest.approx(p.ttft_s + 200 * p.tpot_s)


def test_inconsistent_moe_data_falls_back_to_all_weights():
    # 10B active with top-8 of 64 experts is impossible for 100B total
    bad = ModelSpec(id="bad", params_b=100, active_params_b=10, type="moe",
                    experts=64, experts_per_token=8, layers=32, kv_heads=8,
                    head_dim=128, hidden_size=4096, max_ctx=32768)
    assert moe_split(bad) is None
    assert weights_read_bytes(bad, 1, "fp16") == pytest.approx(100e9 * 2)
    w = Workload(100, 100, users=2)
    p = estimate_performance(bad, A100, w, 1, KV)
    assert any("inconsistent MoE" in x for x in p.warnings)