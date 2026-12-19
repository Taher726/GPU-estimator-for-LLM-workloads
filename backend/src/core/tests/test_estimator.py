"""Tests for src/core/calc/estimator.py.

Stubs mirror the ones in test_performance.py. Reference setup: Llama-3.1-8B-like
model in FP16 on an A100-80GB-like GPU, one GPU, TP 1.

    usable VRAM   = 80 x 0.9              = 72 GB
    weights       = 8 x 2                 = 16 GB/GPU
    overhead      =                        3 GB
    KV budget     = 72 - 16 - 3            = 53 GB
    KV per seq    = 1500 tok x 131072 B    = 0.1966 GB   -> 269 sequences fit
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.core.calc.estimator import EngineConfig, estimate
from src.core.types import Workload

KV_PER_TOKEN = 2 * 32 * 8 * 128 * 2          # 131072 bytes/token, FP16 KV


def make_model(**kw) -> SimpleNamespace:
    base = dict(
        id="llama3_1_8b", layers=32, kv_heads=8, head_dim=128, hidden_size=4096,
        max_ctx=131072, mla_ratio=1.0, params_b=8.0, active_params_b=8.0,
        is_moe=False, experts=0, experts_per_token=0, query_heads=32,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def make_gpu(**kw) -> SimpleNamespace:
    base = dict(id="test_gpu", tflops_bf16=312.0, tflops_int8=624.0,
                tflops_fp8=None, bandwidth_gbs=2039.0, bw_utilization=None,
                nvlink_gbs=600.0, vram_gb=80.0)
    base.update(kw)
    return SimpleNamespace(**base)


def make_workload(**kw) -> Workload:
    return Workload(input_tokens=1000, output_tokens=500, users=100,
                    active_ratio=0.2, **kw)


# --------------------------------------------------------------------------- #
# Step 0: validation
# --------------------------------------------------------------------------- #
class TestValidation:
    def test_dtype_is_required(self):
        with pytest.raises(TypeError):
            estimate(make_model(), gpu=make_gpu(), n_gpus=1, tp=1,
                     workload=make_workload())

    def test_unknown_dtype_lists_options(self):
        r = estimate(make_model(), "fp3", make_gpu(), 1, 1, make_workload())
        assert r.valid is False and r.fits is False
        assert any("fp3" in e for e in r.errors)
        assert any("fp16" in e for e in r.errors)          # options are listed
        assert r.memory is None                            # stopped before step 1

    def test_tp_must_divide_the_heads(self):
        r = estimate(make_model(), "fp16", make_gpu(), 8, 3, make_workload())
        assert r.valid is False and any("heads" in e for e in r.errors)

    def test_tp_needs_enough_gpus(self):
        r = estimate(make_model(), "fp16", make_gpu(), 1, 2, make_workload())
        assert r.valid is False and any("at least 2" in e for e in r.errors)

    def test_n_gpus_must_be_multiple_of_tp(self):
        r = estimate(make_model(), "fp16", make_gpu(), 3, 2, make_workload())
        assert r.valid is False and any("multiple" in e for e in r.errors)

    def test_engine_fields_are_validated(self):
        w = make_workload()
        bad_kv = estimate(make_model(), "fp16", make_gpu(), 1, 1, w,
                          EngineConfig(kv_bytes=0))
        assert bad_kv.valid is False and any("kv_bytes" in e for e in bad_kv.errors)
        bad_util = estimate(make_model(), "fp16", make_gpu(), 1, 1, w,
                            EngineConfig(gpu_memory_utilization=1.5))
        assert bad_util.valid is False and any("gpu_memory_utilization" in e
                                               for e in bad_util.errors)


# --------------------------------------------------------------------------- #
# Steps 1-6 on the reference setup
# --------------------------------------------------------------------------- #
class TestHappyPath:
    def test_reference_setup_passes_every_step(self):
        r = estimate(make_model(), "fp16", make_gpu(), 1, 1, make_workload())
        assert r.valid and r.fits and r.ok
        assert r.replicas == 1
        assert r.bottleneck == "memory"

    def test_memory_ledger_is_hand_computed(self):
        r = estimate(make_model(), "fp16", make_gpu(), 1, 1, make_workload())
        m = r.memory
        assert m.usable_gb == pytest.approx(72.0)
        assert m.weights_gb == pytest.approx(16.0)
        assert m.overhead_gb == pytest.approx(3.0)
        # KV for ONE full sequence of 1500 tokens: 1500 x 131072 bytes
        assert m.kv_per_seq_gb == pytest.approx(1500 * KV_PER_TOKEN / 1e9, rel=1e-3)
        assert r.max_concurrent_seqs == 269          # int(53 / 0.1966)

    def test_demand_covers_users_route(self):
        r = estimate(make_model(), "fp16", make_gpu(), 1, 1, make_workload())
        assert r.concurrent_requests == pytest.approx(100 * 0.2)
        assert r.batch == 20
        assert r.memory.kv_gb == pytest.approx(20 * 1500 * KV_PER_TOKEN / 1e9, rel=1e-3)

    def test_speed_fields_are_consistent(self):
        r = estimate(make_model(), "fp16", make_gpu(), 1, 1, make_workload())
        assert r.ttft_s > 0 and r.tpot_s > 0
        assert r.e2e_latency_s == pytest.approx(r.ttft_s + 500 * r.tpot_s)
        assert r.throughput_tok_s == pytest.approx(r.batch / r.tpot_s)


# --------------------------------------------------------------------------- #
# dtype sits next to the model, not in EngineConfig
# --------------------------------------------------------------------------- #
class TestDtypeAndKvPrecision:
    def test_int4_weights_leave_more_kv_room(self):
        w = make_workload()
        fp16 = estimate(make_model(), "fp16", make_gpu(), 1, 1, w)
        int4 = estimate(make_model(), "int4", make_gpu(), 1, 1, w)
        assert int4.memory.weights_gb == pytest.approx(8 * 0.55)
        assert int4.max_concurrent_seqs > fp16.max_concurrent_seqs

    def test_fp8_kv_cache_doubles_sequence_capacity(self):
        w = make_workload()
        fp16kv = estimate(make_model(), "fp16", make_gpu(), 1, 1, w)
        fp8kv = estimate(make_model(), "fp16", make_gpu(), 1, 1, w,
                         EngineConfig(kv_bytes=1.0))
        assert fp8kv.memory.kv_per_seq_gb == pytest.approx(
            fp16kv.memory.kv_per_seq_gb / 2)
        assert fp8kv.max_concurrent_seqs >= 2 * fp16kv.max_concurrent_seqs - 1


# --------------------------------------------------------------------------- #
# Steps 1 and 3 failure paths
# --------------------------------------------------------------------------- #
class TestMemoryFailures:
    def test_weights_exceeding_vram_is_reported(self):
        huge = make_model(params_b=405.0, active_params_b=405.0)
        r = estimate(huge, "fp16", make_gpu(), 1, 1, make_workload())
        assert r.valid and not r.fits and not r.ok
        assert any("exceed" in e for e in r.errors)
        assert r.memory.kv_gb == pytest.approx(0.0)

    def test_sequence_taller_than_the_whole_cache_is_reported(self):
        # 20000 layers -> one 1500-token sequence needs ~123 GB of KV
        tall = make_model(layers=20000)
        r = estimate(tall, "fp16", make_gpu(), 1, 1, make_workload())
        assert r.valid and not r.fits
        assert any("one full sequence" in e for e in r.errors)

    def test_quantising_fixes_the_oom(self):
        huge = make_model(params_b=405.0, active_params_b=405.0)
        r = estimate(huge, "int4", make_gpu(), 8, 8, make_workload())
        assert r.valid            # may still fail capacity, but not validity


# --------------------------------------------------------------------------- #
# Data parallelism
# --------------------------------------------------------------------------- #
class TestReplicas:
    def test_traffic_is_split_over_replicas(self):
        r = estimate(make_model(), "fp16", make_gpu(), 4, 1, make_workload())
        assert r.replicas == 4
        # 100 users / 4 replicas = 25 per replica, x 0.2 active -> 5 concurrent
        assert r.concurrent_requests == pytest.approx(5.0)
        assert r.fits

    def test_tp_shards_the_weights(self):
        r = estimate(make_model(), "fp16", make_gpu(), 4, 2, make_workload())
        assert r.replicas == 2
        assert r.memory.weights_gb == pytest.approx(16.0 / 2)

    def test_rps_workload_also_splits(self):
        w = Workload(input_tokens=1000, output_tokens=500, rps=4)
        r = estimate(make_model(), "fp16", make_gpu(), 4, 1, w)
        assert r.replicas == 4 and r.concurrent_requests > 0


# --------------------------------------------------------------------------- #
# Step 5: targets
# --------------------------------------------------------------------------- #
class TestSlo:
    def test_unreachable_ttft_target_fails_only_step_5(self):
        w = make_workload(ttft_target_s=1e-6)
        r = estimate(make_model(), "fp16", make_gpu(), 1, 1, w)
        assert r.valid and r.fits and not r.meets_slo and not r.ok
        assert r.slo_problems and "TTFT" in r.slo_problems[0]

    def test_met_targets_give_ok(self):
        w = make_workload(ttft_target_s=10.0, tpot_target_s=1.0)
        r = estimate(make_model(), "fp16", make_gpu(), 1, 1, w)
        assert r.meets_slo and r.ok
