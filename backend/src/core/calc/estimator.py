"""Estimator: ONE configuration in, ONE verdict out.

    estimate(model, dtype, gpu, n_gpus, tp, workload, engine) -> Estimate

Steps, in order. It stops early when a step fails, so it never computes speed
for a setup that cannot run:

  0. Is the setup valid?    tp divides the heads, n_gpus is a multiple of tp, dtype exists
  1. Memory per GPU         weights/tp + overhead, then how many full sequences the KV cache holds
  2. How many at once?      users x active_ratio, or Little's law for rps (workload.py)
  3. Does the demand fit?   concurrent requests <= sequences the KV cache can hold
  4. Is it fast enough?     TTFT / TPOT from the roofline model (performance.py)
  5. Does it meet targets?  compare with the user's TTFT / TPOT
  6. Verdict                one Estimate object

Data parallelism: n_gpus // tp identical replicas. Traffic is split evenly and
one replica is simulated; throughput is multiplied back by the replica count.

Known limits (kept visible on purpose):
  * TTFT has no queueing term (performance.queueing_factor is not applied here).
  * Weights are split evenly over tp (replicated embeddings are ignored).
  * Expert parallelism is not modelled: MoE weights are sharded by tp like dense ones.
  * Sliding-window / linear-attention layers are not handled (KV is overestimated).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from src.core.calc.memory import weights_gb
from src.core.calc.performance import (
    kv_per_token,
    kv_shard_factor,
    make_perf_fn,
    valid_tp_sizes,
)
from src.core.calc.performance import meets_slo as check_slo
from src.core.calc.workload import resolve_concurrency
from src.core.constants import BYTES_PER_PARAM, DEFAULT_MAX_NUM_SEQS, GB
from src.core.types import ModelSpec, Workload
from src.data.gpus.gpus import GPU

_LOW_MARGIN = 0.05        # free memory below 5% of usable VRAM -> warning
_HIGH_KV_FILL = 0.80      # KV cache more than 80% full -> warning
_VRAM_FIELDS = ("vram_gb", "memory_gb", "mem_gb", "vram")


# --------------------------------------------------------------------------- #
# Inputs / outputs (move to types.py once you are happy with the shape)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EngineConfig:
    """vLLM serving options."""
    kv_bytes: float = 2.0                 # --kv-cache-dtype: 2 = fp16/bf16, 1 = fp8
    gpu_memory_utilization: float = 0.9   # --gpu-memory-utilization
    per_gpu_overhead_gb: float = 3.0
    max_num_seqs: int = DEFAULT_MAX_NUM_SEQS   # --max-num-seqs


@dataclass(frozen=True)
class MemoryBreakdown:
    """Per-GPU ledger, in GB."""
    usable_gb: float
    weights_gb: float
    kv_gb: float
    overhead_gb: float
    free_gb: float
    kv_per_seq_gb: float


@dataclass
class Estimate:
    valid: bool                           # step 0 passed
    fits: bool                            # steps 1-3 passed
    meets_slo: bool = False               # step 5 passed
    n_gpus: int = 0
    tp: int = 0
    replicas: int = 0
    memory: MemoryBreakdown | None = None
    max_concurrent_seqs: int = 0          # per replica, what the KV cache can hold
    concurrent_requests: float = 0.0      # per replica
    batch: int = 0
    ttft_s: float | None = None
    tpot_s: float | None = None
    e2e_latency_s: float | None = None
    throughput_tok_s: float | None = None  # all replicas together
    bottleneck: str | None = None
    errors: list[str] = field(default_factory=list)    # reasons it cannot work
    warnings: list[str] = field(default_factory=list)  # works, but be careful
    slo_problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Valid, fits in memory and meets the targets."""
        return self.valid and self.fits and self.meets_slo


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _vram_gb(gpu: GPU) -> float:
    for name in _VRAM_FIELDS:
        value = getattr(gpu, name, None)
        if value:
            return float(value)
    raise ValueError(
        f"GPU '{getattr(gpu, 'id', '?')}' has no VRAM size field (tried {_VRAM_FIELDS}); "
        "add the right name to _VRAM_FIELDS")


def _validate(model: ModelSpec, dtype: str, n_gpus: int, tp: int,
              engine: EngineConfig) -> list[str]:
    """Step 0. Collect every reason the setup is invalid."""
    errors: list[str] = []
    if n_gpus < 1 or tp < 1:
        return ["n_gpus and tp must be >= 1"]
    if tp > n_gpus:
        errors.append(f"tp={tp} needs at least {tp} GPUs (got {n_gpus})")
    elif n_gpus % tp:
        errors.append(f"n_gpus={n_gpus} is not a multiple of tp={tp}")
    if tp not in valid_tp_sizes(model, max(n_gpus, tp)):
        errors.append(f"tp={tp} does not divide the attention/KV heads of this model")
    if dtype not in BYTES_PER_PARAM:
        errors.append(f"unknown dtype '{dtype}'. Options: {list(BYTES_PER_PARAM)}")
    if engine.kv_bytes <= 0:
        errors.append("kv_bytes must be > 0")
    if not 0 < engine.gpu_memory_utilization <= 1:
        errors.append("gpu_memory_utilization must be in (0, 1]")
    if engine.max_num_seqs < 1:
        errors.append("max_num_seqs must be >= 1")
    return errors


def _per_replica(workload: Workload, replicas: int) -> Workload:
    """Split traffic evenly over data-parallel replicas."""
    if replicas == 1:
        return workload
    if workload.users is not None:
        return replace(workload, users=max(1, math.ceil(workload.users / replicas)))
    return replace(workload, rps=workload.rps / replicas)


# --------------------------------------------------------------------------- #
# The estimator
# --------------------------------------------------------------------------- #
def estimate(model: ModelSpec, dtype: str, gpu: GPU, n_gpus: int, tp: int,
             workload: Workload, engine: EngineConfig = EngineConfig()) -> Estimate:
    # ---- Step 0: valid setup? ------------------------------------------------
    errors = _validate(model, dtype, n_gpus, tp, engine)
    if errors:
        return Estimate(valid=False, fits=False, n_gpus=n_gpus, tp=tp, errors=errors)

    replicas = n_gpus // tp
    w = _per_replica(workload, replicas)
    result = Estimate(valid=True, fits=False, n_gpus=n_gpus, tp=tp, replicas=replicas)

    # ---- Step 1: memory ledger per GPU --------------------------------------
    usable = _vram_gb(gpu) * engine.gpu_memory_utilization
    weights = weights_gb(model.params_b, BYTES_PER_PARAM[dtype]) / tp
    overhead = engine.per_gpu_overhead_gb

    tokens_per_seq = min(model.max_ctx, w.input_tokens + w.output_tokens)  # peak, not average
    kv_seq_gb = (tokens_per_seq * kv_per_token(model, engine.kv_bytes)
                 / kv_shard_factor(model, tp) / GB)

    kv_budget = usable - weights - overhead
    if kv_budget <= 0:
        result.memory = MemoryBreakdown(usable, weights, 0.0, overhead,
                                        kv_budget, kv_seq_gb)
        result.errors.append(
            f"weights ({weights:.1f} GB/GPU) + overhead ({overhead:.1f} GB) exceed "
            f"usable VRAM ({usable:.1f} GB/GPU): use more GPUs (higher tp) or quantise")
        return result

    max_seqs = int(kv_budget // kv_seq_gb)
    if max_seqs < 1:
        result.memory = MemoryBreakdown(usable, weights, 0.0, overhead,
                                        kv_budget, kv_seq_gb)
        result.errors.append(
            f"KV cache budget ({kv_budget:.1f} GB/GPU) cannot hold one full sequence of "
            f"{tokens_per_seq} tokens ({kv_seq_gb:.2f} GB): shorten the context, "
            "use an FP8 KV cache, or add GPUs")
        return result
    result.max_concurrent_seqs = max_seqs

    # ---- Step 2: how many requests at once? ---------------------------------
    cap = min(engine.max_num_seqs, max_seqs)
    perf_fn = make_perf_fn(model, gpu, tp, w, dtype, engine.kv_bytes)
    conc = resolve_concurrency(w, perf_fn, max_batch=cap)
    demand = conc.concurrent_requests
    result.concurrent_requests = demand
    result.batch = conc.batch

    kv_gb = demand * kv_seq_gb
    result.memory = MemoryBreakdown(usable, weights, kv_gb, overhead,
                                    usable - weights - kv_gb - overhead, kv_seq_gb)

    # ---- Step 3: does the demand fit in the KV cache? -----------------------
    if demand > max_seqs:
        result.errors.append(
            f"demand is {demand:.1f} concurrent requests but the KV cache holds only "
            f"{max_seqs} full sequences per replica: add GPUs/replicas, quantise, "
            "or shorten the context")
        return result
    result.fits = True

    if conc.saturated:
        result.warnings.append(
            f"demand exceeds max_num_seqs={engine.max_num_seqs}: requests will queue; "
            f"the KV cache could hold {max_seqs}")
    if not conc.converged and not conc.saturated:
        result.warnings.append("concurrency did not converge: treat the numbers as approximate")
    if demand / max_seqs > _HIGH_KV_FILL:
        result.warnings.append(f"KV cache is {demand / max_seqs:.0%} full: little room for bursts")
    if result.memory.free_gb < _LOW_MARGIN * usable:
        result.warnings.append(
            f"low memory margin: {result.memory.free_gb:.1f} GB free of {usable:.1f} GB usable")

    # ---- Step 4: speed -------------------------------------------------------
    perf = conc.perf
    result.ttft_s = perf.ttft_s
    result.tpot_s = perf.tpot_s
    result.e2e_latency_s = perf.e2e_latency_s
    result.throughput_tok_s = perf.throughput_tok_s * replicas
    result.bottleneck = perf.bottleneck
    result.warnings.extend(perf.warnings)

    # ---- Step 5: targets -----------------------------------------------------
    result.meets_slo, result.slo_problems = check_slo(perf, w)

    # ---- Step 6: verdict -----------------------------------------------------
    return result