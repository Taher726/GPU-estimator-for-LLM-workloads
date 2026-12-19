"""Performance module: is it fast enough?  (merged version)

Roofline model:
  * PREFILL reads the whole prompt at once      -> limited by COMPUTE.
  * DECODE writes one token per step            -> limited by MEMORY BANDWIDTH
    (each step reads the weights + the KV cache of every sequence).

Hardware details (bandwidth, link type) come from hardware.py, weights and KV
sizes from memory.py, token lengths from workload.py.
"""
from dataclasses import dataclass
from typing import Callable
import math

from src.core.calc.hardware import (
    effective_bandwidth_gbs,
    interconnect_bw_gbs,
    interconnect_latency_s,
    link_kind,
)
from src.core.calc.memory import kv_cache_per_token, kv_shard_factor, weights_gb
from src.core.calc.workload import avg_decode_seq_len, effective_prompt_len
from src.core.constants import ACT_BYTES, BYTES_PER_PARAM, GB, MFU
from src.core.types import ModelSpec, PerfResult, Workload
from src.data.gpus.gpus import GPU

try:  # FP8 capability is inferred from the GPU id until the catalog has `arch`
    from src.data.gpu_catalog import supports_fp8
except ImportError:  # pragma: no cover
    def supports_fp8(gpu_id: str) -> bool:
        return False

_MAX_UTILISATION = 0.95   # clip for the queueing heuristic


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def peak_flops(gpu: GPU, dtype: str) -> float:
    """Dense tensor-core FLOP/s used for compute-bound work.

    Only FP8 weights may use the low-precision peak, and only on GPUs that
    really have FP8 tensor cores (Ada, Hopper, Blackwell). On those the FP8 rate
    equals the catalog's INT8 rate. INT8 and INT4 are treated as weight-only
    quantisation: the maths still runs in BF16/FP16, so they use the BF16 peak.
    A low-precision value that is not above BF16 is a data error and is ignored.
    """
    bf16 = gpu.tflops_bf16 * 1e12
    if dtype == "fp8":
        fp8_capable = bool(getattr(gpu, "tflops_fp8", None)) or supports_fp8(
            getattr(gpu, "id", ""))
        if fp8_capable:
            fp8 = (getattr(gpu, "tflops_fp8", None) or gpu.tflops_int8 or 0) * 1e12
            if fp8 > bf16:
                return fp8
    return bf16


def kv_per_token(model: ModelSpec, kv_bytes: float = 2.0) -> float:
    """KV-cache bytes per token for this model (MLA compression included).

    Sliding-window and linear-attention layers are NOT handled yet.
    """
    return kv_cache_per_token(model.layers, model.kv_heads, model.head_dim,
                              kv_bytes, model.mla_ratio)


# --------------------------------------------------------------------------- #
# Parallelism sizing
# --------------------------------------------------------------------------- #
def attention_heads(model) -> int:
    # MLA models must carry query_heads: hidden_size // head_dim is wrong for them
    return (getattr(model, "query_heads", None)
            or getattr(model, "attention_heads", None)
            or model.hidden_size // model.head_dim)


def valid_tp_sizes(model, max_gpus: int) -> list[int]:
    """TP values vLLM can run: heads split evenly, KV heads split or replicated."""
    heads = attention_heads(model)
    sizes = []
    for tp in range(1, max_gpus + 1):
        if heads % tp:
            continue
        if (model.mla_ratio < 1 or model.kv_heads % tp == 0
                or tp % model.kv_heads == 0):
            sizes.append(tp)
    return sizes


def replicas_needed(target_tok_s: float, tok_s_per_replica: float) -> int:
    """Data-parallel copies needed to reach a target throughput."""
    if target_tok_s <= 0 or tok_s_per_replica <= 0:
        raise ValueError("throughputs must be > 0")
    return math.ceil(target_tok_s / tok_s_per_replica)


def tp_comm_time_s(model: ModelSpec, gpu: GPU, tp: int, tokens: float) -> float:
    """Time the GPUs spend exchanging results (tensor parallelism).

    Two all-reduces per layer; a ring all-reduce moves 2(tp-1)/tp x message.
    """
    if tp <= 1:
        return 0.0
    msg_bytes = tokens * model.hidden_size * ACT_BYTES
    transfer = 2 * (tp - 1) / tp * msg_bytes / (interconnect_bw_gbs(gpu) * GB)
    return 2 * model.layers * (interconnect_latency_s(gpu) + transfer)


# --------------------------------------------------------------------------- #
# DECODE: time per token
# --------------------------------------------------------------------------- #
def params_read_per_step_b(model: ModelSpec, batch: int) -> float:
    """Billions of parameters read in ONE decode step.

    Dense: all of them. MoE: one token touches k of E experts, a bigger batch
    touches more. With uniform routing the expected share of experts touched is
    c = 1 - (1 - k/E)^batch, and the read interpolates between `active_params`
    (batch 1) and `params` (large batch). Algebraically equal to
    non_expert + touched_experts x params_per_expert.
    """
    total, active = model.params_b, model.active_params_b
    if (not model.is_moe or model.experts <= 0 or model.experts_per_token <= 0
            or model.experts_per_token >= model.experts):
        return total
    share_one = model.experts_per_token / model.experts
    touched = 1 - (1 - share_one) ** batch
    return active + (total - active) * (touched - share_one) / (1 - share_one)


@dataclass(frozen=True)
class DecodeStep:
    mem_s: float
    compute_s: float
    comm_s: float
    tpot_s: float
    bottleneck: str


def decode_step(model: ModelSpec, gpu: GPU, tp: int, batch: int, ctx_len: float,
                dtype: str = "fp16", kv_bytes: float = 2.0,
                mfu: float = MFU) -> DecodeStep:
    """One decode step: TPOT = max(memory time, compute time) + TP communication."""
    weight_bytes = weights_gb(params_read_per_step_b(model, batch),
                              BYTES_PER_PARAM[dtype]) * GB
    kv_read = batch * ctx_len * kv_per_token(model, kv_bytes)
    # weights are split over tp; the KV cache only over min(tp, kv_heads)
    mem_time = (weight_bytes / tp + kv_read / kv_shard_factor(model, tp)) / (
        effective_bandwidth_gbs(gpu) * GB)

    flops = 2 * model.active_params_b * 1e9 * batch
    compute_time = flops / (tp * peak_flops(gpu, dtype) * mfu)
    comm_time = tp_comm_time_s(model, gpu, tp, tokens=batch)
    return DecodeStep(mem_time, compute_time, comm_time,
                      max(mem_time, compute_time) + comm_time,
                      "memory" if mem_time >= compute_time else "compute")


def decode_step_times(model: ModelSpec, gpu: GPU, tp: int, batch: int,
                      ctx_len: float, dtype: str = "fp16",
                      kv_bytes: float = 2.0) -> tuple[float, float, float]:
    """Tuple form kept for backward compatibility: (memory, compute, comm)."""
    s = decode_step(model, gpu, tp, batch, ctx_len, dtype, kv_bytes)
    return s.mem_s, s.compute_s, s.comm_s


def critical_batch_size(model: ModelSpec, gpu: GPU, tp: int, ctx_len: float,
                        dtype: str = "fp16", kv_bytes: float = 2.0,
                        max_batch: int = 65536) -> int | None:
    """Smallest batch where decode is compute-bound, or None if it never is.

    Each extra sequence adds compute but also KV bytes to read; with long
    contexts the KV read dominates at every batch size (None).
    """
    def compute_bound(b: int) -> bool:
        s = decode_step(model, gpu, tp, b, ctx_len, dtype, kv_bytes)
        return s.compute_s >= s.mem_s

    if not compute_bound(max_batch):
        return None
    lo, hi = 1, max_batch
    while lo < hi:
        mid = (lo + hi) // 2
        if compute_bound(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


# --------------------------------------------------------------------------- #
# PREFILL: time to first token
# --------------------------------------------------------------------------- #
def prefill_time_s(model: ModelSpec, gpu: GPU, tp: int, prompt_tokens: int,
                   prefix_hit_rate: float = 0.0, dtype: str = "fp16",
                   mfu: float = MFU, include_attention: bool = True) -> float:
    """Compute-bound time to process the prompt (the TTFT without queueing).

    Cached prefix tokens cost no matrix-multiply FLOPs, but the NEW tokens still
    attend to them. Attention pairs for positions cached..P-1 number
    (P^2 - cached^2) / 2, at 4 x hidden FLOPs per pair per layer.
    """
    new = effective_prompt_len(prompt_tokens, prefix_hit_rate)
    cached = prompt_tokens - new

    flops = 2 * model.active_params_b * 1e9 * new
    if include_attention:
        flops += 2 * model.layers * model.hidden_size * (prompt_tokens ** 2 - cached ** 2)

    compute = flops / (tp * peak_flops(gpu, dtype) * mfu)
    return compute + tp_comm_time_s(model, gpu, tp, tokens=new)


# --------------------------------------------------------------------------- #
# Queueing (heuristic) and SLO check
# --------------------------------------------------------------------------- #
def queueing_factor(utilisation: float) -> float:
    """Heuristic TTFT inflation 1 / (1 - rho), rho clipped at 0.95.

    M/M/1-style approximation, NOT an exact model of vLLM's scheduler.
    """
    rho = min(max(utilisation, 0.0), _MAX_UTILISATION)
    return 1.0 / (1.0 - rho)


def meets_slo(perf: PerfResult, workload: Workload) -> tuple[bool, list[str]]:
    """Compare predicted TTFT / TPOT with the user's targets."""
    problems = []
    if workload.ttft_target_s is not None and perf.ttft_s > workload.ttft_target_s:
        problems.append(f"TTFT {perf.ttft_s*1000:.0f} ms > target "
                        f"{workload.ttft_target_s*1000:.0f} ms")
    if workload.tpot_target_s is not None and perf.tpot_s > workload.tpot_target_s:
        problems.append(f"TPOT {perf.tpot_s*1000:.1f} ms > target "
                        f"{workload.tpot_target_s*1000:.1f} ms")
    return (not problems), problems


# --------------------------------------------------------------------------- #
# Everything together
# --------------------------------------------------------------------------- #
def estimate_performance(model: ModelSpec, gpu: GPU, tp: int, workload: Workload,
                         batch: int, dtype: str = "fp16", kv_bytes: float = 2.0,
                         utilisation: float | None = None) -> PerfResult:
    """Predict TTFT, TPOT and throughput for `batch` concurrent requests."""
    if tp < 1 or batch < 1:
        raise ValueError("tp and batch must be >= 1")
    if dtype not in BYTES_PER_PARAM:
        raise ValueError(f"Unknown dtype '{dtype}'. Options: {list(BYTES_PER_PARAM)}")

    ctx = avg_decode_seq_len(workload.input_tokens, workload.output_tokens, model.max_ctx)
    step = decode_step(model, gpu, tp, batch, ctx, dtype, kv_bytes)
    ttft = prefill_time_s(model, gpu, tp, workload.input_tokens,
                          workload.prefix_hit_rate, dtype)

    warnings: list[str] = []
    if workload.input_tokens + workload.output_tokens > model.max_ctx:
        warnings.append(
            f"prompt + output exceeds the model context ({model.max_ctx} tokens)")
    if tp > 1 and link_kind(gpu) == "pcie":
        warnings.append("tensor parallelism over PCIe (no NVLink): communication is slow")
    if tp > model.kv_heads and model.mla_ratio >= 1:
        warnings.append(f"tp={tp} > kv_heads={model.kv_heads}: KV cache is duplicated")
    if model.is_moe and 0 < model.experts_per_token < model.experts:
        share = model.experts_per_token / model.experts
        if model.params_b - (model.params_b - model.active_params_b) / (1 - share) < 0:
            warnings.append("inconsistent MoE data: active params too small for top-k")

    if utilisation is not None:
        ttft *= queueing_factor(utilisation)
        if utilisation > 0.8:
            warnings.append("utilisation > 80%: latency is very sensitive to bursts")

    return PerfResult(
        batch=batch,
        ttft_s=ttft,
        tpot_s=step.tpot_s,
        throughput_tok_s=batch / step.tpot_s,
        e2e_latency_s=ttft + workload.output_tokens * step.tpot_s,
        bottleneck=step.bottleneck,
        decode_mem_time_s=step.mem_s,
        decode_compute_time_s=step.compute_s,
        tp_comm_time_s=step.comm_s,
        prefill_time_s=ttft,
        warnings=warnings,
    )


def make_perf_fn(model: ModelSpec, gpu: GPU, tp: int, workload: Workload,
                 dtype: str = "fp16", kv_bytes: float = 2.0,
                 utilisation: float | None = None) -> Callable[[int], PerfResult]:
    """Fix everything except the batch: the shape `resolve_concurrency` expects."""
    return lambda batch: estimate_performance(model, gpu, tp, workload, batch,
                                               dtype, kv_bytes, utilisation)