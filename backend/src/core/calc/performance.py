"""Performance module: is it fast enough?

Answers Question 3 of the project. Physical model (roofline):

* PREFILL reads the whole prompt at once -> limited by COMPUTE (FLOPs).
* DECODE generates one token per step   -> limited by MEMORY BANDWIDTH,
  because each step must read the weights and the KV cache of every sequence.

Every duration is an ideal figure divided by an efficiency factor (MBU/MFU)
that you calibrate on real vLLM runs. The KV bytes per token are an INPUT
(computed by memory.py) so this file does not depend on the memory module.
"""
from __future__ import annotations

from src.core.calc.workload import avg_decode_seq_len, effective_prompt_len
from src.core.constants import (
    ACT_BYTES, BYTES_PER_PARAM, GB, INTERCONNECT_BW_GBS,
    INTERCONNECT_LATENCY_S, MAX_UTILISATION, MBU, MFU,
)
from src.core.types import ModelSpec, PerfResult, Workload
from dataclasses import dataclass


# --------------------------------------------------------------------------- #
# Hardware / precision helpers
# --------------------------------------------------------------------------- #
def _first(gpu, *names):
    """First non-None attribute of `gpu`, accepting both naming schemes
    (`GPUSpec`: tflops_fp16/bandwidth ... vs data catalog: tflops_bf16/
    bandwidth_gbs ...)."""
    for name in names:
        value = getattr(gpu, name, None)
        if value is not None:
            return value
    raise AttributeError(f"GPU object has none of the attributes {names}")


def bytes_per_param(dtype: str) -> float:
    try:
        return BYTES_PER_PARAM[dtype]
    except KeyError:
        raise ValueError(f"Unknown dtype '{dtype}'. Known: {list(BYTES_PER_PARAM)}") from None


def peak_tflops(gpu, wdtype: str) -> float:
    """Dense tensor-core TFLOPS used for compute-bound work.

    FP8 weights use the FP8 peak when the GPU has one. INT8/INT4 are treated as
    weight-only quantisation: the maths still runs in FP16, so they use the FP16
    peak (weight-only quantisation speeds up decode, not prefill).
    """
    fp8 = _first(gpu, "tflops_fp8", "tflops_int8")
    if wdtype == "fp8" and fp8:
        return float(fp8)
    return float(_first(gpu, "tflops_fp16", "tflops_bf16"))


# --------------------------------------------------------------------------- #
# Weights actually read per decode step (dense vs MoE)
# --------------------------------------------------------------------------- #
def moe_split(spec: ModelSpec) -> tuple[float, float] | None:
    """Split an MoE model into (non_expert_params_b, params_per_expert_b).

    Known: total P, active A, E experts, k experts used per token.
        A = non_expert + k * e        P = non_expert + E * e
        =>  e = (P - A) / (E - k)     non_expert = P - E * e
    Returns None when the catalog data is inconsistent.
    """
    E, k = spec.experts, spec.experts_per_token
    if not spec.is_moe or k <= 0 or E <= k:
        return None
    e = (spec.params_b - spec.active_params_b) / (E - k)
    non_expert = spec.params_b - E * e
    if e <= 0 or non_expert < 0:
        return None
    return non_expert, e


def weights_read_bytes(spec: ModelSpec, batch: int, wdtype: str) -> float:
    """Bytes of weights read from memory in ONE decode step.

    Dense: all the weights, whatever the batch (one read serves every user).
    MoE:   non-expert weights + the experts touched by the batch. Assuming
    uniform routing, the expected number of distinct experts hit by `batch`
    tokens is  E * (1 - (1 - k/E)^batch).  Batch 1 -> k experts (= active
    params); large batch -> nearly all experts (= total params).
    If the MoE data is inconsistent we conservatively read all weights.
    """
    bpp = bytes_per_param(wdtype)
    split = moe_split(spec) if spec.is_moe else None
    if not spec.is_moe or split is None:
        return spec.params_b * GB * bpp
    non_expert, per_expert = split
    E, k = spec.experts, spec.experts_per_token
    touched = E * (1 - (1 - k / E) ** batch)
    return (non_expert + touched * per_expert) * GB * bpp


def kv_shard_factor(spec: ModelSpec, tp: int) -> int:
    """By how much tensor parallelism divides the KV cache per GPU.

    KV heads are split across TP ranks, but never below 1 head per rank:
    with tp > kv_heads the KV cache is duplicated. MLA latents are replicated.
    """
    if spec.mla_ratio < 1:
        return 1
    return max(1, min(tp, spec.kv_heads))


# --------------------------------------------------------------------------- #
# Communication (tensor parallelism)
# --------------------------------------------------------------------------- #
def gpu_link_bw_gbs(gpu, interconnect: str) -> float | None:
    """Per-direction NVLink bandwidth taken from the GPU catalog, if present.

    Vendor `nvlink_bw` figures are TOTAL bidirectional (A100 = 600, H100 = 900),
    so one direction is half. Returns None -> fall back to constants.py.
    """
    nv = getattr(gpu, "nvlink_gbs", None)
    if interconnect == "nvlink" and nv:
        return nv / 2
    return None


def tp_comm_time_s(spec: ModelSpec, n_tokens: int, tp: int,
                   interconnect: str = "nvlink",
                   link_bw_gbs: float | None = None) -> float:
    """Time spent in all-reduce per forward pass with tensor parallelism.

    Two all-reduces per layer (after attention and after the MLP). Ring
    all-reduce moves 2(tp-1)/tp x message size per GPU, plus a latency term:

        t = 2 x layers x ( latency + 2(tp-1)/tp x message / bandwidth )
        message = n_tokens x hidden_size x ACT_BYTES
    """
    if tp <= 1:
        return 0.0
    bw = (link_bw_gbs or INTERCONNECT_BW_GBS[interconnect]) * GB
    lat = INTERCONNECT_LATENCY_S[interconnect]
    message = n_tokens * spec.hidden_size * ACT_BYTES
    per_allreduce = lat + 2 * (tp - 1) / tp * message / bw
    return 2 * spec.layers * per_allreduce


# --------------------------------------------------------------------------- #
# Prefill
# --------------------------------------------------------------------------- #
def prefill_time_s(spec: ModelSpec, tokens: int, gpu, tp: int = 1,
                   wdtype: str = "fp16", interconnect: str = "nvlink",
                   mfu: float = MFU, include_attention: bool = True) -> float:
    """Compute-bound time to process `tokens` prompt tokens.

        FLOPs = 2 x active_params x tokens                (matrix multiplications)
              + 2 x layers x hidden x tokens^2            (causal attention, optional)
        time  = FLOPs / (peak_TFLOPS x MFU x tp)  +  TP communication

    The quadratic attention term is small below ~4k tokens and grows beyond.
    It ignores sliding-window layers, so it slightly overestimates for them.
    """
    flops = 2 * spec.active_params_b * GB * tokens
    if include_attention:
        flops += 2 * spec.layers * spec.hidden_size * tokens ** 2
    rate = peak_tflops(gpu, wdtype) * 1e12 * mfu * tp
    return flops / rate + tp_comm_time_s(spec, tokens, tp, interconnect,
                                      gpu_link_bw_gbs(gpu, interconnect))


# --------------------------------------------------------------------------- #
# Decode
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DecodeStep:
    mem_s: float
    compute_s: float
    comm_s: float
    tpot_s: float
    bottleneck: str


def decode_bytes_per_step(spec: ModelSpec, batch: int, seq_len: float,
                          kv_bytes_per_token: float, wdtype: str, tp: int) -> float:
    """Bytes read PER GPU in one decode step.

        weights_read / tp   +   batch x kv_bytes_per_token x seq_len / kv_shard
    """
    weights = weights_read_bytes(spec, batch, wdtype) / tp
    kv = batch * kv_bytes_per_token * seq_len / kv_shard_factor(spec, tp)
    return weights + kv


def decode_mem_time_s(bytes_read: float, gpu, mbu: float = MBU) -> float:
    """Time to stream `bytes_read` through the memory bus at MBU x peak."""
    return bytes_read / (_first(gpu, "bandwidth", "bandwidth_gbs") * GB * mbu)


def decode_compute_time_s(spec: ModelSpec, batch: int, gpu, tp: int = 1,
                          wdtype: str = "fp16", mfu: float = MFU) -> float:
    """Compute time of a decode step: each sequence costs 2 x active params.

    The small attention FLOPs over the context are neglected in decode.
    """
    flops = batch * 2 * spec.active_params_b * GB
    return flops / (peak_tflops(gpu, wdtype) * 1e12 * mfu * tp)


def decode_step(spec: ModelSpec, gpu, batch: int, seq_len: float,
                kv_bytes_per_token: float, wdtype: str = "fp16", tp: int = 1,
                interconnect: str = "nvlink", mbu: float = MBU,
                mfu: float = MFU) -> DecodeStep:
    """One decode step: TPOT = max(memory time, compute time) + TP communication."""
    mem = decode_mem_time_s(
        decode_bytes_per_step(spec, batch, seq_len, kv_bytes_per_token, wdtype, tp),
        gpu, mbu)
    comp = decode_compute_time_s(spec, batch, gpu, tp, wdtype, mfu)
    comm = tp_comm_time_s(spec, batch, tp, interconnect,
                          gpu_link_bw_gbs(gpu, interconnect))
    return DecodeStep(mem, comp, comm, max(mem, comp) + comm,
                      "memory" if mem >= comp else "compute")


def critical_batch_size(spec: ModelSpec, gpu, seq_len: float,
                        kv_bytes_per_token: float, wdtype: str = "fp16",
                        tp: int = 1, mbu: float = MBU, mfu: float = MFU,
                        max_batch: int = 65536) -> int | None:
    """Smallest batch where decode becomes compute-bound (None = never).

    Each extra sequence adds compute (2 x active params) but ALSO adds KV bytes
    to read. When the KV read per sequence costs more time than its compute,
    decode stays memory-bound at every batch size (typical for long contexts).
    """
    def compute_bound(b: int) -> bool:
        s = decode_step(spec, gpu, b, seq_len, kv_bytes_per_token, wdtype, tp,
                        mbu=mbu, mfu=mfu)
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
# Queueing (heuristic) and SLO check
# --------------------------------------------------------------------------- #
def queueing_factor(utilisation: float) -> float:
    """Heuristic TTFT inflation under load: 1 / (1 - rho), rho clipped at 0.95.

    M/M/1-style approximation. It captures that waiting time explodes as the
    system nears saturation; it is NOT an exact model of vLLM's scheduler.
    """
    rho = min(max(utilisation, 0.0), MAX_UTILISATION)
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
# Main entry point
# --------------------------------------------------------------------------- #
def estimate_performance(spec: ModelSpec, gpu, workload: Workload, batch: int,
                         kv_bytes_per_token: float, wdtype: str = "fp16",
                         tp: int = 1, interconnect: str = "nvlink",
                         mbu: float = MBU, mfu: float = MFU,
                         utilisation: float | None = None) -> PerfResult:
    """Predict TTFT, TPOT, throughput and latency for ONE configuration.

    `batch` = number of sequences decoded together (from resolve_concurrency).
    `kv_bytes_per_token` comes from memory.kv_cache_per_token (already includes
    the KV dtype and MLA compression).
    """
    if batch < 1:
        raise ValueError("batch must be >= 1")
    warnings: list[str] = []

    seq_len = avg_decode_seq_len(workload.input_tokens, workload.output_tokens,
                                 spec.max_ctx)
    if workload.input_tokens + workload.output_tokens > spec.max_ctx:
        warnings.append("input + output exceeds the model context window")
    if tp > spec.kv_heads and spec.mla_ratio >= 1:
        warnings.append(f"tp={tp} > kv_heads={spec.kv_heads}: KV cache is duplicated")
    if spec.is_moe and moe_split(spec) is None:
        warnings.append("inconsistent MoE data: reading all weights (conservative)")

    prompt = effective_prompt_len(workload.input_tokens, workload.prefix_hit_rate)
    prefill = prefill_time_s(spec, prompt, gpu, tp, wdtype, interconnect, mfu)
    step = decode_step(spec, gpu, batch, seq_len, kv_bytes_per_token, wdtype,
                       tp, interconnect, mbu, mfu)

    ttft = prefill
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
        prefill_time_s=prefill,
        warnings=warnings,
    )