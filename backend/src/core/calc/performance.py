from typing import Callable
from src.core.calc.hardware import (
    effective_bandwidth_gbs,
    interconnect_bw_gbs,
    interconnect_latency_s,
    link_kind,
)
from src.core.calc.memory import kv_cache_per_token_of, weights_gb
from src.core.calc.workload import avg_decode_seq_len, effective_prompt_len
from src.core.constants import ACT_BYTES, BYTES_PER_PARAM, GB, MFU
from src.core.types import ModelSpec, PerfResult, Workload
from src.data.gpus.gpus import GPU


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def peak_flops(gpu: GPU, dtype: str) -> float:
    if dtype in ("fp8", "int8") and gpu.tflops_int8:
        return gpu.tflops_int8 * 1e12
    return gpu.tflops_bf16 * 1e12 


def tp_comm_time_s(model: ModelSpec, gpu: GPU, tp: int, tokens: float) -> float:
    # Time GPUs spend exchanging results (tensor parallelism)
    if tp <= 1:
        return 0.0
    msg_bytes = tokens * model.hidden_size * ACT_BYTES
    transfer = 2 * (tp - 1) / tp * msg_bytes / (interconnect_bw_gbs(gpu) * GB)
    return 2 * model.layers * (interconnect_latency_s(gpu) + transfer)


# --------------------------------------------------------------------------- #
# DECODE: time per token
# --------------------------------------------------------------------------- #
def params_read_per_step_b(model: ModelSpec, batch: int) -> float:
    """Billions of parameters the GPUs must read for ONE decode step.

    Dense: all of them. MoE: with 1 request only the chosen experts are read,
    but a bigger batch touches more experts. Expected share of experts touched
    (uniform routing): c = 1 - (1 - k/E)^batch. Interpolates between
    `active_params` (batch 1) and `params` (large batch).
    """
    total, active = model.params_b, model.active_params_b
    if not model.is_moe or model.experts <= 0 or model.experts_per_token <= 0:
        return total
    share_one = model.experts_per_token / model.experts
    touched = 1 - (1 - share_one) ** batch
    return active + (total - active) * (touched - share_one) / (1 - share_one)


def decode_step_times(
    model: ModelSpec, gpu: GPU, tp: int, batch: int, ctx_len: float,
    dtype: str = "fp8", kv_bytes: float = 2.0,
) -> tuple[float, float, float]:
    # Memory: read the weights once + every request's KV cache, split over tp GPUs.
    weight_bytes = weights_gb(params_read_per_step_b(model, batch), BYTES_PER_PARAM[dtype]) * GB
    kv_bytes_read = batch * ctx_len * kv_cache_per_token_of(model, kv_bytes)
    mem_time = (weight_bytes + kv_bytes_read) / tp / (effective_bandwidth_gbs(gpu) * GB)

    # Compute: 2 FLOPs per active parameter per token.
    flops = 2 * model.active_params_b * 1e9 * batch
    compute_time = flops / (tp * peak_flops(gpu, dtype) * MFU)

    comm_time = tp_comm_time_s(model, gpu, tp, tokens=batch)
    return mem_time, compute_time, comm_time


# --------------------------------------------------------------------------- #
# PREFILL: time to first token
# --------------------------------------------------------------------------- #
def prefill_time_s(
    model: ModelSpec, gpu: GPU, tp: int, prompt_tokens: int,
    prefix_hit_rate: float = 0.0, dtype: str = "fp8",
) -> float:
    new = effective_prompt_len(prompt_tokens, prefix_hit_rate)
    cached = prompt_tokens - new

    linear_flops = 2 * model.active_params_b * 1e9 * new
    # Attention: 4 x hidden FLOPs per (token, earlier token) pair, per layer.
    # Pairs for positions cached..P-1 = (P^2 - cached^2) / 2.
    attn_flops = 2 * model.layers * model.hidden_size * (prompt_tokens**2 - cached**2)

    compute = (linear_flops + attn_flops) / (tp * peak_flops(gpu, dtype) * MFU)
    return compute + tp_comm_time_s(model, gpu, tp, tokens=new)


# --------------------------------------------------------------------------- #
# Everything together
# --------------------------------------------------------------------------- #
def estimate_performance(
    model: ModelSpec, gpu: GPU, tp: int, workload: Workload, batch: int,
    dtype: str = "fp8", kv_bytes: float = 2.0,
) -> PerfResult:
    """Predict TTFT, TPOT and throughput for `batch` concurrent requests."""
    if tp < 1 or batch < 1:
        raise ValueError("tp and batch must be >= 1")
    if dtype not in BYTES_PER_PARAM:
        raise ValueError(f"Unknown dtype '{dtype}'. Options: {list(BYTES_PER_PARAM)}")

    ctx = avg_decode_seq_len(workload.input_tokens, workload.output_tokens, model.max_ctx)
    mem_t, comp_t, comm_t = decode_step_times(model, gpu, tp, batch, ctx, dtype, kv_bytes)

    tpot = max(mem_t, comp_t) + comm_t          # roofline: the slower one wins
    ttft = prefill_time_s(model, gpu, tp, workload.input_tokens,
                          workload.prefix_hit_rate, dtype)

    warnings: list[str] = []
    if workload.input_tokens + workload.output_tokens > model.max_ctx:
        warnings.append(
            f"prompt + output exceeds the model context ({model.max_ctx} tokens)")
    if tp > 1 and link_kind(gpu) == "pcie":
        warnings.append("tensor parallelism over PCIe (no NVLink): communication is slow")

    return PerfResult(
        batch=batch,
        ttft_s=ttft,
        tpot_s=tpot,
        throughput_tok_s=batch / tpot,
        e2e_latency_s=ttft + workload.output_tokens * tpot,
        bottleneck="memory" if mem_t >= comp_t else "compute",
        decode_mem_time_s=mem_t,
        decode_compute_time_s=comp_t,
        tp_comm_time_s=comm_t,
        prefill_time_s=ttft,
        warnings=warnings,
    )


def make_perf_fn(
    model: ModelSpec, gpu: GPU, tp: int, workload: Workload,
    dtype: str = "fp8", kv_bytes: float = 2.0,
) -> Callable[[int], PerfResult]:
    """Fix everything except the batch: the shape `resolve_concurrency` expects."""
    return lambda batch: estimate_performance(model, gpu, tp, workload, batch, dtype, kv_bytes)