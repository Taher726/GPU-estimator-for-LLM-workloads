"""Parallelism module: valid TP sizes, all-reduce communication cost, DP replicas."""
from __future__ import annotations

import math

from src.core.calc.hardware import interconnect_bw_gbs, interconnect_latency_s
from src.core.constants import ACT_BYTES, BYTES_PER_PARAM, GB
from src.core.types import GPU, ModelSpec


def valid_tp_sizes(model: ModelSpec, max_gpus: int = 8) -> list[int]:
    """Return power-of-2 TP sizes in [1, max_gpus] compatible with the model heads."""
    if max_gpus < 1:
        raise ValueError("max_gpus must be >= 1")

    if model.query_heads:
        q_heads = model.query_heads
    elif model.head_dim > 0:
        q_heads = max(1, model.hidden_size // model.head_dim)
    else:
        q_heads = 1
    sizes: list[int] = []
    tp = 1
    while tp <= max_gpus:
        q_ok = q_heads % tp == 0
        if model.mla_ratio < 1:  # MLA: latent cache is replicated, not sharded by head
            kv_ok = True
        else:
            kv_ok = model.kv_heads > 0 and (
                model.kv_heads % tp == 0 or tp % model.kv_heads == 0
            )
        if tp == 1 or (q_ok and kv_ok):
            sizes.append(tp)
        tp *= 2
    return sizes


def tp_comm_time_s(model: ModelSpec, gpu: GPU, tp: int, tokens: float) -> float:
    """All-reduce communication time per forward pass (2 all-reduces per layer)."""
    if tp <= 1:
        return 0.0
    msg_bytes = tokens * model.hidden_size * ACT_BYTES
    transfer = 2 * (tp - 1) / tp * msg_bytes / (interconnect_bw_gbs(gpu) * GB)
    return 2 * model.layers * (interconnect_latency_s(gpu) + transfer)


def replicas_needed(target_throughput: float, throughput_per_replica: float) -> int:
    """Number of data-parallel replicas needed to hit target_throughput."""
    if target_throughput <= 0 or throughput_per_replica <= 0:
        raise ValueError("target_throughput and throughput_per_replica must be > 0")
    return math.ceil(target_throughput / throughput_per_replica)


def validate_parallelism(
    model: ModelSpec,
    n_gpus: int,
    tp: int,
    weight_dtype: str = "fp16",
    kv_dtype: str = "fp16",
) -> tuple[bool, str | None]:
    """Step 0 check: validate TP/DP geometry and dtypes."""
    if n_gpus < 1 or tp < 1:
        return False, "n_gpus and tp must be >= 1"
    if n_gpus % tp != 0:
        return False, f"n_gpus ({n_gpus}) must be a multiple of tp ({tp})"
    if tp not in valid_tp_sizes(model, max_gpus=n_gpus):
        return False, (
            f"tp={tp} is not valid for {model.id} "
            f"(valid: {valid_tp_sizes(model, max_gpus=n_gpus)})"
        )
    if weight_dtype not in BYTES_PER_PARAM:
        return False, f"Unknown weight_dtype '{weight_dtype}'"
    if kv_dtype not in BYTES_PER_PARAM:
        return False, f"Unknown kv_dtype '{kv_dtype}'"
    return True, None
