"""POST /estimate: one configuration in, one verdict out."""
from __future__ import annotations

import dataclasses
from itertools import product

from fastapi import APIRouter, HTTPException

from src.api.deps import GPUS, MODELS
from src.api.schemas import (
    DeploymentOption,
    EngineIn,
    EstimateOut,
    EstimateRequest,
    InventoryEstimateOut,
    InventoryRequest,
)
from src.core.calc.estimator import EngineConfig, estimate
from src.core.calc.performance import valid_tp_sizes
from src.core.constants import DEFAULT_MAX_NUM_SEQS
from src.core.types import Workload

router = APIRouter()


@router.post("/estimate", response_model=EstimateOut)
def run_estimate(req: EstimateRequest) -> EstimateOut:
    model = MODELS.get(req.model_id)
    if model is None:
        raise HTTPException(status_code=404,
                            detail=f"unknown model_id '{req.model_id}'")
    gpu = GPUS.get(req.gpu_id)
    if gpu is None:
        raise HTTPException(status_code=404,
                            detail=f"unknown gpu_id '{req.gpu_id}'")

    w = req.workload
    workload_kwargs: dict = {
        "input_tokens": w.input_tokens,
        "output_tokens": w.output_tokens,
        "active_ratio": w.active_ratio,
        "prefix_hit_rate": w.prefix_hit_rate,
    }
    if w.users is not None:
        workload_kwargs["users"] = w.users
    else:
        workload_kwargs["rps"] = w.rps
    if w.ttft_target_s is not None:
        workload_kwargs["ttft_target_s"] = w.ttft_target_s
    if w.tpot_target_s is not None:
        workload_kwargs["tpot_target_s"] = w.tpot_target_s
    workload = Workload(**workload_kwargs)

    engine_in: EngineIn = req.engine or EngineIn()
    engine = EngineConfig(
        kv_bytes=engine_in.kv_bytes,
        gpu_memory_utilization=engine_in.gpu_memory_utilization,
        per_gpu_overhead_gb=engine_in.per_gpu_overhead_gb,
        max_num_seqs=engine_in.max_num_seqs or DEFAULT_MAX_NUM_SEQS,
    )

    # Impossible setups are verdicts: they come back as Estimate with
    # ok=False and populated errors, never as HTTP errors.
    result = estimate(model, req.dtype, gpu, req.n_gpus, req.tp, workload, engine)

    payload = dataclasses.asdict(result)
    payload["ok"] = result.ok                      # property: skipped by asdict
    return EstimateOut(**payload)


@router.post("/estimate-inventory", response_model=InventoryEstimateOut)
def run_inventory_estimate(req: InventoryRequest) -> InventoryEstimateOut:
    """
    Given a user's GPU inventory, return all viable deployment options ranked by performance.
    """
    model = MODELS.get(req.model_id)
    if model is None:
        raise HTTPException(status_code=404,
                            detail=f"unknown model_id '{req.model_id}'")

    # Validate all GPUs exist
    for inv_gpu in req.inventory:
        if inv_gpu.gpu_id not in GPUS:
            raise HTTPException(status_code=404,
                                detail=f"unknown gpu_id '{inv_gpu.gpu_id}'")

    # Build workload and engine config
    w = req.workload
    workload_kwargs: dict = {
        "input_tokens": w.input_tokens,
        "output_tokens": w.output_tokens,
        "active_ratio": w.active_ratio,
        "prefix_hit_rate": w.prefix_hit_rate,
    }
    if w.users is not None:
        workload_kwargs["users"] = w.users
    else:
        workload_kwargs["rps"] = w.rps
    if w.ttft_target_s is not None:
        workload_kwargs["ttft_target_s"] = w.ttft_target_s
    if w.tpot_target_s is not None:
        workload_kwargs["tpot_target_s"] = w.tpot_target_s
    workload = Workload(**workload_kwargs)

    engine_in: EngineIn = req.engine or EngineIn()
    engine = EngineConfig(
        kv_bytes=engine_in.kv_bytes,
        gpu_memory_utilization=engine_in.gpu_memory_utilization,
        per_gpu_overhead_gb=engine_in.per_gpu_overhead_gb,
        max_num_seqs=engine_in.max_num_seqs or DEFAULT_MAX_NUM_SEQS,
    )

    # Generate all possible configurations from inventory
    options: list[DeploymentOption] = []

    for inv_gpu in req.inventory:
        gpu = GPUS[inv_gpu.gpu_id]
        max_gpus = inv_gpu.quantity

        # Try all valid TP sizes for this GPU count
        valid_tps = valid_tp_sizes(model, max_gpus)

        for tp in valid_tps:
            # Try all possible GPU counts that work with this TP
            for n_gpus in range(tp, max_gpus + 1, tp):
                result = estimate(model, req.dtype, gpu, n_gpus, tp, workload, engine)

                # Only include configurations that fit and are valid
                if not result.fits or not result.valid:
                    continue

                # Calculate performance score
                # Higher is better: based on throughput, memory efficiency, and GPU count
                throughput_score = result.throughput_tok_s or 0
                memory_efficiency = 1.0 - (result.memory.free_gb / result.memory.usable_gb) if result.memory else 0
                gpu_efficiency = 1.0 / n_gpus  # Prefer fewer GPUs

                # Weighted score
                performance_score = (
                    throughput_score * 0.5 +
                    memory_efficiency * 1000 * 0.3 +
                    gpu_efficiency * 1000 * 0.2
                )

                # Add NVLink bonus
                if gpu.nvlink_gbs and tp > 1:
                    performance_score *= 1.1

                # Generate reason
                reason_parts = []
                if n_gpus == 1:
                    reason_parts.append("Single GPU deployment")
                else:
                    reason_parts.append(f"{n_gpus}× {gpu.name} with TP={tp}")

                if result.meets_slo:
                    reason_parts.append("meets SLO")
                
                if result.memory:
                    free_pct = (result.memory.free_gb / result.memory.usable_gb) * 100
                    if free_pct > 50:
                        reason_parts.append("high memory headroom")
                    elif free_pct < 10:
                        reason_parts.append("tight memory fit")

                reason = ", ".join(reason_parts)

                # Convert estimate to EstimateOut
                payload = dataclasses.asdict(result)
                payload["ok"] = result.ok
                estimate_out = EstimateOut(**payload)

                options.append(DeploymentOption(
                    rank=0,  # Will be set after sorting
                    gpu_id=gpu.id,
                    gpu_name=gpu.name,
                    n_gpus=n_gpus,
                    tp=tp,
                    estimate=estimate_out,
                    performance_score=performance_score,
                    reason=reason,
                ))

    # Sort by performance score (descending) and assign ranks
    options.sort(key=lambda x: x.performance_score, reverse=True)
    for idx, option in enumerate(options, start=1):
        option.rank = idx

    return InventoryEstimateOut(options=options)
