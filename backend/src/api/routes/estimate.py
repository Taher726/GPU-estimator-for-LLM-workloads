"""POST /estimate: one configuration in, one verdict out."""
from __future__ import annotations

import dataclasses

from fastapi import APIRouter, HTTPException

from src.api.deps import GPUS, MODELS
from src.api.schemas import EngineIn, EstimateOut, EstimateRequest
from src.core.calc.estimator import EngineConfig, estimate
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
