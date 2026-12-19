"""Catalog endpoints: models, GPUs, dtypes and valid tensor-parallel sizes."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from src.api.deps import GPUS, MODELS
from src.api.schemas import DtypeOut, GpuOut, ModelOut
from src.core.calc.performance import valid_tp_sizes
from src.core.constants import BYTES_PER_PARAM

router = APIRouter()

# Human labels for the weight dtypes allowed by the estimator.
_DTYPE_LABELS = {
    "fp32": "Full precision (fp32)",
    "fp16": "No quantization (fp16)",
    "bf16": "No quantization (bf16)",
    "fp8": "FP8 quantized weights",
    "int8": "INT8 weight-only quantization",
    "int4": "INT4 weight-only quantization",
}


@router.get("/models", response_model=list[ModelOut])
def list_models(status: Optional[str] = Query(default=None)) -> list[ModelOut]:
    # NOTE: ModelSpec carries geometry only (id/type/params/active_params/
    # max_ctx). name/tags/status/released exist in the JSON rows but are not
    # fields of ModelSpec, so they are not exposed here; see the delivery notes.
    models = sorted(MODELS.values(), key=lambda m: m.id)
    return [
        ModelOut(
            id=m.id,
            type=m.type,
            params=m.params_b,
            active_params=m.active_params_b,
            max_ctx=m.max_ctx,
        )
        for m in models
    ]


@router.get("/gpus", response_model=list[GpuOut])
def list_gpus() -> list[GpuOut]:
    return [
        GpuOut(
            id=g.id,
            name=g.name,
            vram_gb=g.vram_gb,
            bandwidth_gbs=g.bandwidth_gbs,
            has_nvlink=bool(g.nvlink_gbs),
            image_url=g.image_url,
        )
        for g in sorted(GPUS.values(), key=lambda g: g.id)
    ]


@router.get("/dtypes", response_model=list[DtypeOut])
def list_dtypes() -> list[DtypeOut]:
    return [
        DtypeOut(id=d, label=_DTYPE_LABELS.get(d, d))
        for d in BYTES_PER_PARAM
    ]


@router.get("/models/{model_id}/valid-tp", response_model=list[int])
def valid_tp(model_id: str, max_gpus: int = Query(default=8, ge=1)) -> list[int]:
    model = MODELS.get(model_id)
    if model is None:
        raise HTTPException(status_code=404,
                            detail=f"unknown model_id '{model_id}'")
    return valid_tp_sizes(model, max_gpus)
