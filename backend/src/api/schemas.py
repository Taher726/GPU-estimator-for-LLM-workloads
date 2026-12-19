"""Pydantic v2 request/response models for the API.

Only request validation and response shaping live here; every rule mirrored
from src/core (exactly one of users/rps, active_ratio bounds, dtype keys) is
expressed once in Pydantic so malformed requests fail with 422 before any
core code runs.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, model_validator


# --------------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------------- #
class WorkloadIn(BaseModel):
    input_tokens: int = Field(gt=0)
    output_tokens: int = Field(gt=0)
    users: Optional[int] = Field(default=None, gt=0)
    rps: Optional[float] = Field(default=None, gt=0)
    active_ratio: float = Field(default=0.2, gt=0, le=1)
    prefix_hit_rate: float = Field(default=0.0, ge=0, lt=1)
    ttft_target_s: Optional[float] = Field(default=None, gt=0)
    tpot_target_s: Optional[float] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _exactly_one_traffic_route(self) -> "WorkloadIn":
        if (self.users is None) == (self.rps is None):
            raise ValueError("provide exactly one of 'users' or 'rps'")
        return self


class EngineIn(BaseModel):
    kv_bytes: float = Field(default=2.0, gt=0)
    gpu_memory_utilization: float = Field(default=0.9, gt=0, le=1)
    per_gpu_overhead_gb: float = Field(default=3.0, ge=0)
    max_num_seqs: Optional[int] = Field(default=None, gt=0)


class EstimateRequest(BaseModel):
    model_id: str = Field(min_length=1)
    dtype: str = Field(min_length=1)          # required, no default
    gpu_id: str = Field(min_length=1)
    n_gpus: int = Field(gt=0)
    tp: int = Field(gt=0)
    workload: WorkloadIn
    engine: Optional[EngineIn] = None


class InventoryGpu(BaseModel):
    gpu_id: str = Field(min_length=1)
    quantity: int = Field(gt=0)


class InventoryRequest(BaseModel):
    model_id: str = Field(min_length=1)
    dtype: str = Field(min_length=1)
    inventory: list[InventoryGpu] = Field(min_length=1)
    workload: WorkloadIn
    engine: Optional[EngineIn] = None


# --------------------------------------------------------------------------- #
# Responses
# --------------------------------------------------------------------------- #
class MemoryOut(BaseModel):
    usable_gb: float
    weights_gb: float
    kv_gb: float
    overhead_gb: float
    free_gb: float
    kv_per_seq_gb: float


class EstimateOut(BaseModel):
    ok: bool                                  # Estimate.ok is a property: added here
    valid: bool
    fits: bool
    meets_slo: bool
    n_gpus: int
    tp: int
    replicas: int
    memory: Optional[MemoryOut] = None
    max_concurrent_seqs: int
    concurrent_requests: float
    batch: int
    ttft_s: Optional[float] = None
    tpot_s: Optional[float] = None
    e2e_latency_s: Optional[float] = None
    throughput_tok_s: Optional[float] = None
    bottleneck: Optional[str] = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    slo_problems: list[str] = Field(default_factory=list)


class DeploymentOption(BaseModel):
    rank: int
    gpu_id: str
    gpu_name: str
    n_gpus: int
    tp: int
    estimate: EstimateOut
    performance_score: float
    reason: str


class InventoryEstimateOut(BaseModel):
    options: list[DeploymentOption]


class ModelOut(BaseModel):
    id: str
    type: str
    params: float
    active_params: float
    max_ctx: int


class GpuOut(BaseModel):
    id: str
    name: str
    vram_gb: float
    bandwidth_gbs: float
    has_nvlink: bool
    image_url: Optional[str] = None


class DtypeOut(BaseModel):
    id: str
    label: str
