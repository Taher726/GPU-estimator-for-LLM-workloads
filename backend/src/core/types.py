"""Shared data types for the estimator"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    """Geometry of a model, taken from the catalog JSON or HF config.json."""

    id: str
    params_b: float            # total parameters, in billions
    layers: int
    kv_heads: int
    head_dim: int
    hidden_size: int
    max_ctx: int
    type: str = "dense"        # "dense" | "moe"
    active_params_b: float | None = None   # MoE: parameters used per token
    experts: int = 0           # MoE: number of routed experts
    experts_per_token: int = 0 # MoE: top-k
    query_heads: int | None = None # attention heads; MLA models must declare it
    mla_ratio: float = 1.0     # < 1 for MLA models (KV compression)

    def __post_init__(self) -> None:
        if self.active_params_b is None:
            object.__setattr__(self, "active_params_b", self.params_b)

    @property
    def is_moe(self) -> bool:
        return self.type == "moe"

    @classmethod
    def from_dict(cls, d: dict) -> "ModelSpec":
        """Build from one entry of the models JSON catalog."""
        return cls(
            id=d["id"],
            params_b=d["params"],
            layers=d["layers"],
            kv_heads=d["kv_heads"],
            head_dim=d["head_dim"],
            hidden_size=d["hidden_size"],
            max_ctx=d["max_ctx"],
            type=d.get("type", "dense"),
            active_params_b=d.get("active_params"),
            experts=d.get("experts", 0),
            experts_per_token=d.get("experts_per_token", 0),
            query_heads=d.get("query_heads") or d.get("attention_heads"),
            mla_ratio=d.get("mla_ratio") or 1.0,
        )


@dataclass(frozen=True)
class GPU:
    id: str
    name: str
    tier: str  # "datacenter", "workstation" or "consumer"
    vram_gb: float
    bandwidth_gbs: float
    bw_utilization: float | None   # None -> use constants.MBU
    tflops_bf16: float
    tflops_int8: float | None = None
    tflops_int4: float | None = None
    nvlink_gbs: float | None = None
    price_hour: float | None = None   # fill in later for cost-based ranking
    image_url: str | None = None


@dataclass(frozen=True)
class Workload:
    """What the user wants to serve. Give EITHER users OR rps."""

    input_tokens: int
    output_tokens: int
    users: int | None = None
    rps: float | None = None
    active_ratio: float = 0.2       # share of users generating at any moment
    prefix_hit_rate: float = 0.0    # share of the prompt served from prefix cache
    ttft_target_s: float | None = None
    tpot_target_s: float | None = None

    def __post_init__(self) -> None:
        if self.input_tokens <= 0 or self.output_tokens <= 0:
            raise ValueError("input_tokens and output_tokens must be > 0")
        if (self.users is None) == (self.rps is None):
            raise ValueError("Provide exactly one of `users` or `rps`")
        if self.users is not None and self.users <= 0:
            raise ValueError("users must be > 0")
        if self.rps is not None and self.rps <= 0:
            raise ValueError("rps must be > 0")
        if not 0 < self.active_ratio <= 1:
            raise ValueError("active_ratio must be in (0, 1]")
        if not 0 <= self.prefix_hit_rate < 1:
            raise ValueError("prefix_hit_rate must be in [0, 1)")


@dataclass(frozen=True)
class PerfResult:
    """Performance prediction for ONE configuration at a given batch size."""

    batch: int                     # concurrent sequences decoded together
    ttft_s: float                  # time to first token
    tpot_s: float                  # time per output token
    throughput_tok_s: float        # tokens/s summed over all sequences
    e2e_latency_s: float           # ttft + output_tokens * tpot
    bottleneck: str                # "memory" | "compute" (decode phase)
    decode_mem_time_s: float
    decode_compute_time_s: float
    tp_comm_time_s: float
    prefill_time_s: float
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ConcurrencyResult:
    """Outcome of resolving 'how many requests run at the same time'."""

    concurrent_requests: float     # Little's law / users x active_ratio
    batch: int                     # integer batch actually used (>= 1)
    latency_s: float | None        # W used for Little's law (RPS route)
    converged: bool
    saturated: bool                # demand exceeds what max_batch can serve
    iterations: int
    perf: PerfResult | None = None