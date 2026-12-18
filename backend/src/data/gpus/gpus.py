from dataclasses import dataclass
import json
from pathlib import Path

DATA_FILE = Path(__file__).with_name("nvidia-gpus.json")

@dataclass(frozen=True)
class GPU:
    id: str
    name: str
    tier: str  # "datacenter", "workstation" or "consumer"
    vram_gb: float
    bandwidth_gbs: float
    bw_utilization: float
    tflops_bf16: float
    tflops_int8: float | None = None
    tflops_int4: float | None = None
    nvlink_gbs: float | None = None

def _load(path: Path = DATA_FILE) -> dict[str, GPU]:
    with path.open(encoding="utf-8-sig") as f:
        rows = json.load(f)
    return {
        r["id"]: GPU(
            id=r["id"],
            name=r["name"],
            tier=r["tier"],
            vram_gb=r["vram"],
            bandwidth_gbs=r["bw"],
            bw_utilization=r["bwUtilization"],
            tflops_bf16=r["bf16"],
            tflops_int8=r.get("int8"),
            tflops_int4=r.get("int4"),
            nvlink_gbs=r.get("nvlink_bw"),
        )
        for r in rows
    }

GPUS: dict[str, GPU] = _load()

def get_gpu(key: str) -> GPU:
    # Find a GPU by id ("h100_sxm") or by display name ("H100 SXM")
    if key in GPUS:
        return GPUS[key]
    for gpu in GPUS.values():
        if gpu.name.lower() == key.lower():
            return gpu
    raise ValueError(f"Unknown GPU '{key}'. Available ids: {list(GPUS)}")


def list_gpus(tiers: tuple[str, ...] = ("datacenter",)) -> list[GPU]:
    return [g for g in GPUS.values() if g.tier in tiers]