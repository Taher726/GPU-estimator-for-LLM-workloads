from dataclasses import dataclass
import json
import re
from pathlib import Path
from src.core.types import GPU

DATA_FILE = Path(__file__).with_name("nvidia-gpus.json")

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
            image_url=r.get("img"),
        )
        for r in rows
    }

GPUS: dict[str, GPU] = _load()

def _match_tokens(gpu: "GPU", tokens: list[str]) -> bool:
    # Every query token (letters/digits runs) must appear in the GPU's id,
    # name or VRAM size. "80gb" is collapsed to "80g" beforehand so that both
    # spellings match ids like a100_sxm_80g and names like "A100 SXM4 80GB".
    hay = re.sub(r"[^a-z0-9]", "", f"{gpu.id} {gpu.name} {gpu.vram_gb}g").lower()
    return all(t in hay for t in tokens)


def get_gpu(key: str) -> GPU:
    # Find a GPU by id ("h100_sxm"), by display name ("H100 SXM"), or by a
    # loose description ("A100-80GB") that matches every token of the key.
    key = key.strip()
    if key.lower() in GPUS:
        return GPUS[key.lower()]
    for gpu in GPUS.values():
        if gpu.name.lower() == key.lower():
            return gpu
    tokens = [t[:-1] if t.endswith("gb") else t
              for t in re.findall(r"[a-z0-9]+", key.lower())]
    candidates = [g for g in GPUS.values() if tokens and _match_tokens(g, tokens)]
    if candidates:
        # Ambiguous keys (e.g. A100-80GB, several variants) resolve to the
        # fastest datacenter SKU, so results are deterministic.
        return max(candidates, key=lambda g: (g.tier == "datacenter", g.bandwidth_gbs))
    raise ValueError(f"Unknown GPU '{key}'. Available ids: {list(GPUS)}")


def list_gpus(tiers: tuple[str, ...] = ("datacenter",)) -> list[GPU]:
    return [g for g in GPUS.values() if g.tier in tiers]