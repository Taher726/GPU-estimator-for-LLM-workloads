from dataclasses import dataclass

@dataclass(frozen=True)
class GPU:
    name: str
    vram_gpu: float
    bandwidth: float
    tflops_fp16: float
    tflops_fp8: float | None = None

GPUS: dict[str, GPU] = {
    "A100-40GB": GPU("A100-40GB", 40, 1555, 312),
    "A100-80GB": GPU("A100-80GB", 80, 2039, 312),
    "L40S": GPU("L40S", 48, 864, 362, 733),
    "H100-80GB": GPU("H100-80GB", 80, 3350, 989, 1979),
    "H200-141GB": GPU("H200-141GB", 141, 4800, 989, 1979),
}

def get_gpu(name: str) -> GPU:
    try:
        return GPUS[name]
    except KeyError:
        raise ValueError(f"Unknown GPU '{name}'. Available: {list(GPUS)}") from None