"""GPU catalog: convenient package-level access to the NVIDIA GPU database."""
from src.data.gpus.gpus import GPUS, GPU, get_gpu, list_gpus

__all__ = ["GPUS", "GPU", "get_gpu", "list_gpus"]
