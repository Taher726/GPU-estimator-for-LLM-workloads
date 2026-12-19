from src.core.constants import GB

def weights_gb(params_billion: float, bytes_per_param: float) -> float:
    # Example: 70B params at FP8 (1 byte each) = 70GB
    return params_billion * bytes_per_param 

def kv_cache_per_token(n_layers: int, n_kv_heads: int, head_dim: int,
                       kv_bytes: float = 2.0, mla_ratio: float = 1.0) -> float:
    # Note: The factor 2 is for Keys AND Values.
    # mla_ratio < 1 for MLA models (DeepSeek): the cache is compressed.
    return 2 * n_layers * n_kv_heads * head_dim * kv_bytes * mla_ratio

def kv_shard_factor(model, tp: int) -> int:
    # By how much tensor parallelism divides the KV cache per GPU.
    # KV heads are split across ranks but never below one head per rank, so with
    # tp > kv_heads the cache is duplicated. MLA latents are replicated.
    if model.mla_ratio < 1:
        return 1
    return max(1, min(tp, model.kv_heads))

def kv_cache_gb(concurrent_requests: float, tokens_per_request: float, kv_per_token_bytes: float) -> float:    # Total KV cache for all requests running at the same time
    return concurrent_requests * tokens_per_request * kv_per_token_bytes / GB

def overhead_gb(n_gpus: int, per_gpu_gb: float = 3.0) -> float:
    # Activations, CUDA context, fragmentation. Rough assumption: ~3 GB per GPU
    return n_gpus * per_gpu_gb

def usable_gb(n_gpus: int, vram_gb: float, utilization: float = 0.9) -> float:
    # Memory vLLM may use (gpu_memory_utilization, default 0.9)
    return n_gpus * vram_gb * utilization

def check_memory(
    weights: float, kv_cache: float, n_gpus: int, vram_gb: float,
    utilization: float = 0.9, per_gpu_overhead_gb: float = 3.0,
) -> dict:
    needed = weights + kv_cache + overhead_gb(n_gpus, per_gpu_overhead_gb)
    available = usable_gb(n_gpus, vram_gb, utilization)
    return {
        "weights_gb": weights,
        "kv_cache_gb": kv_cache,
        "needed_gb": needed,
        "available_gb": available,
        "fits": needed <= available,
    }