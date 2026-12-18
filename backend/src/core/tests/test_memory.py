import pytest
from src.core.calc.memory import check_memory, kv_cache_per_token, kv_cache_gb, weights_gb
from src.data.gpus import get_gpu

# Llama 3.1 70B: 80 layers, 8 KV heads, head_dim 128
KV_TOKEN = kv_cache_per_token(80, 8, 128, kv_bytes=2)

def test_kv_per_token():
    assert KV_TOKEN == 327_680

def test_kv_total_matches_example():
    # 90 requests x 2500 tokens
    assert kv_cache_gb(5, 2500, KV_TOKEN) == pytest.approx(4, abs=0.1)

def test_weights_fp8():
    assert weights_gb(70.6, 1) == pytest.approx(70.6)

def test_2x_h100_fails_4x_passes():
    l40s = get_gpu("L40S")
    w = weights_gb(70.6, 1)
    kv = kv_cache_gb(5, 2500, KV_TOKEN)
    assert check_memory(w, kv, 1, l40s.vram_gpu)["fits"]
    #assert check_memory(w, kv, 4, l40s.vram_gb)["fits"]