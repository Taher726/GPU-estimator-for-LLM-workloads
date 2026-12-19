import pytest

from src.core.calc.parallelism import (
    replicas_needed,
    tp_comm_time_s,
    valid_tp_sizes,
    validate_parallelism,
)
from src.core.types import ModelSpec
from src.data.gpus.gpus import get_gpu


LLAMA_8B = ModelSpec(
    id="llama_3_8b",
    params_b=8.0,
    layers=32,
    kv_heads=8,
    head_dim=128,
    hidden_size=4096,
    max_ctx=8192,
)


def test_valid_tp_sizes_gqa():
    assert valid_tp_sizes(LLAMA_8B, max_gpus=8) == [1, 2, 4, 8]
    assert valid_tp_sizes(LLAMA_8B, max_gpus=4) == [1, 2, 4]


def test_valid_tp_sizes_mqa():
    mqa = ModelSpec(
        id="mqa",
        params_b=7.0,
        layers=32,
        kv_heads=1,
        head_dim=128,
        hidden_size=4096,
        max_ctx=8192,
    )
    assert valid_tp_sizes(mqa, max_gpus=8) == [1]


def test_valid_tp_sizes_mla():
    mla = ModelSpec(
        id="deepseek_v3",
        params_b=671.0,
        layers=61,
        kv_heads=1,
        head_dim=128,
        hidden_size=7168,
        max_ctx=131072,
        mla_ratio=0.1,
    )
    # 7168 // 128 = 56 attention heads -> divisible by 1, 2, 4, 8
    assert valid_tp_sizes(mla, max_gpus=8) == [1, 2, 4, 8]


def test_tp_comm_time_s():
    h100 = get_gpu("h100_sxm")
    assert tp_comm_time_s(LLAMA_8B, h100, tp=1, tokens=1) == 0.0
    assert tp_comm_time_s(LLAMA_8B, h100, tp=4, tokens=16) > 0.0


def test_replicas_needed():
    assert replicas_needed(250.0, 100.0) == 3
    assert replicas_needed(200.0, 100.0) == 2
    with pytest.raises(ValueError):
        replicas_needed(0, 100.0)


def test_validate_parallelism():
    ok, reason = validate_parallelism(LLAMA_8B, n_gpus=4, tp=2)
    assert ok and reason is None

    ok, reason = validate_parallelism(LLAMA_8B, n_gpus=3, tp=2)
    assert not ok and "multiple" in reason

    ok, reason = validate_parallelism(LLAMA_8B, n_gpus=16, tp=16)
    assert not ok and "valid" in reason
