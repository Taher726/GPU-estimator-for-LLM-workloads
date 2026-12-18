import pytest
from src.data.gpus.gpus import GPUS, get_gpu, list_gpus


def test_all_131_loaded():
    assert len(GPUS) == 131


def test_l40s_values():
    g = get_gpu("l40s")
    assert (g.vram_gb, g.bandwidth_gbs, g.bw_utilization) == (48, 864, 0.75)


def test_lookup_by_display_name():
    assert get_gpu("L40S").id == "l40s"


def test_unknown_gpu():
    with pytest.raises(ValueError):
        get_gpu("does-not-exist")


def test_default_list_is_datacenter_only():
    assert all(g.tier == "datacenter" for g in list_gpus())
    assert len(list_gpus()) == 31


def test_sane_values():
    for g in GPUS.values():
        assert g.vram_gb > 0 and g.bandwidth_gbs > 0 and g.tflops_bf16 > 0
        assert 0 < g.bw_utilization <= 1