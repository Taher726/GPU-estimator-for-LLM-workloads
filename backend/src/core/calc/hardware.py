from src.core.constants import (
    MBU, INTERCONNECT_LATENCY_S, PCIE_BW_GBS, NVLINK_LINK_EFFICIENCY
)
from src.data.gpus.gpus import GPU


def bandwidth_utilization(gpu: GPU) -> float:
    # Share of the memory bandwidth really reached while decoding
    return gpu.bw_utilization if gpu.bw_utilization is not None else MBU


def effective_bandwidth_gbs(gpu: GPU) -> float:
    return gpu.bandwidth_gbs * bandwidth_utilization(gpu)


def link_kind(gpu: GPU) -> str:
    return "nvlink" if gpu.nvlink_gbs else "pcie"

def interconnect_bw_gbs(gpu: GPU) -> float:
    if gpu.nvlink_gbs:
        return gpu.nvlink_gbs / 2 * NVLINK_LINK_EFFICIENCY
    return PCIE_BW_GBS


def interconnect_latency_s(gpu: GPU) -> float:
    return INTERCONNECT_LATENCY_S[link_kind(gpu)]