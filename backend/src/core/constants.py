GB = 1e9

# --- Efficiency factors (fraction of the theoretical peak actually reached) ---
MBU = 0.65   # Model Bandwidth Utilization, decode phase (memory bound)
MFU = 0.50   # Model FLOPs Utilization, prefill / compute bound

# --- Precision ---------------------------------------------------------------
# Bytes per weight. INT4 is above 0.5 because scales / zero-points are stored too.
BYTES_PER_PARAM = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.55,
}
ACT_BYTES = 2.0  # activations exchanged between GPUs (FP16/BF16)

# --- Interconnect (per direction, effective) --------------------------------
INTERCONNECT_BW_GBS = {"nvlink": 300.0, "pcie": 24.0}
INTERCONNECT_LATENCY_S = {"nvlink": 8e-6, "pcie": 20e-6}

# --- Serving limits ----------------------------------------------------------
# vLLM `--max-num-seqs`. 256 is a common default but it depends on the version.
DEFAULT_MAX_NUM_SEQS = 256

# Queueing: utilisation is clipped here so the 1/(1-rho) factor stays finite.
MAX_UTILISATION = 0.95

# Interconnect effective rates (hardware.py)
NVLINK_LINK_EFFICIENCY = 0.65
PCIE_BW_GBS = 24.0   # effective, per direction