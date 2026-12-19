# Formulas

Every formula the calculator uses, with units, where it lives in the code, and where it comes from. The target engine is **vLLM**. All results are **estimates** from an analytical (roofline) model, not benchmarks.

## 0. Conventions

**Units**

| Quantity | Unit |
|---|---|
| Parameter counts (`params_b`, `active_params_b`) | billions |
| Memory in the ledger | GB (the `GB` constant in `constants.py`) |
| Time | seconds |
| Bandwidth | GB/s |
| Compute | FLOP/s (catalog TFLOPS x 1e12) |
| Throughput | tokens/s |

**Symbols**

| Symbol | Meaning | Code |
|---|---|---|
| `P` | total parameters (billions) | `model.params_b` |
| `A` | active parameters per token (billions). Equal to `P` for dense models | `model.active_params_b` |
| `L` | number of layers | `model.layers` |
| `Hkv` | number of KV heads | `model.kv_heads` |
| `d` | head dimension | `model.head_dim` |
| `h` | hidden size | `model.hidden_size` |
| `b_w` | bytes per weight parameter (depends on dtype) | `BYTES_PER_PARAM[dtype]` |
| `b_kv` | bytes per KV element (2 = fp16, 1 = fp8) | `engine.kv_bytes` |
| `r_mla` | MLA compression ratio (1.0 when the model has no MLA) | `model.mla_ratio` |
| `tp` | tensor-parallel size | `tp` |
| `B` | decode batch (concurrent sequences in one replica) | `batch` |
| `ctx` | average context length during decode | `avg_decode_seq_len` |
| `BW` | effective memory bandwidth = `bandwidth_gbs x MBU` | `effective_bandwidth_gbs` |
| `F` | peak dense FLOP/s for the dtype | `peak_flops` |

**Calibration constants** (values live in `constants.py`, not here): `MFU` (share of peak compute really reached), `MBU` (share of peak memory bandwidth really reached, overridable per GPU with `gpu.bw_utilization`), `ACT_BYTES` (bytes per activation element sent between GPUs), `PCIE_BW_GBS`, `NVLINK_LINK_EFFICIENCY`, `INTERCONNECT_LATENCY_S`, `DEFAULT_MAX_NUM_SEQS`.

## 1. Workload: how many requests at once (`workload.py`)

```
concurrent requests   = users x active_ratio                       (users route)
concurrent requests   = rps x latency                              (Little's law, rps route)
rps                   = users / (think_time + latency)
avg decode context    = min(max_ctx, input_tokens + output_tokens / 2)
effective prompt len  = max(1, round(input_tokens x (1 - prefix_hit_rate)))
batch                 = min(max_batch, max(1, ceil(concurrent requests)))
```

The average context is used for the **time** of the KV read during decode. The input plus half the output is the mean length over a generation.

**The RPS route is circular**: latency depends on the batch, and the batch depends on latency. It is solved by damped fixed-point iteration:

```
load_0 = 1
repeat:
    batch  = min(max_batch, max(1, ceil(load)))
    W      = end-to-end latency at that batch
    target = rps x W
    stop if |target - load| < 0.5             -> converged
    stop if batch >= max_batch and target > max_batch   -> saturated
    load   = 0.5 x load + 0.5 x target        (damping avoids oscillation)
max 50 iterations
```

The users route needs no iteration. It is flagged `saturated` when `ceil(load) > max_batch`.

## 2. Memory: does it fit? (`estimator.py` ledger, helpers in `memory.py` / `performance.py`)

All values per GPU.

```
weights per GPU      = P x b_w / tp                                  (GB)
KV bytes per token   = 2 x L x Hkv x d x b_kv x r_mla                (the 2 = keys AND values)
KV shard factor      = 1                               if the model uses MLA (r_mla < 1)
                       max(1, min(tp, Hkv))            otherwise
tokens per sequence  = min(max_ctx, input_tokens + output_tokens)    (peak, not average)
KV per sequence      = tokens per sequence x KV bytes per token / KV shard factor / GB
usable VRAM          = vram_gb x gpu_memory_utilization              (vLLM default 0.9)
KV budget            = usable - weights per GPU - overhead per GPU   (overhead default 3 GB)
max sequences        = floor(KV budget / KV per sequence)
fits                 = concurrent requests <= max sequences
```

Notes:

- With `tp > Hkv`, the KV heads cannot be split further, so the cache is **duplicated** across ranks. That is why the shard factor is capped at `Hkv`.
- With MLA the latent cache is **replicated** on every rank, so it is not divided by `tp`.
- Weights are split evenly over `tp`. Replicated pieces (embeddings) are ignored.
- Quantizing weights (`b_w`) shrinks `weights per GPU` and leaves `KV per sequence` unchanged. `b_kv` is a separate setting.

**MLA cache size.** For MLA models the cache per token per layer is the latent plus the rope part (about 512 + 64 = 576 values for DeepSeek V2/V3). The catalog stores it as a ratio relative to full multi-head attention:

```
r_mla = 576 / (2 x Hkv x d)
      = 0.0176     for Hkv = 128, d = 128
      = 0.140625   for Hkv = 16,  d = 128   (V2-Lite)
```

## 3. Decode: time per output token (`performance.py`)

Each decode step generates one token for every sequence in the batch. It reads the weights once, plus the KV cache of every sequence.

```
weight bytes read   = params read per step (billions) x b_w x GB
KV bytes read       = B x ctx x KV bytes per token

memory time         = ( weight bytes read / tp  +  KV bytes read / KV shard factor ) / ( BW x GB )
compute time        = 2 x A x 1e9 x B / ( tp x F x MFU )
comm time           = see section 5
TPOT                = max( memory time, compute time ) + comm time
bottleneck          = "memory" if memory time >= compute time, else "compute"
throughput          = B / TPOT                                        (tokens/s, one replica)
```

**Dense models**: params read per step = `P`.

**MoE models**: one token touches `k` of `E` experts, and a larger batch touches more of them. With uniform routing, the expected share of experts touched is

```
share_one = k / E
touched   = 1 - (1 - share_one)^B
params read per step = A + (P - A) x (touched - share_one) / (1 - share_one)
```

At `B = 1` this equals `A`. As `B` grows it approaches `P`. It is algebraically `non-expert params + touched experts x params per expert`.

**Critical batch** (`critical_batch_size`): the smallest `B` where `compute time >= memory time`. It is found by binary search up to 65536. If even that batch is memory-bound (long contexts make the KV read dominate), the result is `None`.

## 4. Prefill: time to first token (`performance.py`)

Prefill processes the whole prompt at once and is compute-bound.

```
new tokens      = effective prompt len            (after prefix-cache hits)
cached tokens   = input_tokens - new tokens

matmul FLOPs    = 2 x A x 1e9 x new tokens
attention FLOPs = 2 x L x h x ( input_tokens^2 - cached tokens^2 )
prefill time    = ( matmul FLOPs + attention FLOPs ) / ( tp x F x MFU )  +  comm time(tokens = new)
TTFT            = prefill time                    (x queueing factor if utilisation is given)
```

Cached prefix tokens cost no matrix-multiply FLOPs, but the new tokens still attend to them. Attention pairs from position `cached` to `P-1` number `(P^2 - cached^2) / 2`, at `4 x h` FLOPs per pair per layer, which gives the `2 x L x h x (...)` term above.

**Peak FLOPs by dtype** (`peak_flops`): `fp8` weights use the FP8 rate only on GPUs with FP8 tensor cores (Ada, Hopper, Blackwell) and only if that rate is above the BF16 rate. All other dtypes, including int8 and int4, are treated as weight-only quantization and use the BF16 peak.

**End-to-end latency**

```
e2e latency = TTFT + output_tokens x TPOT
```

## 5. Parallelism (`performance.py`, helpers)

**Tensor-parallel communication.** Each layer does two all-reduces. A ring all-reduce moves `2(tp-1)/tp` times the message size.

```
message bytes  = tokens x h x ACT_BYTES
transfer time  = 2 x (tp - 1) / tp x message bytes / ( link bandwidth x GB )
comm time      = 2 x L x ( link latency + transfer time )              (0 when tp = 1)

link bandwidth = nvlink_gbs / 2 x NVLINK_LINK_EFFICIENCY               (GPU has NVLink)
               = PCIE_BW_GBS                                           (otherwise)
```

`tokens` is `B` for decode and the number of new tokens for prefill.

**Valid TP sizes** (`valid_tp_sizes`): `tp` must divide the number of attention heads, and the KV heads must either split evenly or be replicated evenly:

```
attention_heads % tp == 0
and ( model uses MLA  or  Hkv % tp == 0  or  tp % Hkv == 0 )
```

Attention heads come from `query_heads`, else `attention_heads`, else `hidden_size / head_dim` (that last fallback is wrong for MLA models, so they must carry `query_heads`). This rule should be checked against the vLLM docs.

**Data parallelism (replicas).**

```
replicas             = n_gpus / tp                    (n_gpus must be a multiple of tp)
traffic per replica  = users / replicas (rounded up)  or  rps / replicas
total throughput     = replica throughput x replicas
replicas needed      = ceil( target throughput / throughput per replica )
```

## 6. Queueing and targets (`performance.py`)

```
queueing factor = 1 / ( 1 - rho )        rho = utilisation, clipped to [0, 0.95]   (maximum factor 20)
```

This is an M/M/1-style heuristic, **not** a model of vLLM's scheduler. The estimator does not apply it by default.

Targets: the estimate meets the SLO when `TTFT <= ttft_target_s` and `TPOT <= tpot_target_s`. A missing target is skipped.

## 7. How the estimator combines everything (`estimator.py`)

```
0. validate           tp divides heads, n_gpus % tp == 0, dtype exists
1. memory per GPU     weights + overhead, then max sequences       -> stop if weights do not fit
2. concurrency        resolve_concurrency, capped at min(max_num_seqs, max sequences)
3. fits?              concurrent requests <= max sequences          -> stop if not
4. speed              TTFT, TPOT, throughput from the section 3 and 4 formulas
5. targets            compare with the user's TTFT / TPOT
6. verdict            one Estimate object
```

## 8. Worked examples

All numbers use `GB = 1e9`. Hardware numbers are examples.

**Example 1: Llama 3.1 8B (L = 32, Hkv = 8, d = 128), fp16, 80 GB GPU**

```
KV per token      = 2 x 32 x 8 x 128 x 2     = 131,072 bytes (128 KiB)
weights           = 8 x 2                     = 16 GB
tokens/sequence   = 1000 + 500                = 1500
KV per sequence   = 1500 x 131,072 / 1e9      = 0.197 GB
usable VRAM       = 80 x 0.9                  = 72 GB
KV budget         = 72 - 16 - 3               = 53 GB
max sequences     = floor(53 / 0.197)         = 269
```

**Example 2: decode, same model, batch 1 vs 64 (average context 1250)**

```
weights read            = 16 GB
KV read, batch 1        = 1 x 1250 x 131,072     = 0.16 GB
KV read, batch 64       = 64 x 1250 x 131,072    = 10.5 GB

TPOT rises by about (16 + 10.5) / (16 + 0.16) = 1.64x from batch 1 to batch 64.
```

With an assumed GPU of 2039 GB/s, `MBU = 0.7` and 312 TFLOPS, `MFU = 0.4`: memory time at batch 64 is about 18.6 ms, compute time is `1.02e12 / (312e12 x 0.4)` = about 8.2 ms, so decode stays **memory-bound**.

**Example 3: Llama 3.3 70B fp16 on 80 GB GPUs (usable 72 GB, overhead 3 GB)**

```
weights = 70.6 x 2 = 141.2 GB
tp = 1  ->  141.2 GB per GPU                 does not fit
tp = 2  ->   70.6 + 3 = 73.6 GB > 72 GB      does not fit (by a small margin)
tp = 4  ->   35.3 GB per GPU                 fits, with room for KV cache
```

**Example 4: MoE read (P = 100B, A = 20B, E = 64, k = 6, batch 16)**

```
share_one = 6 / 64                         = 0.09375
touched   = 1 - (1 - 0.09375)^16           = 0.793
read      = 20 + 80 x (0.793 - 0.09375) / (1 - 0.09375) = 81.7 B parameters
```

At batch 1 the read is 20 B. At batch 16 it is already 82% of the full model.

## 9. Known limits

- **Sliding-window and linear-attention layers are not handled.** KV is overestimated for models such as Llama 4 and DeepSeek V4.x at long contexts.
- **MoE routing is assumed uniform.** Real routing is skewed.
- **No expert parallelism.** MoE weights are sharded by `tp` like dense weights.
- **Weights are split evenly over `tp`.** Replicated embeddings are ignored.
- **KV cache is sized for the peak** (`input + output` tokens per sequence), while decode time uses the average context.
- **Memory overhead is fixed** per GPU (default 3 GB). Real activation memory grows with batch and sequence length.
- **TTFT has no queueing** in the estimator. Bursts are not modelled.
- **`MFU` and `MBU` are calibration constants**, not physics. Accuracy depends on them, so validate against vLLM's real startup log (KV cache size in tokens) and report the error percentage.
- **int4/int8 are weight-only** in this model: compute uses the BF16 peak.
- **The prefix cache hit rate is user input**, not predicted.

## 10. References

Check each reference before citing it in public material.

- Williams, Waterman, Patterson. *Roofline: an insightful visual performance model for multicore architectures.* Communications of the ACM, 2009. Roofline model.
- Little. *A proof for the queuing formula L = lambda W.* Operations Research, 1961. Little's law.
- Shoeybi et al. *Megatron-LM: training multi-billion parameter language models using model parallelism.* 2019. Two all-reduces per layer in tensor parallelism.
- Kwon et al. *Efficient memory management for LLM serving with PagedAttention.* SOSP 2023. vLLM and the KV cache.
- DeepSeek-AI. *DeepSeek-V2.* 2024. Multi-head latent attention (MLA) and its cache size.
- vLLM documentation: `--gpu-memory-utilization`, `--max-num-seqs`, `--tensor-parallel-size`, `--kv-cache-dtype`.
