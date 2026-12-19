# Architecture

A sizing calculator for **vLLM** inference. The user picks a model, a quantization and a GPU, describes the traffic, and the tool says whether it fits in memory, whether it is fast enough, and why.

The formulas are in [`FORMULAS.md`](FORMULAS.md). The frontend contract is in [`FRONTEND_GUIDE.md`](FRONTEND_GUIDE.md).

## 1. Principles

1. **`core/` is plain Python.** It never imports FastAPI or Pydantic, so every function can be tested and demoed without a server or a UI.
2. **Estimates are explicit.** Every formula has units and a source in `FORMULAS.md`. Known limits are written down, not hidden.
3. **An impossible setup is a verdict, not an error.** "Does not fit" returns normally with reasons. Only malformed input is an error.
4. **One configuration per `estimate()` call.** Searching over many configurations (the recommender) calls `estimate()` repeatedly. It does not reimplement it.
5. **Data is separate from logic.** Model and GPU specs live in JSON catalogs. Fixing a catalog entry never needs a code change.
6. **vLLM only.** Settings map to vLLM flags. Results do not apply to other engines.

## 2. Layers

```mermaid
flowchart TB
    UI["Frontend (Streamlit)"]
    API["API layer: FastAPI + Pydantic (src/api, planned)"]
    EST["estimator.py: one configuration in, one verdict out"]
    CALC["Calculation modules: workload, memory, hardware, performance"]
    DATA["Catalogs: models/*.json, gpus/nvidia-gpus.json, constants"]

    UI -->|HTTP JSON| API
    API --> EST
    EST --> CALC
    CALC --> DATA
    EST --> DATA
```

| Layer | Knows about | Does not know about |
|---|---|---|
| Frontend | The HTTP contract | The calculation |
| API | Validation, JSON, HTTP errors | Formulas |
| Estimator | The order of the steps | HTTP, JSON |
| Calculation modules | Formulas | The estimation workflow |
| Catalogs | Specs and constants | Everything else |

## 3. Module dependencies

Arrows mean "imports". There are no cycles.

```mermaid
flowchart LR
    constants[constants.py]
    types[types.py]
    gpus[gpus.py + gpu_catalog.py]
    models[model catalog loader]

    workload[workload.py]
    memory[memory.py]
    hardware[hardware.py]
    performance[performance.py]
    estimator[estimator.py]

    workload --> types
    workload --> constants
    memory --> constants
    hardware --> constants
    hardware --> gpus
    performance --> hardware
    performance --> memory
    performance --> workload
    performance --> constants
    performance --> types
    estimator --> performance
    estimator --> memory
    estimator --> workload
    estimator --> constants
    estimator --> types
    models --> types
```

`kv_shard_factor` is currently in `performance.py`. The memory ledger needs the same split, so the plan is to define it in `memory.py` and import it into `performance.py`. That keeps the arrows pointing one way.

## 4. Modules

| Module | Responsibility | Status |
|---|---|---|
| `constants.py` | MFU, MBU, dtype bytes, interconnect constants | Done |
| `types.py` | `ModelSpec`, `Workload`, `PerfResult`, `ConcurrencyResult` | Done. `EngineConfig`, `MemoryBreakdown`, `Estimate` live in `estimator.py` for now |
| `workload.py` | Users or RPS to concurrent requests, token lengths, the fixed-point solve | Done, tested |
| `memory.py` | Weight size, KV cache per token | Done, to be rewritten to the full ledger API |
| `hardware.py` | Effective bandwidth, link type and bandwidth | Done |
| `performance.py` | Roofline decode and prefill, MoE read, TP communication, queueing, SLO check, valid TP sizes | Done, tested |
| `estimator.py` | The six-step verdict | Written, under review |
| `recommender.py` | Search over GPU type, count, TP and quantization; rank; Pareto front | Planned |
| `vllm_config.py` | Build the `vllm serve` command from an estimate | Planned |
| `data/model_catalog.py` | Load the model JSON files into `ModelSpec` (null `mla_ratio` becomes 1.0) | Done in the loader |
| `data/gpu_catalog.py` | Load and audit GPU specs | Done |
| `data/pricing.json` | Cloud price per GPU-hour, with source and date | Planned |
| `src/api/` | FastAPI routes and schemas | Planned |

## 5. The main flow: `estimate()`

```mermaid
flowchart TD
    A["Input: model, dtype, gpu, n_gpus, tp, workload, vLLM settings"] --> V{"0. Valid setup?"}
    V -- no --> E1["Verdict: invalid, with reasons"]
    V -- yes --> M{"1. Weights + overhead fit per GPU?"}
    M -- no --> E2["Verdict: does not fit"]
    M -- yes --> S{"KV cache holds at least one full sequence?"}
    S -- no --> E2
    S -- yes --> C["2. Concurrency: users x active_ratio, or Little's law for RPS"]
    C --> D{"3. Demand within the KV cache?"}
    D -- no --> E2
    D -- yes --> P["4. Speed: TTFT, TPOT, throughput, bottleneck"]
    P --> T["5. Compare with TTFT / TPOT targets"]
    T --> R["6. Verdict: Estimate with memory ledger, speed, errors, warnings"]
```

The estimator stops early, so it never computes speed for a setup that cannot run. Memory capacity is computed **before** concurrency, because the concurrency solve is capped by what the KV cache can hold.

Replicas: `n_gpus // tp` identical copies share the traffic. One replica is simulated and the throughput is multiplied back.

## 6. API request flow (planned)

```mermaid
sequenceDiagram
    participant F as Frontend
    participant A as FastAPI
    participant E as estimator.estimate()
    participant D as Catalogs (loaded at startup)

    F->>A: POST /estimate (model_id, dtype, gpu_id, n_gpus, tp, workload, engine)
    A->>A: Pydantic validation (422 if malformed)
    A->>D: look up model and GPU by id (404 if unknown)
    A->>E: estimate(model, dtype, gpu, n_gpus, tp, workload, engine)
    E-->>A: Estimate (verdict, memory, speed, errors, warnings)
    A-->>F: 200 JSON (ok is added explicitly)
```

Catalogs are loaded **once at startup**, not per request.

## 7. Inputs that shape the design

| Input | Where it belongs | Why |
|---|---|---|
| Model + **dtype (quantization)** | Chosen together by the user | The quantization defines which variant is served. It is a required argument of `estimate()`, with no default |
| GPU, `n_gpus`, `tp` | User or the recommender | The hardware choice |
| Workload | User | Tokens in and out, users or RPS, targets |
| vLLM settings (`kv_bytes`, `gpu_memory_utilization`, `max_num_seqs`, `per_gpu_overhead_gb`) | `EngineConfig`, all optional | They map to vLLM flags. Defaults are vLLM-like |

## 8. Data

```
src/data/
├── gpus/nvidia-gpus.json     GPU specs (VRAM, bandwidth, TFLOPS, NVLink)
├── models/                   about 109 JSON files, one list of models per family
├── gpu_catalog.py            load_gpus, audit_gpus
├── model_catalog.py          loads the JSON files into ModelSpec
└── pricing.json              planned: price per GPU-hour, with source and date
```

Model entries carry: id, type (`dense` or `moe`), params, active params, experts, layers, KV heads, head dim, hidden size, max context, optional `mla_ratio`, optional `query_heads`, optional sliding-window fields.

**Data integrity rules** (enforced by tests that scan every model file):

- Every MoE model with MLA attention declares `mla_ratio`, and `mla_ratio x 2 x kv_heads x head_dim` matches the model's real latent size per layer.
- Every MLA model carries `query_heads` (the head count cannot be derived from `hidden_size / head_dim`).
- Attention heads are a multiple of KV heads.
- Sliding-window fields come in pairs and `local_layers <= layers`.
- A null `mla_ratio` is loaded as 1.0.

## 9. Testing strategy

| Level | What | Where |
|---|---|---|
| Unit | Each formula against hand-computed values (KV per token = 131072 bytes for Llama 3.1 8B, MoE read, queueing factor) | `test_performance.py`, `test_workload.py`, `test_memory.py` |
| Data | Every catalog entry loads and is consistent | `test_data_integrity.py` |
| Estimator | One test per verdict: fits, does not fit, invalid TP, replicas, RPS route | `test_estimator.py` |
| API | Contract, 422 and 404 cases, impossible setup returns 200 | `tests/api` |
| Validation | Compare predicted KV cache capacity with vLLM's real startup log and report the error percentage | Planned |

Tests use stub model and GPU objects where possible, so they do not depend on the catalogs.

## 10. Repository layout

```
backend/
├── pyproject.toml            pytest config (pythonpath, testpaths)
├── README.md                 how to install, run and test
├── src/
│   ├── core/
│   │   ├── constants.py
│   │   ├── types.py
│   │   ├── calc/
│   │   │   ├── workload.py
│   │   │   ├── memory.py
│   │   │   ├── hardware.py
│   │   │   ├── performance.py
│   │   │   ├── estimator.py
│   │   │   ├── recommender.py      planned
│   │   │   └── vllm_config.py      planned
│   │   └── tests/
│   ├── data/
│   └── api/                        planned
└── docs/
    ├── FORMULAS.md
    └── ARCHITECTURE.md
frontend/                           Streamlit
```

## 11. Roadmap

1. Finish and test `estimator.py`.
2. Rewrite `memory.py` to the full ledger API and move `kv_shard_factor` there.
3. Build the FastAPI layer (`/health`, `/models`, `/gpus`, `/dtypes`, `/models/{id}/valid-tp`, `/estimate`).
4. `recommender.py`: enumerate candidates, run `estimate()` on each, rank by cost, GPU count or latency, keep the Pareto front.
5. `what_if` and `scaling_curve`, then `vllm_config.py` and its endpoint.
6. Add pricing data and cost estimates.
7. Validate against real vLLM startup logs and publish the error percentage.

## 12. Known limits

The model limits (sliding-window attention, uniform MoE routing, no expert parallelism, fixed overhead, no queueing in TTFT) are listed in section 9 of [`FORMULAS.md`](FORMULAS.md). The UI should show them so users read the numbers as estimates.
