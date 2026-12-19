# GPU estimator for LLM workloads

A sizing calculator for **vLLM** inference. Pick a model, a quantization and GPUs
(either one configuration or your whole inventory), describe the traffic, and the
tool tells you whether it fits in memory, whether it is fast enough, and why.

Two parts:

- `backend/` — Python 3.12+ FastAPI service with the estimation core and the
  model/GPU catalogs.
- `frontend/` — Next.js UI that calls the API.

## Architecture

```mermaid
flowchart TB
    subgraph FE ["Frontend (Next.js, port 3000)"]
        UI["Config form: model, dtype, GPUs, workload, vLLM settings"]
        RES["Results: verdict, memory ledger, TTFT/TPOT, deployment ranking"]
    end

    subgraph BE ["Backend (FastAPI + uvicorn, port 8000)"]
        API["API layer: /models /gpus /dtypes /estimate /estimate-inventory"]
        EST["estimator.py: one configuration in, one verdict out"]
        CALC["Calculation modules: workload, memory, hardware, performance"]
        DATA["Catalogs: models/*.json, gpus/nvidia-gpus.json"]
    end

    UI -->|"POST /estimate"| API
    UI -->|"POST /estimate-inventory"| API
    API --> EST
    EST --> CALC
    CALC --> DATA
    EST --> DATA
    API -->|"JSON verdict"| RES
```

The estimator runs the same six steps for every request: validate the setup,
check that weights fit per GPU, check the KV cache capacity, resolve
concurrency, compute TTFT/TPOT/throughput from a roofline model, and compare
against the user's latency targets. An impossible setup returns a verdict with
reasons, not an error. Interactive API docs: http://localhost:8000/docs.

## Run it

You need Python 3.12+ with [uv](https://docs.astral.sh/uv/) and Node.js 20+.

### Linux / macOS

```bash
# 1. Backend (terminal 1)
cd backend
uv sync
uv run uvicorn src.api.main:app --reload      # http://localhost:8000

# 2. Frontend (terminal 2)
cd frontend
npm install
npm run dev                                    # http://localhost:3000
```

### Windows (PowerShell)

```powershell
# 1. Backend
cd backend
uv sync
uv run uvicorn src.api.main:app --reload

# 2. Frontend
cd frontend
npm install
npm run dev
```

Open http://localhost:3000 and keep the backend running on port 8000.
If your backend lives elsewhere, set `NEXT_PUBLIC_API_URL` in
`frontend/.env.local` before `npm run dev`.

## Tests

```bash
cd backend
uv run python -m pytest src/core/tests tests/api -q
```

## Further reading

- `backend/docs/FORMULAS.md` — every formula, with units and sources.
- `backend/docs/ARCHITECTURE.md` — module layout and estimation flow.
- `frontend/README.md` and `backend/README.md` — per-component details.
