# GPU estimator for LLM workloads — backend

Python backend for a vLLM inference sizing calculator: model/GPU catalogs,
a roofline performance model and a FastAPI HTTP layer.

## Install

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
cd backend
uv sync                  # creates .venv and installs all dependencies
```

## Run

API (FastAPI + uvicorn), interactive docs at http://localhost:8000/docs:

```bash
uv run uvicorn src.api.main:app --reload
```

Optional minimal local UIs can be added later; the supported interface today is
the HTTP API above.

## Test

```bash
uv run python -m pytest src/core/tests tests/api -q
```

`src/core/tests` covers the calculation core (workload, memory, performance,
estimator) and the catalog data; `tests/api` covers the HTTP contract with
FastAPI's TestClient.
