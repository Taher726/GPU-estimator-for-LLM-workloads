"""API tests (FastAPI TestClient).

Run from the backend folder:
    uv run python -m pytest src/core/tests tests/api -q
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)

GPU = "a100_sxm_80g"
MODEL = "llama3_1_8b"


def payload(**overrides) -> dict:
    body: dict = {
        "model_id": MODEL,
        "dtype": "fp16",
        "gpu_id": GPU,
        "n_gpus": 1,
        "tp": 1,
        "workload": {
            "input_tokens": 1000,
            "output_tokens": 500,
            "users": 50,
            "active_ratio": 0.2,
        },
    }
    body.update(overrides)
    return body


# --------------------------------------------------------------------------- #
# Catalog endpoints
# --------------------------------------------------------------------------- #
def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_models_non_empty():
    r = client.get("/models")
    assert r.status_code == 200
    body = r.json()
    assert body and all({"id", "type", "params", "max_ctx"} <= set(m) for m in body)


def test_gpus_non_empty_with_vram_and_nvlink():
    r = client.get("/gpus")
    assert r.status_code == 200
    body = r.json()
    assert body
    gpu = next(g for g in body if g["id"] == GPU)
    assert gpu["vram_gb"] == pytest.approx(80)
    assert gpu["bandwidth_gbs"] == pytest.approx(2039)
    assert gpu["has_nvlink"] is True


def test_dtypes_list_fp16_label():
    r = client.get("/dtypes")
    assert r.status_code == 200
    body = r.json()
    ids = [d["id"] for d in body]
    assert {"fp16", "bf16", "fp8", "int4", "fp32"} <= set(ids)
    assert next(d for d in body if d["id"] == "fp16")["label"] == "No quantization (fp16)"


def test_valid_tp_for_llama8b():
    r = client.get(f"/models/{MODEL}/valid-tp", params={"max_gpus": 8})
    assert r.status_code == 200
    assert r.json() == [1, 2, 4, 8]


def test_valid_tp_unknown_model_404():
    r = client.get("/models/does_not_exist/valid-tp")
    assert r.status_code == 404 and "does_not_exist" in r.json()["detail"]


def test_docs_served_and_all_routes_present():
    assert client.get("/docs").status_code == 200
    # FastAPI wraps included routers without exposing their paths on
    # app.routes, so the authoritative route list is the OpenAPI schema.
    paths = set(client.get("/openapi.json").json()["paths"])
    expected = {"/health", "/models", "/gpus", "/dtypes",
                "/models/{model_id}/valid-tp", "/estimate"}
    assert expected <= paths


# --------------------------------------------------------------------------- #
# POST /estimate
# --------------------------------------------------------------------------- #
def test_estimate_happy_path():
    r = client.post("/estimate", json=payload())
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["valid"] is True and body["fits"] is True
    assert body["memory"]["weights_gb"] == pytest.approx(16.0, rel=0.05)
    assert body["batch"] == 10                       # 50 users x 0.2 active
    assert body["throughput_tok_s"] > 0


def test_estimate_dtype_missing_is_422():
    body = payload()
    del body["dtype"]
    r = client.post("/estimate", json=body)
    assert r.status_code == 422


def test_estimate_users_and_rps_both_is_422():
    workload = payload()["workload"] | {"rps": 5.0}
    r = client.post("/estimate", json=payload(workload=workload))
    assert r.status_code == 422


def test_estimate_neither_users_nor_rps_is_422():
    workload = {"input_tokens": 1000, "output_tokens": 500}
    r = client.post("/estimate", json=payload(workload=workload))
    assert r.status_code == 422


def test_estimate_unknown_model_is_404():
    r = client.post("/estimate", json=payload(model_id="nope_model"))
    assert r.status_code == 404 and "nope_model" in r.json()["detail"]


def test_estimate_unknown_gpu_is_404():
    r = client.post("/estimate", json=payload(gpu_id="nope_gpu"))
    assert r.status_code == 404 and "nope_gpu" in r.json()["detail"]


def test_estimate_unknown_dtype_is_a_verdict_not_an_http_error():
    r = client.post("/estimate", json=payload(dtype="fp3"))
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False and body["valid"] is False
    assert any("fp3" in e for e in body["errors"])
    assert body["ttft_s"] is None


def test_estimate_70b_does_not_fit_single_gpu():
    r = client.post("/estimate", json=payload(model_id="llama3_1_70b"))
    assert r.status_code == 200
    body = r.json()
    assert body["fits"] is False and body["ok"] is False
    assert body["errors"]
    assert body["ttft_s"] is None


def test_estimate_invalid_tp_is_a_verdict():
    r = client.post("/estimate", json=payload(tp=3, n_gpus=3))
    assert r.status_code == 200
    body = r.json()
    assert body["valid"] is False and body["ok"] is False


def test_estimate_two_replicas_split_the_traffic():
    r = client.post("/estimate",
                    json=payload(n_gpus=2, workload={"input_tokens": 1000,
                                                     "output_tokens": 500,
                                                     "users": 1000}))
    assert r.status_code == 200
    assert r.json()["replicas"] == 2


def test_estimate_engine_overrides_are_applied():
    r = client.post("/estimate", json=payload(
        engine={"kv_bytes": 1.0, "gpu_memory_utilization": 0.9,
                "per_gpu_overhead_gb": 3.0, "max_num_seqs": None}))
    assert r.status_code == 200
    fp8kv = r.json()
    r2 = client.post("/estimate", json=payload())
    fp16kv = r2.json()
    assert fp8kv["memory"]["kv_per_seq_gb"] == pytest.approx(
        fp16kv["memory"]["kv_per_seq_gb"] / 2)
