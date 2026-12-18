"""Tests for workload.py ONLY.

No performance, memory or GPU code is imported. Wherever resolve_concurrency
needs a performance model, we plug in a tiny fake one with a known formula, so
every expected value below can be checked by hand.

Fake model:  TTFT = 0.05 s,  TPOT = 0.01 + 0.0005 x batch  (seconds)
             latency W(batch) = TTFT + output_tokens x TPOT
"""
import math

import pytest

from src.core.calc.workload import (
    avg_decode_seq_len,
    concurrent_from_rps,
    concurrent_from_users,
    effective_prompt_len,
    resolve_concurrency,
    rps_from_users,
)
from src.core.types import PerfResult, Workload


# --------------------------------------------------------------------------- #
# Helpers: fake performance models
# --------------------------------------------------------------------------- #
def _perf(batch: int, ttft: float, tpot: float, out_tokens: int) -> PerfResult:
    return PerfResult(
        batch=batch, ttft_s=ttft, tpot_s=tpot,
        throughput_tok_s=batch / tpot,
        e2e_latency_s=ttft + out_tokens * tpot,
        bottleneck="memory", decode_mem_time_s=tpot,
        decode_compute_time_s=0.0, tp_comm_time_s=0.0, prefill_time_s=ttft,
    )


def growing_latency_model(out_tokens: int):
    """Latency grows with the batch (like a real GPU): TPOT = 0.01 + 0.0005*b."""
    return lambda b: _perf(b, 0.05, 0.01 + 0.0005 * b, out_tokens)


def constant_latency_model(latency_s: float, out_tokens: int):
    """Latency independent of the batch: TTFT = 0, TPOT = latency/out_tokens."""
    return lambda b: _perf(b, 0.0, latency_s / out_tokens, out_tokens)


# --------------------------------------------------------------------------- #
# concurrent_from_users
# --------------------------------------------------------------------------- #
def test_users_times_active_ratio():
    assert concurrent_from_users(200, 0.25) == 50
    assert concurrent_from_users(100, 1.0) == 100


def test_users_invalid_inputs():
    with pytest.raises(ValueError):
        concurrent_from_users(0, 0.2)
    with pytest.raises(ValueError):
        concurrent_from_users(-5, 0.2)
    with pytest.raises(ValueError):
        concurrent_from_users(10, 0)
    with pytest.raises(ValueError):
        concurrent_from_users(10, 1.5)


# --------------------------------------------------------------------------- #
# concurrent_from_rps  (Little's law)
# --------------------------------------------------------------------------- #
def test_littles_law_basic():
    assert concurrent_from_rps(2, 10) == 20          # 2 req/s x 10 s
    assert concurrent_from_rps(0.5, 4) == pytest.approx(2)


def test_littles_law_is_linear():
    base = concurrent_from_rps(3, 5)
    assert concurrent_from_rps(6, 5) == pytest.approx(2 * base)
    assert concurrent_from_rps(3, 10) == pytest.approx(2 * base)


def test_rps_invalid_inputs():
    with pytest.raises(ValueError):
        concurrent_from_rps(0, 10)
    with pytest.raises(ValueError):
        concurrent_from_rps(5, 0)
    with pytest.raises(ValueError):
        concurrent_from_rps(-1, 10)


# --------------------------------------------------------------------------- #
# rps_from_users  (interactive response-time law)
# --------------------------------------------------------------------------- #
def test_rps_from_users_value():
    # 200 users, 50 s think + 10 s latency -> 200/60 req/s
    assert rps_from_users(200, 50, 10) == pytest.approx(200 / 60)


def test_users_and_rps_views_agree():
    """users x active_ratio == rps x latency when active_ratio = W/(think+W)."""
    users, think, latency = 200, 50, 10
    active_ratio = latency / (think + latency)
    via_users = concurrent_from_users(users, active_ratio)
    via_rps = concurrent_from_rps(rps_from_users(users, think, latency), latency)
    assert via_users == pytest.approx(via_rps)


def test_rps_from_users_zero_think_time():
    # No think time: every user is always waiting -> concurrency == users
    rps = rps_from_users(40, 0, 8)
    assert concurrent_from_rps(rps, 8) == pytest.approx(40)


def test_rps_from_users_invalid():
    with pytest.raises(ValueError):
        rps_from_users(0, 10, 5)
    with pytest.raises(ValueError):
        rps_from_users(10, -1, 5)
    with pytest.raises(ValueError):
        rps_from_users(10, 10, 0)


# --------------------------------------------------------------------------- #
# avg_decode_seq_len
# --------------------------------------------------------------------------- #
def test_avg_seq_len_is_input_plus_half_output():
    assert avg_decode_seq_len(500, 200, 4096) == 600
    assert avg_decode_seq_len(1000, 0, 4096) == 1000


def test_avg_seq_len_capped_by_context_window():
    assert avg_decode_seq_len(4000, 1000, 4096) == 4096


def test_avg_seq_len_returns_float():
    assert isinstance(avg_decode_seq_len(10, 5, 100), float)


# --------------------------------------------------------------------------- #
# effective_prompt_len
# --------------------------------------------------------------------------- #
def test_effective_prompt_len_values():
    assert effective_prompt_len(1000, 0.0) == 1000
    assert effective_prompt_len(1000, 0.5) == 500
    assert effective_prompt_len(1000, 0.9) == 100


def test_effective_prompt_len_never_below_one_token():
    assert effective_prompt_len(1, 0.9) == 1
    assert effective_prompt_len(5, 0.99) == 1


def test_effective_prompt_len_invalid():
    with pytest.raises(ValueError):
        effective_prompt_len(1000, 1.0)
    with pytest.raises(ValueError):
        effective_prompt_len(1000, -0.1)


# --------------------------------------------------------------------------- #
# Workload validation (the input object of this module)
# --------------------------------------------------------------------------- #
def test_workload_needs_exactly_one_of_users_or_rps():
    with pytest.raises(ValueError):
        Workload(input_tokens=100, output_tokens=100)
    with pytest.raises(ValueError):
        Workload(input_tokens=100, output_tokens=100, users=5, rps=1)


def test_workload_rejects_bad_values():
    for kwargs in (
        dict(input_tokens=0, output_tokens=10, users=1),
        dict(input_tokens=10, output_tokens=-1, users=1),
        dict(input_tokens=10, output_tokens=10, users=0),
        dict(input_tokens=10, output_tokens=10, rps=0),
        dict(input_tokens=10, output_tokens=10, users=1, active_ratio=0),
        dict(input_tokens=10, output_tokens=10, users=1, prefix_hit_rate=1.0),
    ):
        with pytest.raises(ValueError):
            Workload(**kwargs)


# --------------------------------------------------------------------------- #
# resolve_concurrency: users route
# --------------------------------------------------------------------------- #
def test_users_route_basic():
    w = Workload(500, 200, users=100, active_ratio=0.3)
    r = resolve_concurrency(w, growing_latency_model(200))
    assert r.concurrent_requests == pytest.approx(30)
    assert r.batch == 30
    assert r.converged and not r.saturated
    assert r.iterations == 1


def test_users_route_calls_perf_fn_with_rounded_up_batch():
    seen = []
    model = growing_latency_model(200)

    def spy(b):
        seen.append(b)
        return model(b)

    w = Workload(500, 200, users=10, active_ratio=0.25)     # 2.5 -> 3
    r = resolve_concurrency(w, spy)
    assert seen == [3] and r.batch == 3
    assert r.concurrent_requests == pytest.approx(2.5)


def test_users_route_batch_is_at_least_one():
    w = Workload(500, 200, users=1, active_ratio=0.01)      # 0.01 -> batch 1
    r = resolve_concurrency(w, growing_latency_model(200))
    assert r.batch == 1


def test_users_route_exceeding_max_batch_is_saturated():
    w = Workload(500, 200, users=5000, active_ratio=1.0)
    r = resolve_concurrency(w, growing_latency_model(200), max_batch=256)
    assert r.saturated and r.batch == 256


def test_users_route_exactly_max_batch_is_not_saturated():
    w = Workload(500, 200, users=256, active_ratio=1.0)
    r = resolve_concurrency(w, growing_latency_model(200), max_batch=256)
    assert not r.saturated and r.batch == 256


def test_users_route_reports_latency_from_perf_fn():
    w = Workload(500, 200, users=40, active_ratio=0.5)      # batch 20
    r = resolve_concurrency(w, growing_latency_model(200))
    expected = 0.05 + 200 * (0.01 + 0.0005 * 20)
    assert r.latency_s == pytest.approx(expected)


# --------------------------------------------------------------------------- #
# resolve_concurrency: RPS route (fixed point)
# --------------------------------------------------------------------------- #
def test_rps_route_constant_latency_matches_littles_law():
    # W is independent of the batch, so the answer is exactly rps x W
    w = Workload(500, 200, rps=2)
    r = resolve_concurrency(w, constant_latency_model(10, 200))
    assert r.converged and not r.saturated
    assert r.concurrent_requests == pytest.approx(20, abs=0.5)


def test_rps_route_matches_closed_form_solution():
    # W(L) = 0.05 + 200*(0.01 + 0.0005 L) = 2.05 + 0.1 L
    # Fixed point of L = rps*W(L):  L = 5*(2.05 + 0.1 L)  ->  L = 20.5
    w = Workload(500, 200, rps=5)
    r = resolve_concurrency(w, growing_latency_model(200))
    assert r.converged and not r.saturated
    assert r.concurrent_requests == pytest.approx(20.5, abs=1.0)


def test_rps_route_result_satisfies_littles_law():
    w = Workload(500, 200, rps=5)
    r = resolve_concurrency(w, growing_latency_model(200))
    assert r.concurrent_requests == pytest.approx(5 * r.latency_s, abs=1.0)


def test_rps_route_batch_is_ceil_of_concurrency():
    w = Workload(500, 200, rps=5)
    r = resolve_concurrency(w, growing_latency_model(200))
    assert abs(r.batch - math.ceil(r.concurrent_requests)) <= 1


def test_higher_rps_needs_more_concurrency():
    model = growing_latency_model(200)
    low = resolve_concurrency(Workload(500, 200, rps=2), model)
    high = resolve_concurrency(Workload(500, 200, rps=6), model)
    assert high.concurrent_requests > low.concurrent_requests


def test_rps_route_saturation_detected():
    # 1000 req/s x >2 s latency -> thousands of concurrent requests > 256
    w = Workload(500, 200, rps=1000)
    r = resolve_concurrency(w, growing_latency_model(200), max_batch=256)
    assert r.saturated and not r.converged
    assert r.batch == 256


def test_rps_route_saturation_respects_max_batch_argument():
    w = Workload(500, 200, rps=5)                    # needs ~21 concurrent
    ok = resolve_concurrency(w, growing_latency_model(200), max_batch=256)
    small = resolve_concurrency(w, growing_latency_model(200), max_batch=8)
    assert not ok.saturated
    assert small.saturated


def test_rps_route_not_converged_when_iterations_run_out():
    w = Workload(500, 200, rps=2)
    r = resolve_concurrency(w, constant_latency_model(10, 200), max_iter=1)
    assert not r.converged and not r.saturated
    assert r.iterations == 1


def test_rps_route_converges_in_few_iterations():
    w = Workload(500, 200, rps=5)
    r = resolve_concurrency(w, growing_latency_model(200))
    assert r.iterations <= 20


def test_rps_route_perf_fn_always_gets_valid_batch():
    seen = []
    model = growing_latency_model(200)

    def spy(b):
        seen.append(b)
        return model(b)

    resolve_concurrency(Workload(500, 200, rps=5), spy, max_batch=64)
    assert seen and all(1 <= b <= 64 for b in seen)


def test_invalid_max_batch():
    w = Workload(500, 200, users=10)
    with pytest.raises(ValueError):
        resolve_concurrency(w, growing_latency_model(200), max_batch=0)