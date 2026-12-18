"""Workload module: how many requests are running at the same moment?

It turns a traffic description (users OR requests/second) into a number of
concurrent requests, which is later used as the decode batch size and as the
number of KV caches that must live in memory.

No GPU maths here: this file only needs `types` and `constants`.
"""
from __future__ import annotations

import math
from typing import Callable

from src.core.constants import DEFAULT_MAX_NUM_SEQS
from src.core.types import ConcurrencyResult, PerfResult, Workload


# --------------------------------------------------------------------------- #
# Basic conversions
# --------------------------------------------------------------------------- #
# Concurrent requests = users * active_ratio (active share of their session time).
def concurrent_from_users(users: int, active_ratio: float) -> float:
    if users <= 0:
        raise ValueError("users must be > 0")
    if not 0 < active_ratio <= 1:
        raise ValueError("active_ratio must be in (0, 1]")
    return users * active_ratio


# Little's law: L = lambda * W (concurrent = rps * latency).
def concurrent_from_rps(rps: float, latency_s: float) -> float:
    if rps <= 0 or latency_s <= 0:
        raise ValueError("rps and latency_s must be > 0")
    return rps * latency_s


# Request rate = users / (think_time + latency).
def rps_from_users(users: int, think_time_s: float, latency_s: float) -> float:
    if users <= 0 or think_time_s < 0 or latency_s <= 0:
        raise ValueError("invalid arguments")
    return users / (think_time_s + latency_s)


# --------------------------------------------------------------------------- #
# Token lengths
# --------------------------------------------------------------------------- #
# Average decode context length: input + output/2, capped at model context.
def avg_decode_seq_len(input_tokens: int, output_tokens: int, max_ctx: int) -> float:
    return float(min(max_ctx, input_tokens + output_tokens / 2))


# Prompt tokens needing prefill compute after prefix-cache hits.
def effective_prompt_len(input_tokens: int, prefix_hit_rate: float) -> int:
    if not 0 <= prefix_hit_rate < 1:
        raise ValueError("prefix_hit_rate must be in [0, 1)")
    return max(1, round(input_tokens * (1 - prefix_hit_rate)))


# --------------------------------------------------------------------------- #
# Resolving concurrency (handles the circular dependency)
# --------------------------------------------------------------------------- #
def resolve_concurrency(
    workload: Workload,
    perf_fn: Callable[[int], PerfResult],
    max_batch: int = DEFAULT_MAX_NUM_SEQS,
    tol: float = 0.5,
    max_iter: int = 50,
    damping: float = 0.5,
) -> ConcurrencyResult:
    # Resolve concurrency: users route is direct, rps route iterates the
    # fixed point L = rps * W(L) with damping (latency grows with batch).
    if max_batch < 1:
        raise ValueError("max_batch must be >= 1")

    # ---- Users route --------------------------------------------------------
    if workload.users is not None:
        load = concurrent_from_users(workload.users, workload.active_ratio)
        batch = min(max_batch, max(1, math.ceil(load)))
        perf = perf_fn(batch)
        return ConcurrencyResult(
            concurrent_requests=load,
            batch=batch,
            latency_s=perf.e2e_latency_s,
            converged=True,
            saturated=math.ceil(load) > max_batch,
            iterations=1,
            perf=perf,
        )

    # ---- RPS route: fixed-point iteration ----------------------------------
    assert workload.rps is not None
    load = 1.0
    perf: PerfResult | None = None
    for it in range(1, max_iter + 1):
        batch = min(max_batch, max(1, math.ceil(load)))
        perf = perf_fn(batch)
        target = concurrent_from_rps(workload.rps, perf.e2e_latency_s)

        if batch >= max_batch and target > max_batch:
            # Even at the largest allowed batch, demand does not fit.
            return ConcurrencyResult(target, batch, perf.e2e_latency_s,
                                     converged=False, saturated=True,
                                     iterations=it, perf=perf)
        if abs(target - load) < tol:
            return ConcurrencyResult(target, batch, perf.e2e_latency_s,
                                     converged=True, saturated=False,
                                     iterations=it, perf=perf)
        load = (1 - damping) * load + damping * target  # damping avoids oscillation

    assert perf is not None
    return ConcurrencyResult(load, min(max_batch, max(1, math.ceil(load))),
                             perf.e2e_latency_s, converged=False,
                             saturated=False, iterations=max_iter, perf=perf)