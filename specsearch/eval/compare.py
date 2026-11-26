"""Paired comparisons between saved runs. Reads results/, never re-runs retrieval."""

from __future__ import annotations

import numpy as np

from specsearch.eval.bootstrap import paired_bootstrap
from specsearch.eval.harness import PRIMARY, load_scores


def device_of(question_id: str) -> str:
    return question_id.split(":")[0]


def compare(run_a: str, run_b: str, metric: str = PRIMARY) -> dict[str, float]:
    a, b = load_scores(run_a), load_scores(run_b)
    if a.keys() != b.keys():
        raise ValueError(f"{run_a} and {run_b} scored different questions")
    ids = sorted(a)
    xa, xb = [a[i][metric] for i in ids], [b[i][metric] for i in ids]
    out = paired_bootstrap(xa, xb, [device_of(i) for i in ids])
    naive = paired_bootstrap(xa, xb)
    out["mean_a"], out["mean_b"] = float(np.mean(xa)), float(np.mean(xb))
    out["naive_ci_low"], out["naive_ci_high"] = naive["ci_low"], naive["ci_high"]
    return out


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjustment for testing several claims at once."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    out, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        out[i] = running
    return out
