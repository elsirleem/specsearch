"""Paired bootstrap that resamples devices, not questions.

Questions about one device share a document, so they succeed and fail together. Resampling
questions as if independent makes intervals too narrow; both are available so the difference
can be reported.
"""

from __future__ import annotations

import numpy as np


def paired_bootstrap(
    a: list[float],
    b: list[float],
    clusters: list[str] | None = None,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """Difference mean(a) - mean(b), 95% percentile interval, and two-sided p-value.

    The p-value uses the (count + 1) / (n + 1) form, so it is never reported as exactly zero.
    """
    if len(a) != len(b) or (clusters is not None and len(clusters) != len(a)):
        raise ValueError("inputs must be paired: same length, same order")
    if not a:
        raise ValueError("need at least one paired example")
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    sums: np.ndarray = d
    counts: np.ndarray = np.ones(len(d))
    if clusters is not None:
        _, inv = np.unique(np.asarray(clusters), return_inverse=True)
        sums = np.bincount(inv, weights=d)
        counts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    m = len(sums)
    diffs = np.empty(n_resamples)
    for start in range(0, n_resamples, 500):
        idx = rng.integers(0, m, size=(min(500, n_resamples - start), m))
        diffs[start : start + len(idx)] = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    tail = min(int((diffs <= 0).sum()), int((diffs >= 0).sum()))
    return {
        "diff": float(d.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": min(1.0, 2 * (tail + 1) / (n_resamples + 1)),
        "n": float(len(d)),
        "n_clusters": float(m),
    }


def bootstrap_mean(
    x: list[float], clusters: list[str], n_resamples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    r = paired_bootstrap(x, [0.0] * len(x), clusters, n_resamples, seed)
    return r["diff"], r["ci_low"], r["ci_high"]
