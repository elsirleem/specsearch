"""Retrieval metrics. All take relevance flags in rank order for one question."""

from __future__ import annotations

import math


def hit_at_k(rel: list[bool], k: int) -> float:
    return 1.0 if any(rel[:k]) else 0.0


def recall_at_k(rel: list[bool], n_relevant: int, k: int) -> float:
    if n_relevant <= 0:
        raise ValueError("recall is undefined with no relevant chunk in the index")
    return sum(rel[:k]) / n_relevant


def mrr_at_k(rel: list[bool], k: int) -> float:
    for rank, r in enumerate(rel[:k], start=1):
        if r:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(rel: list[bool], n_relevant: int, k: int) -> float:
    if n_relevant <= 0:
        raise ValueError("nDCG is undefined with no relevant chunk in the index")
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(rel[:k], start=1) if r)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(n_relevant, k) + 1))
    return dcg / ideal


def hit_within_budget(rel: list[bool], lengths: list[int], budget: int) -> float:
    """Is a relevant chunk inside the first `budget` characters of retrieved text?

    The fair comparison across chunk sizes: at equal k, a strategy with longer chunks simply
    shows the reader more text. A chunk counts only if it fits whole.
    """
    used = 0
    for r, n in zip(rel, lengths, strict=True):
        used += n
        if used > budget:
            return 0.0
        if r:
            return 1.0
    return 0.0
