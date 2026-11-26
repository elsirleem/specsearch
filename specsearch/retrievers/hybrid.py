"""Reciprocal rank fusion, and cross-encoder reranking."""

from __future__ import annotations

from typing import Any

from specsearch.retrievers.base import Retriever
from specsearch.schemas import Chunk, ScoredChunk


class RRFRetriever(Retriever):
    def __init__(self, parts: list[Retriever], k: int = 60, pool: int = 100) -> None:
        if not parts:
            raise ValueError("RRF needs at least one retriever")
        self.parts, self.k, self.pool = parts, k, pool

    def index(self, chunks: list[Chunk]) -> None:
        for p in self.parts:
            p.index(chunks)

    def query(self, text: str, top_k: int) -> list[ScoredChunk]:
        fused: dict[str, float] = {}
        for p in self.parts:
            for rank, s in enumerate(p.query(text, self.pool), start=1):
                fused[s.chunk_id] = fused.get(s.chunk_id, 0.0) + 1.0 / (self.k + rank)
        best = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:top_k]
        return [ScoredChunk(chunk_id=c, score=s) for c, s in best]


class RerankRetriever(Retriever):
    """Reorders the first stage's top `pool` with a cross-encoder."""

    MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, base: Retriever, pool: int = 50, scorer: Any = None) -> None:
        self.base, self.pool, self._scorer = base, pool, scorer

    def index(self, chunks: list[Chunk]) -> None:
        self._text = {c.chunk_id: c.text for c in chunks}
        self.base.index(chunks)

    def query(self, text: str, top_k: int) -> list[ScoredChunk]:
        if self._scorer is None:
            from sentence_transformers import CrossEncoder

            self._scorer = CrossEncoder(self.MODEL)
        cands = self.base.query(text, self.pool)
        if not cands:
            return []
        scores = self._scorer.predict(
            [(text, self._text[c.chunk_id]) for c in cands], show_progress_bar=False
        )
        ranked = sorted(zip(cands, scores, strict=True), key=lambda x: -float(x[1]))[:top_k]
        return [ScoredChunk(chunk_id=c.chunk_id, score=float(s)) for c, s in ranked]
