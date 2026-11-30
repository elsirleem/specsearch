"""Exact cosine search over sentence-transformer embeddings."""

from __future__ import annotations

from typing import Any

import numpy as np

from specsearch.cache import cached_array
from specsearch.retrievers.base import Retriever
from specsearch.schemas import Chunk, ScoredChunk

MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    "bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "),
}
_LOADED: dict[str, Any] = {}


def load_encoder(name: str) -> Any:
    if name not in _LOADED:
        from sentence_transformers import SentenceTransformer

        _LOADED[name] = SentenceTransformer(MODELS[name][0])
    return _LOADED[name]


class DenseRetriever(Retriever):
    def __init__(self, model: str = "minilm") -> None:
        self.model = model

    def index(self, chunks: list[Chunk]) -> None:
        self._ids = [c.chunk_id for c in chunks]
        texts = [c.text for c in chunks]

        def compute() -> np.ndarray:
            return np.asarray(
                load_encoder(self.model).encode(
                    texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False
                )
            )

        self._emb, self.index_was_cached = cached_array(
            "embeddings", [MODELS[self.model][0], *texts], compute
        )

    @property
    def embeddings(self) -> np.ndarray:
        """One normalised row per indexed chunk, in the order of `ids`."""
        return self._emb

    @property
    def ids(self) -> list[str]:
        return self._ids

    def encode_query(self, text: str) -> np.ndarray:
        """The query vector, with the model's query prefix, normalised."""
        return np.asarray(
            load_encoder(self.model).encode(
                [MODELS[self.model][1] + text], normalize_embeddings=True, show_progress_bar=False
            )[0]
        )

    def query(self, text: str, top_k: int) -> list[ScoredChunk]:
        q = self.encode_query(text)
        scores = self._emb @ q
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [ScoredChunk(chunk_id=self._ids[i], score=float(scores[i])) for i in order]
