"""Okapi BM25 over an inverted index, with a choice of tokenizer."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable

import numpy as np

from specsearch.retrievers.base import Retriever
from specsearch.schemas import Chunk, ScoredChunk


def tokenize_alnum(text: str) -> list[str]:
    """Keeps numbers: "Latitude 5440" -> latitude, 5440."""
    return re.findall(r"[a-z0-9]+", text.lower())


def tokenize_words(text: str) -> list[str]:
    """patchpoint's identifier tokenizer, kept only to measure what it costs here.

    It cannot start a token on a digit, so "5440" and "5540" both vanish.
    """
    return [t.lower() for t in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text)]


class BM25Retriever(Retriever):
    def __init__(
        self,
        tokenize: Callable[[str], list[str]] = tokenize_alnum,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.tokenize, self.k1, self.b = tokenize, k1, b

    def index(self, chunks: list[Chunk]) -> None:
        self._ids = [c.chunk_id for c in chunks]
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lens = np.zeros(len(chunks))
        for row, c in enumerate(chunks):
            tf = Counter(self.tokenize(c.text))
            lens[row] = sum(tf.values())
            for term, count in tf.items():
                postings[term].append((row, count))
        n = len(chunks)
        norm = self.k1 * (1 - self.b + self.b * lens / (lens.mean() if n else 1.0))
        self._post: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, plist in postings.items():
            idx = np.array([i for i, _ in plist])
            f = np.array([x for _, x in plist], dtype=float)
            idf = np.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            self._post[term] = (idx, idf * f * (self.k1 + 1) / (f + norm[idx]))

    def query(self, text: str, top_k: int) -> list[ScoredChunk]:
        scores = np.zeros(len(self._ids))
        for term in self.tokenize(text):
            if term in self._post:
                idx, w = self._post[term]
                scores[idx] += w
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            ScoredChunk(chunk_id=self._ids[i], score=float(scores[i]))
            for i in order
            if scores[i] > 0
        ]
