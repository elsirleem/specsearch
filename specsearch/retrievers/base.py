"""The interface every retriever implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

from specsearch.schemas import Chunk, ScoredChunk


class Retriever(ABC):
    @abstractmethod
    def index(self, chunks: list[Chunk]) -> None: ...

    @abstractmethod
    def query(self, text: str, top_k: int) -> list[ScoredChunk]: ...
