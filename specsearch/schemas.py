"""Pydantic models shared across module boundaries."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CorpusName = Literal["boavizta", "private"]


class Device(BaseModel):
    """One ground-truth row: a device, its recorded values, and where they came from."""

    device_id: str
    corpus: CorpusName
    manufacturer: str
    name: str
    category: str = ""
    urls: list[str] = Field(default_factory=list)
    values: dict[str, float | str] = Field(default_factory=dict)


class FetchRecord(BaseModel):
    """What happened when one URL was requested. Failures are kept, never dropped."""

    doc_id: str
    url: str
    outcome: Literal["ok", "http_error", "robots_disallowed", "host_refused", "error", "too_large"]
    status: int | None = None
    content_type: str = ""
    sha256: str = ""
    n_bytes: int = 0
    detail: str = ""


class Page(BaseModel):
    doc_id: str
    page: int
    """1-based."""
    text: str
    """Reading order, as stored in the PDF."""
    layout_text: str = ""
    """Sorted by position, which keeps a label on the same line as its value."""
    tables: list[list[list[str]]] = Field(default_factory=list)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    page: int
    text: str
    """What is indexed, including any title prefix."""
    body: str = ""
    """Text from the page only. Relevance is judged on this, so a title cannot supply an answer."""


class ScoredChunk(BaseModel):
    chunk_id: str
    score: float


class Question(BaseModel):
    """A generated question. `gold_*` fields go to the scorer only, never to a retriever."""

    question_id: str
    device_id: str
    family: str
    """Split and resampling unit: questions about one family are not independent."""
    field: str
    text: str
    gold_value: float | str
    gold_unit: str = ""
    gold_doc_id: str
    gold_pages: list[int] = Field(default_factory=list)


class RunConfig(BaseModel):
    run_id: str
    corpus: CorpusName
    split: str
    chunker: str
    retriever: str
    top_k: int
    params: dict[str, str | int | float | bool] = Field(default_factory=dict)


class Prediction(BaseModel):
    question_id: str
    ranked: list[ScoredChunk]
    answer: float | str | None = None
    latency_ms: float = 0.0
