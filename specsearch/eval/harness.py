"""Runs one configuration over one split and writes results/<run_id>/."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from specsearch.chunking.chunkers import chunk_document
from specsearch.eval import metrics as M
from specsearch.eval.answers import evidence_spans
from specsearch.eval.questions import QuestionSet, split_of
from specsearch.ingest.parse import load_pages
from specsearch.retrievers.base import Retriever
from specsearch.retrievers.bm25 import BM25Retriever, tokenize_words
from specsearch.retrievers.dense import DenseRetriever
from specsearch.retrievers.hybrid import RerankRetriever, RRFRetriever
from specsearch.retrievers.pgvector import EF_SEARCH, PgVectorRetriever
from specsearch.schemas import Chunk, Prediction, Question, RunConfig

RESULTS_DIR = Path("results")
TOP_K = 50
BUDGET = 4000
PRIMARY = f"hit@{BUDGET}c"


def build_retriever(name: str) -> Retriever:
    if name.endswith("+rerank"):
        return RerankRetriever(build_retriever(name.removesuffix("+rerank")))
    if name == "bm25":
        return BM25Retriever()
    if name == "bm25-words":
        return BM25Retriever(tokenize=tokenize_words)
    if name in ("minilm", "bge"):
        return DenseRetriever(name)
    if name.startswith("pg-"):
        # pgvector: pg-bge (HNSW), pg-ef1000-bge (HNSW, ef_search 1000), pg-exact-bge (no index)
        *opts, model = name.removeprefix("pg-").split("-")
        efs = [int(o.removeprefix("ef")) for o in opts if o.startswith("ef")]
        if set(opts) - {"exact"} - {f"ef{e}" for e in efs} or len(efs) > 1:
            raise ValueError(f"unknown retriever {name!r}")
        return PgVectorRetriever(
            model, exact="exact" in opts, ef_search=efs[0] if efs else EF_SEARCH
        )
    if name.startswith("rrf-"):
        return RRFRetriever([BM25Retriever(), build_retriever(name.removeprefix("rrf-"))])
    raise ValueError(f"unknown retriever {name!r}")


def run_id_for(corpus: str, split: str, chunker: str, retriever: str) -> str:
    return f"{corpus}-{split}-{chunker}-{retriever}"


def load_questions(corpus: str) -> QuestionSet:
    folder = Path("data/private") if corpus == "private" else Path("data")
    return QuestionSet.model_validate_json((folder / f"questions-{corpus}.json").read_text())


def in_split(qs: list[Question], split: str) -> list[Question]:
    if split not in ("dev", "test"):
        raise ValueError("split must be 'dev' or 'test'")
    return [q for q in qs if split_of(q.device_id) == split]


def make_chunks(doc_ids: list[str], chunker: str) -> list[Chunk]:
    strategy, _, flag = chunker.partition("+")
    return [c for d in doc_ids for c in chunk_document(strategy, load_pages(d), flag == "title")]


def is_relevant(chunk: Chunk, q: Question) -> bool:
    return chunk.doc_id == q.gold_doc_id and bool(evidence_spans(q.field, chunk.body, q.gold_value))


def score_question(ranked: list[Chunk], n_relevant: int, q: Question) -> dict[str, float]:
    rel = [is_relevant(c, q) for c in ranked]
    out = {f"hit@{k}": M.hit_at_k(rel, k) for k in (1, 5, 10)}
    out["mrr@10"] = M.mrr_at_k(rel, 10)
    # no chunk holds the evidence: the chunker split it apart, which counts as a miss
    out["recall@10"] = M.recall_at_k(rel, n_relevant, 10) if n_relevant else 0.0
    out["ndcg@10"] = M.ndcg_at_k(rel, n_relevant, 10) if n_relevant else 0.0
    out[PRIMARY] = M.hit_within_budget(rel, [len(c.text) for c in ranked], BUDGET)
    out["doc_hit@10"] = float(any(c.doc_id == q.gold_doc_id for c in ranked[:10]))
    out["evidence_lost"] = float(n_relevant == 0)
    return out


def run(corpus: str, split: str, chunker: str, retriever: str) -> dict[str, float]:
    qset = load_questions(corpus)
    questions = in_split(qset.questions, split)
    chunks = make_chunks(qset.doc_ids, chunker)
    by_id = {c.chunk_id: c for c in chunks}
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)

    r = build_retriever(retriever)
    t0 = time.perf_counter()
    r.index(chunks)
    index_s = time.perf_counter() - t0
    if questions:
        r.query(questions[0].text, TOP_K)  # model load is not query latency

    run_dir = RESULTS_DIR / run_id_for(corpus, split, chunker, retriever)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig(
        run_id=run_dir.name,
        corpus=corpus,  # type: ignore[arg-type]
        split=split,
        chunker=chunker,
        retriever=retriever,
        top_k=TOP_K,
        params={"budget_chars": BUDGET},
    )
    (run_dir / "config.json").write_text(cfg.model_dump_json(indent=2))

    rows, lat = [], []
    with (run_dir / "predictions.jsonl").open("w") as f:
        for q in questions:
            t0 = time.perf_counter()
            ranked = r.query(q.text, TOP_K)
            ms = (time.perf_counter() - t0) * 1000
            lat.append(ms)
            f.write(
                Prediction(
                    question_id=q.question_id, ranked=ranked, latency_ms=ms
                ).model_dump_json()
                + "\n"
            )
            n_rel = sum(is_relevant(c, q) for c in by_doc.get(q.gold_doc_id, []))
            rows.append(score_question([by_id[s.chunk_id] for s in ranked], n_rel, q))
    with (run_dir / "scores.jsonl").open("w") as f:
        for q, row in zip(questions, rows, strict=True):
            f.write(json.dumps({"question_id": q.question_id, **row}) + "\n")

    summary = _summarise(rows, len(chunks), lat)
    summary["index_seconds"] = index_s
    summary["index_from_cache"] = float(getattr(r, "index_was_cached", False))
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def _summarise(rows: list[dict[str, float]], chunks: int, lat: list[float]) -> dict[str, float]:
    summary: dict[str, float] = {"n_questions": len(rows), "n_chunks": chunks}
    for key in rows[0] if rows else {}:
        summary[key] = float(np.mean([row[key] for row in rows]))
    summary["latency_p50_ms"] = float(np.percentile(lat, 50)) if lat else 0.0
    summary["latency_p95_ms"] = float(np.percentile(lat, 95)) if lat else 0.0
    return summary


def rescore(run_dir: Path) -> dict[str, float]:
    """Re-grades saved rankings. Retrieval is not repeated, so only the grader can change."""
    cfg = RunConfig.model_validate_json((run_dir / "config.json").read_text())
    old = json.loads((run_dir / "metrics.json").read_text())
    qset = load_questions(cfg.corpus)
    by_q = {q.question_id: q for q in in_split(qset.questions, cfg.split)}
    chunks = make_chunks(qset.doc_ids, cfg.chunker)
    by_id = {c.chunk_id: c for c in chunks}
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    preds = [
        Prediction.model_validate_json(line)
        for line in (run_dir / "predictions.jsonl").read_text().splitlines()
    ]
    if {p.question_id for p in preds} != set(by_q):
        raise ValueError(f"{run_dir.name} was run on a different question set")
    rows = []
    with (run_dir / "scores.jsonl").open("w") as f:
        for p in preds:
            q = by_q[p.question_id]
            n_rel = sum(is_relevant(c, q) for c in by_doc.get(q.gold_doc_id, []))
            row = score_question([by_id[s.chunk_id] for s in p.ranked], n_rel, q)
            rows.append(row)
            f.write(json.dumps({"question_id": q.question_id, **row}) + "\n")
    summary = _summarise(rows, len(chunks), [p.latency_ms for p in preds])
    for key in ("index_seconds", "index_from_cache"):
        summary[key] = old[key]
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_scores(run_id: str) -> dict[str, dict[str, float]]:
    lines = (RESULTS_DIR / run_id / "scores.jsonl").read_text().splitlines()
    return {row.pop("question_id"): row for row in map(json.loads, lines)}
