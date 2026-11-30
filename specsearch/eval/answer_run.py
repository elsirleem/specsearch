"""End-to-end answers: structured lookup (A) against retrieve-then-read (B, and C with an LLM).

B-oracle reads only the correct document, so B-oracle minus B is the cost of retrieval, and
A minus B-oracle is the cost of reading without vendor rules. C and C-oracle are the same with
an LLM reader, and D is C with tools to search and read pages (docs/test-plan.md, addenda of
30 November 2026).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from specsearch.eval.agent_reader import AgentReader, Library
from specsearch.eval.answers import is_correct
from specsearch.eval.harness import (
    BUDGET,
    RESULTS_DIR,
    TOP_K,
    build_retriever,
    in_split,
    make_chunks,
)
from specsearch.eval.harness import load_questions as _load
from specsearch.eval.llm_reader import LLMReader, answer_text
from specsearch.eval.reader import ExtractiveReader, best_span
from specsearch.ingest.parse import load_pages
from specsearch.retrievers.base import Retriever
from specsearch.schemas import Chunk, Page, Question
from specsearch.structured import generic
from specsearch.structured import parser as parser_module
from specsearch.structured.parser import ALL_VENDORS, RecordStore, extract, pattern_count

Item = tuple[Question, list[Chunk], bool]
"""A question, the chunks a reader is shown, and whether the corpus can answer it."""


class Answer(BaseModel):
    question_id: str
    system: str
    answerable: bool
    text: str
    margin: float
    """Confidence. Structured lookups are +inf when a record exists and -inf when none does."""
    correct: bool


def outcome(a: Answer, threshold: float) -> str:
    if a.margin < threshold or not a.text:
        return "abstain"
    return "correct" if a.answerable and a.correct else "wrong"


def net_score(answers: list[Answer], threshold: float) -> float:
    """+1 right, -1 wrong, 0 for declining. Fixed before any threshold was tuned."""
    value = {"correct": 1.0, "wrong": -1.0, "abstain": 0.0}
    return float(np.mean([value[outcome(a, threshold)] for a in answers]))


def tune_threshold(answers: list[Answer]) -> float:
    margins = sorted({a.margin for a in answers if np.isfinite(a.margin)})
    grid = [float("-inf"), *margins[:: max(1, len(margins) // 400)]]
    return max(grid, key=lambda t: net_score(answers, t))


def _within_budget(chunks: list[Chunk]) -> list[Chunk]:
    out, used = [], 0
    for c in chunks:
        used += len(c.text)
        if used > BUDGET:
            break
        out.append(c)
    return out


def _grade(q: Question, text: str, answerable: bool) -> bool:
    return answerable and bool(text) and is_correct(q.field, text, q.gold_value)


def _read_all(
    system: str,
    items: list[tuple[Question, list[Chunk], bool]],
    reader: ExtractiveReader,
) -> list[Answer]:
    flat = [(q.text, c.text) for q, cs, _ in items for c in cs]
    spans = reader.read(flat)
    out, i = [], 0
    for q, cs, answerable in items:
        best = best_span(spans[i : i + len(cs)])
        i += len(cs)
        text = best.text if best else ""
        out.append(
            Answer(
                question_id=q.question_id,
                system=system,
                answerable=answerable,
                text=text,
                margin=best.margin if best else float("-inf"),
                correct=_grade(q, text, answerable),
            )
        )
    return out


def _lookup_all(
    system: str,
    parse: Callable[[list[Page]], dict[str, str]],
    doc_ids: list[str],
    qs: list[Question],
    ooc: list[Question],
) -> list[Answer]:
    """A structured system: parse every document into SQLite, then answer by lookup."""
    store = RecordStore()
    for doc_id in doc_ids:
        store.add(doc_id, parse(load_pages(doc_id)))
    answers: list[Answer] = []
    for q, answerable in [(q, True) for q in qs] + [(q, False) for q in ooc]:
        text = store.lookup(q.gold_doc_id, q.field) or ""
        answers.append(
            Answer(
                question_id=q.question_id,
                system=system,
                answerable=answerable,
                text=text,
                margin=float("inf") if text else float("-inf"),
                correct=_grade(q, text, answerable),
            )
        )
    return answers


def run_parsers(corpus: str, split: str) -> Path:
    """The parsers added after the first test scoring (docs/test-plan.md, addendum)."""
    qset = _load(corpus)
    qs = in_split(qset.questions, split)
    ooc = in_split(qset.out_of_corpus, split)
    answers = _lookup_all(
        "A-vendor", lambda p: extract(p, ALL_VENDORS), qset.doc_ids, qs, ooc
    ) + _lookup_all("A-generic", generic.extract, qset.doc_ids, qs, ooc)
    run_dir = RESULTS_DIR / f"parsers-{corpus}-{split}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "corpus": corpus,
                "split": split,
                "systems": ["A-vendor", "A-generic"],
                "patterns": {
                    **{f"A-vendor:{v}": pattern_count(v) for v in ALL_VENDORS},
                    "A-generic": generic.pattern_count(),
                },
                # which rules produced these answers, so a later edit cannot pass for them
                "source_sha256": {
                    Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                    for m in (parser_module, generic)
                    if m.__file__
                },
            },
            indent=2,
        )
    )
    with (run_dir / "answers.jsonl").open("w") as f:
        for a in answers:
            f.write(a.model_dump_json() + "\n")
    return run_dir


def _retrieved(
    r: Retriever, by_id: dict[str, Chunk], qs: list[Question], ooc: list[Question]
) -> list[Item]:
    """What a reader is shown: the top chunks, in rank order, up to the character budget."""
    return [
        (q, _within_budget([by_id[s.chunk_id] for s in r.query(q.text, TOP_K)]), answerable)
        for q, answerable in [(q, True) for q in qs] + [(q, False) for q in ooc]
    ]


def run_answers(corpus: str, split: str, chunker: str, retriever: str) -> Path:
    qset = _load(corpus)
    qs = in_split(qset.questions, split)
    ooc = in_split(qset.out_of_corpus, split)
    chunks = make_chunks(qset.doc_ids, chunker)
    by_id = {c.chunk_id: c for c in chunks}
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)

    answers = _lookup_all("A", extract, qset.doc_ids, qs, ooc)

    reader = ExtractiveReader()
    answers += _read_all("B-oracle", [(q, by_doc.get(q.gold_doc_id, []), True) for q in qs], reader)
    r = build_retriever(retriever)
    r.index(chunks)
    t0 = time.perf_counter()
    items = _retrieved(r, by_id, qs, ooc)
    answers += _read_all("B", items, reader)
    seconds = time.perf_counter() - t0

    run_dir = RESULTS_DIR / f"answers-{corpus}-{split}-{chunker}-{retriever}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "corpus": corpus,
                "split": split,
                "chunker": chunker,
                "retriever": retriever,
                "reader": reader.name,
                "budget_chars": BUDGET,
                "seconds_for_B": seconds,
            },
            indent=2,
        )
    )
    with (run_dir / "answers.jsonl").open("w") as f:
        for a in answers:
            f.write(a.model_dump_json() + "\n")
    return run_dir


def _llm_read_all(system: str, items: list[Item], reader: LLMReader) -> list[Answer]:
    replies = reader.read([(q.text, [c.text for c in cs]) for q, cs, _ in items])
    out = []
    for (q, _, answerable), reply in zip(items, replies, strict=True):
        text = answer_text(reply)
        out.append(
            Answer(
                question_id=q.question_id,
                system=system,
                answerable=answerable,
                text=text,
                margin=float("inf") if text else float("-inf"),
                correct=_grade(q, text, answerable),
            )
        )
    return out


def llm_run_dir(corpus: str, split: str, chunker: str, retriever: str, model: str) -> Path:
    return RESULTS_DIR / f"llm-{model}-{corpus}-{split}-{chunker}-{retriever}"


def run_llm_answers(
    corpus: str, split: str, chunker: str, retriever: str, reader: LLMReader
) -> Path:
    """C reads what B was shown; C-oracle reads every chunk of the correct document."""
    qset = _load(corpus)
    qs = in_split(qset.questions, split)
    ooc = in_split(qset.out_of_corpus, split)
    chunks = make_chunks(qset.doc_ids, chunker)
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    r = build_retriever(retriever)
    r.index(chunks)

    # C first: if the spending cap stops the run, the comparison that matters most is complete
    answers = _llm_read_all("C", _retrieved(r, {c.chunk_id: c for c in chunks}, qs, ooc), reader)
    oracle = [(q, by_doc.get(q.gold_doc_id, []), True) for q in qs]
    answers += _llm_read_all("C-oracle", oracle, reader)

    run_dir = llm_run_dir(corpus, split, chunker, retriever, reader.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "corpus": corpus,
                "split": split,
                "chunker": chunker,
                "retriever": retriever,
                "budget_chars": BUDGET,
                **reader.settings,
                "usd_for_these_answers": round(reader.answers_usd, 4),
                "api_calls_this_run": reader.calls,
                "usd_all_runs": round(reader.ledger.spent, 4),
                "cap_usd": reader.ledger.cap,
            },
            indent=2,
        )
    )
    with (run_dir / "answers.jsonl").open("w") as f:
        for a in answers:
            f.write(a.model_dump_json() + "\n")
    return run_dir


def agent_run_dir(corpus: str, split: str, chunker: str, retriever: str, model: str) -> Path:
    return RESULTS_DIR / f"agent-{model}-{corpus}-{split}-{chunker}-{retriever}"


def run_agent_answers(
    corpus: str, split: str, chunker: str, retriever: str, reader: AgentReader
) -> Path:
    """D is C's answer, or, where C declines, an agent whose tools search C's index."""
    qset = _load(corpus)
    qs = in_split(qset.questions, split)
    ooc = in_split(qset.out_of_corpus, split)
    chunks = make_chunks(qset.doc_ids, chunker)
    by_id = {c.chunk_id: c for c in chunks}
    r = build_retriever(retriever)
    r.index(chunks)
    items = _retrieved(r, by_id, qs, ooc)

    def search(query: str) -> list[Chunk]:
        return _within_budget([by_id[s.chunk_id] for s in r.query(query, TOP_K)])

    # C's replies come from its cache when C has run on this split; one ledger for both
    first_reader = LLMReader(reader.name, ledger=reader.ledger)
    first = first_reader.read([(q.text, [c.text for c in cs]) for q, cs, _ in items])
    episodes = reader.read(
        [(q.text, cs) for q, cs, _ in items],
        Library(search, chunks),
        f"{chunker}/{retriever}",
        first,
    )
    answers = []
    for (q, _, answerable), e in zip(items, episodes, strict=True):
        text = answer_text(e)
        answers.append(
            Answer(
                question_id=q.question_id,
                system="D",
                answerable=answerable,
                text=text,
                margin=float("inf") if text else float("-inf"),
                correct=_grade(q, text, answerable),
            )
        )

    run_dir = agent_run_dir(corpus, split, chunker, retriever, reader.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "corpus": corpus,
                "split": split,
                "chunker": chunker,
                "retriever": retriever,
                "budget_chars": BUDGET,
                **reader.settings,
                "usd_for_these_answers": round(reader.answers_usd, 4),
                "api_calls_this_run": reader.calls + first_reader.calls,
                "usd_all_runs": round(reader.ledger.spent, 4),
                "cap_usd": reader.ledger.cap,
            },
            indent=2,
        )
    )
    with (run_dir / "answers.jsonl").open("w") as f:
        for a in answers:
            f.write(a.model_dump_json() + "\n")
    with (run_dir / "steps.jsonl").open("w") as f:
        for (q, _, _), e in zip(items, episodes, strict=True):
            row = {"question_id": q.question_id, "calls": e.calls, "stop": e.stop_reason}
            row["escalated"] = e.escalated
            f.write(json.dumps({**row, "tools": e.tools, "usd": round(e.usd, 6)}) + "\n")
    return run_dir


def load_answers(run_dir: Path) -> list[Answer]:
    out = []
    for line in (run_dir / "answers.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["margin"] is None:  # pydantic writes infinities as null
            row["margin"] = float("inf") if row["text"] else float("-inf")
        out.append(Answer(**row))
    return out
