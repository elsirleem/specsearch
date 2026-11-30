"""A fixed sample of test questions, for checking the answer key against the documents by hand.

Each row holds a question, the value the answer key expects and where the grader found it. The
reviewer marks it right, wrong or unclear against the document the pipeline read. The sample is
drawn once; see the addendum of 27 November 2026 in docs/test-plan.md.
"""

from __future__ import annotations

import csv
import math
import os
import random
from collections.abc import Callable
from pathlib import Path

from specsearch.eval.answers import evidence_spans
from specsearch.fields import FIELDS
from specsearch.schemas import Page, Question

CHECK_FILE = Path("data/answer-key-check.csv")
DOCS_DIR = Path("data/check-docs")
"""Links named by check number to the documents in data/raw. Not committed."""
GROUPS = ("dell", "lenovo", "other")
PER_GROUP = 20
SEED = 0
VERDICTS = ("right", "wrong", "unclear")
REVIEWED = ("yes", "")
"""`yes` once the author has checked the row against the document."""
COLUMNS = [
    "check",
    "question",
    "expected",
    "evidence_pages",
    "find_text",
    "local_copy",
    "document_url",
    "vendor",
    "field",
    "question_id",
    "doc_id",
    "verdict",
    "note",
    "reviewed",
]
"""`evidence_pages` are the pages of the stored copy (`local_copy`) where the grader found the
value, counted from 1. The live `document_url` may have changed since it was fetched."""


def group_of_vendor(vendor: str) -> str:
    return vendor if vendor in GROUPS else "other"


def group_of(q: Question) -> str:
    return group_of_vendor(q.family.split(":")[0])


def draw(questions: list[Question], per_group: int = PER_GROUP, seed: int = SEED) -> list[Question]:
    """One question from each of `per_group` random devices per group, in random order."""
    rng = random.Random(seed)
    by_device: dict[str, list[Question]] = {}
    for q in sorted(questions, key=lambda q: q.question_id):
        by_device.setdefault(q.device_id, []).append(q)
    picked = []
    for g in GROUPS:
        devices = sorted(d for d, qs in by_device.items() if group_of(qs[0]) == g)
        for d in rng.sample(devices, min(per_group, len(devices))):
            picked.append(rng.choice(by_device[d]))
    rng.shuffle(picked)
    return picked


def expected_text(q: Question) -> str:
    """The answer key's value as a reader would write it: '439 kg CO2e', '12%', 'CN'."""
    v = q.gold_value
    if isinstance(v, str):
        return v
    spec = FIELDS[q.field]
    if spec.kind == "ratio":
        return f"{v * 100:.10g}%"
    return f"{v:.10g} {spec.unit}"


def find_text(q: Question, pages: list[Page]) -> str:
    """What the grader matched, on the first page where it found the value."""
    for p in pages:
        if p.page not in q.gold_pages:
            continue
        for text in [p.text, p.layout_text, *(" ".join(r) for t in p.tables for r in t)]:
            spans = evidence_spans(q.field, text, q.gold_value)
            if spans:
                start, end = spans[0]
                return " ".join(text[start:end].split())
    return ""


def sheet_rows(
    picked: list[Question], pages_of: Callable[[str], list[Page]], url_of: dict[str, str]
) -> list[dict[str, str]]:
    return [
        {
            "check": str(i),
            "question": q.text,
            "expected": expected_text(q),
            "evidence_pages": ", ".join(str(p) for p in q.gold_pages),
            "find_text": find_text(q, pages_of(q.gold_doc_id)),
            "local_copy": str(DOCS_DIR / f"{i:02d}.pdf"),
            "document_url": url_of.get(q.gold_doc_id, ""),
            "vendor": q.family.split(":")[0],
            "field": q.field,
            "question_id": q.question_id,
            "doc_id": q.gold_doc_id,
            "verdict": "",
            "note": "",
            "reviewed": "",
        }
        for i, q in enumerate(picked, 1)
    ]


def write_sheet(rows: list[dict[str, str]], path: Path = CHECK_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def read_sheet(path: Path = CHECK_FILE) -> list[dict[str, str]]:
    """The sheet with verdicts normalised; an unknown verdict is an error, not a guess."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        verdict = (r.get("verdict") or "").strip().lower()
        if verdict and verdict not in VERDICTS:
            raise ValueError(f"check {r['check']}: verdict {verdict!r} is not one of {VERDICTS}")
        r["verdict"] = verdict
        r["note"] = (r.get("note") or "").strip()
        reviewed = (r.get("reviewed") or "").strip().lower()
        if reviewed not in REVIEWED:
            raise ValueError(f"check {r['check']}: reviewed must be 'yes' or empty")
        if reviewed and not verdict:
            raise ValueError(f"check {r['check']}: reviewed but has no verdict")
        r["reviewed"] = reviewed
    return rows


def link_docs(rows: list[dict[str, str]], raw_dir: Path) -> int:
    """Hard-link data/check-docs/NN.pdf to the stored document, so it opens by check number.

    Not a symlink: editor PDF viewers follow one to data/raw/<id>/doc, which has no .pdf
    extension and lies outside the folder they may read, and then show nothing."""
    linked = 0
    for r in rows:
        src, dst = raw_dir / r["doc_id"] / "doc", Path(r["local_copy"])
        if not src.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.link(src, dst)
        linked += 1
    return linked


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for k/n. Unlike a bootstrap, it stays informative when k is 0."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return (max(0.0, centre - half), min(1.0, centre + half))
