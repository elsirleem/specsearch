"""Builds the question set. Every exclusion is counted, so the funnel can be reported."""

from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from specsearch.eval.answers import canonical_gold, evidence_spans
from specsearch.fields import FIELDS
from specsearch.ingest.corpus import doc_id_for
from specsearch.ingest.parse import load_pages
from specsearch.schemas import Device, FetchRecord, Page, Question

DEV_SHARE = 0.3


class QuestionSet(BaseModel):
    questions: list[Question] = Field(default_factory=list)
    out_of_corpus: list[Question] = Field(default_factory=list)
    """About devices whose document could not be fetched: the right response is to abstain."""
    doc_ids: list[str] = Field(default_factory=list)
    funnel: dict[str, int] = Field(default_factory=dict)


def split_of(device_id: str) -> str:
    """Stable split by device, so all questions about one device land on the same side."""
    bucket = int(hashlib.sha256(f"split\0{device_id}".encode()).hexdigest()[:8], 16) % 1000
    return "dev" if bucket < DEV_SHARE * 1000 else "test"


def full_name(d: Device) -> str:
    if d.name.lower().startswith(d.manufacturer.lower()):
        return d.name
    return f"{d.manufacturer} {d.name}"


def family_of(d: Device) -> str:
    words = re.findall(r"[A-Za-z]+", d.name)
    return f"{d.manufacturer}:{words[0] if words else d.name}".lower()


def names_device(d: Device, pages: list[Page]) -> bool:
    """Does the document mention this device? Links rot into other products' documents."""
    text = " ".join(p.text for p in pages).lower()
    tokens = re.findall(r"[a-z0-9]+", d.name.lower())
    present = set(re.findall(r"[a-z0-9]+", text))
    numbered = [t for t in tokens if any(c.isdigit() for c in t)]
    if not tokens or any(t not in present for t in numbered):
        return False
    return sum(t in present for t in tokens) / len(tokens) >= 0.5


def _question(d: Device, field: str, doc_id: str, pages: list[int]) -> Question:
    spec = FIELDS[field]
    return Question(
        question_id=f"{d.device_id}:{field}",
        device_id=d.device_id,
        family=family_of(d),
        field=field,
        text=spec.question.format(device=full_name(d)),
        gold_value=d.values[field],
        gold_unit=spec.unit,
        gold_doc_id=doc_id,
        gold_pages=pages,
    )


def build(devices: list[Device], manifest: Path) -> QuestionSet:
    records = [FetchRecord(**json.loads(x)) for x in manifest.read_text().splitlines()]
    ok = {r.doc_id: r for r in records if r.outcome == "ok" and r.content_type == "application/pdf"}
    n: collections.Counter[str] = collections.Counter()
    n["devices"] = len(devices)

    names = collections.Counter(full_name(d).lower() for d in devices)
    by_content: dict[str, list[Device]] = collections.defaultdict(list)
    unfetched: list[Device] = []
    for d in devices:
        doc_ids = [doc_id_for(u) for u in d.urls if doc_id_for(u) in ok]
        if not doc_ids:
            n["drop_no_pdf"] += 1
            unfetched.append(d)
            continue
        by_content[ok[doc_ids[0]].sha256].append(d)

    qs = QuestionSet()
    for shared in by_content.values():
        doc_id = doc_id_for(next(u for u in shared[0].urls if doc_id_for(u) in ok))
        pages = load_pages(doc_id)
        if sum(len(p.text.strip()) for p in pages) < 200:
            n["drop_no_text_layer"] += len(shared)
            continue
        qs.doc_ids.append(doc_id)  # stays in the index as a distractor whatever happens below
        if len(shared) > 1:
            n["drop_document_shared_by_devices"] += len(shared)
            continue
        d = shared[0]
        if names[full_name(d).lower()] > 1:
            n["drop_duplicate_device_name"] += 1
            continue
        if not names_device(d, pages):
            n["drop_document_does_not_name_device"] += 1
            continue
        n["devices_kept"] += 1
        for field in FIELDS:
            if field not in d.values:
                continue
            n["values"] += 1
            if canonical_gold(field, d.values[field]) is None:
                n["drop_value_not_comparable"] += 1
                continue
            gold_pages = [
                p.page
                for p in pages
                if evidence_spans(field, p.text, d.values[field])
                or evidence_spans(field, p.layout_text, d.values[field])
                or any(
                    evidence_spans(field, " ".join(r), d.values[field]) for t in p.tables for r in t
                )
            ]
            if not gold_pages:
                n["drop_value_not_found_in_text"] += 1
                n[f"not_found:{field}"] += 1
                continue
            n[f"kept:{field}"] += 1
            qs.questions.append(_question(d, field, doc_id, gold_pages))
    n["questions"] = len(qs.questions)

    makers = {d.manufacturer for ds in by_content.values() for d in ds}
    for d in unfetched:
        if d.manufacturer not in makers or names[full_name(d).lower()] > 1:
            continue
        for field in ("gwp_total", "weight"):
            if field in d.values:
                qs.out_of_corpus.append(_question(d, field, "", []))
    n["out_of_corpus_questions"] = len(qs.out_of_corpus)
    n["documents_indexed"] = len(qs.doc_ids)
    qs.funnel = dict(n)
    return qs
