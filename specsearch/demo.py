"""A synthetic corpus, so the pipeline and its regression floor run without any real document.

Not a result: the numbers it prints describe made-up devices only.
"""

from __future__ import annotations

import random

from specsearch.chunking.chunkers import chunk_document
from specsearch.eval import metrics as M
from specsearch.eval.harness import is_relevant
from specsearch.retrievers.bm25 import BM25Retriever
from specsearch.schemas import Page, Question

N_DEVICES = 60


def build(seed: int = 0) -> tuple[dict[str, list[Page]], list[Question]]:
    rng = random.Random(seed)
    docs: dict[str, list[Page]] = {}
    questions = []
    for i in range(N_DEVICES):
        name = f"Acme Model {5000 + i * 10}"
        weight, years = round(rng.uniform(1, 9), 2), rng.randint(3, 8)
        filler = " ".join(rng.choice(["impact", "model", "stage", "energy"]) for _ in range(260))
        cover = f"{name}\nEstimated carbon footprint: {rng.randint(100, 900)} kgCO2e\n{filler}"
        table = f"{filler}\nProduct Weight {weight} kg\nProduct Lifetime {years} years"
        doc_id = f"demo{i}"
        docs[doc_id] = [
            Page(doc_id=doc_id, page=1, text=cover, layout_text=cover),
            Page(doc_id=doc_id, page=2, text=table, layout_text=table),
        ]
        questions.append(
            Question(
                question_id=f"{doc_id}:weight",
                device_id=doc_id,
                family="acme",
                field="weight",
                text=f"What is the product weight of the {name}?",
                gold_value=weight,
                gold_doc_id=doc_id,
            )
        )
    return docs, questions


def hit_at_10(titled: bool) -> float:
    docs, questions = build()
    chunks = [c for pages in docs.values() for c in chunk_document("fixed", pages, titled)]
    by_id = {c.chunk_id: c for c in chunks}
    r = BM25Retriever()
    r.index(chunks)
    hits = [
        M.hit_at_k([is_relevant(by_id[s.chunk_id], q) for s in r.query(q.text, 10)], 10)
        for q in questions
    ]
    return sum(hits) / len(hits)
