"""Why retrieve-then-read misses a question: one cause per question, from saved runs only.

The reader is shown the retrieved chunks that fit in the first 4,000 characters, the budget that
`hit@4000c` scores with the same chunk lengths, so the saved retrieval score says whether the
labelled evidence was in front of it. The answer run repeated that retrieval with the same setup.
"""

from __future__ import annotations

from specsearch.eval.answer_run import Answer, outcome
from specsearch.eval.answers import answer_values, canonical_gold, same_value
from specsearch.fields import FIELDS
from specsearch.schemas import Question

CAUSES: dict[str, str] = {
    "correct": "correct",
    "correct_without_evidence": "correct, though the labelled evidence was not in the context",
    "declined_not_retrieved": "declined; evidence not in the context",
    "declined_retrieved": "declined; evidence in the context, reader below the threshold",
    "wrong_not_retrieved": "wrong; evidence not in the context",
    "wrong_no_value": "wrong; evidence in the context, answer has no value of the right kind",
    "wrong_other_value": "wrong; evidence in the context, answer is a different value",
    "wrong_among_others": "wrong; evidence in the context, right value given with others",
}
"""In report order. Every answerable question gets exactly one."""
READING_CAUSES = (
    "declined_retrieved",
    "wrong_no_value",
    "wrong_other_value",
    "wrong_among_others",
)
"""Misses where the evidence was in front of the reader."""


def cause(q: Question, a: Answer, threshold: float, retrieved: bool) -> str:
    result = outcome(a, threshold)
    if result == "correct":
        return "correct" if retrieved else "correct_without_evidence"
    if result == "abstain":
        return "declined_retrieved" if retrieved else "declined_not_retrieved"
    if not retrieved:
        return "wrong_not_retrieved"
    values = answer_values(q.field, a.text)
    if not values:
        return "wrong_no_value"
    want = canonical_gold(q.field, q.gold_value)
    kind = FIELDS[q.field].kind
    if want is not None and any(same_value(kind, v, want) for v in values):
        return "wrong_among_others"
    return "wrong_other_value"
