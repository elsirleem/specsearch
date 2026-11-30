import pytest

from specsearch.eval.answer_run import Answer
from specsearch.eval.failures import CAUSES, cause
from specsearch.schemas import Question

Q = Question(
    question_id="d:weight",
    device_id="d",
    family="lenovo:x",
    field="weight",
    text="What is the product weight of d?",
    gold_value=1.3,
    gold_doc_id="doc",
)


def _a(text: str, margin: float = 5.0) -> Answer:
    return Answer(
        question_id="d:weight",
        system="B",
        answerable=True,
        text=text,
        margin=margin,
        correct=text == "1.3 kg",
    )


@pytest.mark.parametrize(
    ("text", "margin", "retrieved", "expected"),
    [
        ("1.3 kg", 5.0, True, "correct"),
        ("1.3 kg", 5.0, False, "correct_without_evidence"),
        ("1.3 kg", 0.5, True, "declined_retrieved"),
        ("", 5.0, False, "declined_not_retrieved"),
        ("2.1 kg", 5.0, False, "wrong_not_retrieved"),
        ("Unit: kg", 5.0, True, "wrong_no_value"),
        ("2.1 kg", 5.0, True, "wrong_other_value"),
        ("1.3 kg 1.5 kg", 5.0, True, "wrong_among_others"),
    ],
)
def test_each_cause(text: str, margin: float, retrieved: bool, expected: str) -> None:
    assert cause(Q, _a(text, margin), threshold=1.0, retrieved=retrieved) == expected


def test_every_cause_has_a_label() -> None:
    assert all(CAUSES.values())
