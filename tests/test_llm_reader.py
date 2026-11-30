"""The LLM reader, with a fake client: no network, no key, no spending."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from specsearch.eval.answer_run import _llm_read_all
from specsearch.eval.llm_reader import (
    ANSWER_SCHEMA,
    EFFORT,
    LONG_PROMPT,
    MAX_TOKENS,
    NOT_STATED,
    Ledger,
    LLMReader,
    SpendCapReached,
    price,
)
from specsearch.schemas import Chunk, Question

GOLD = 1.3
Q = Question(
    question_id="d:weight",
    device_id="d",
    family="lenovo:x",
    field="weight",
    text="What is the product weight of the ThinkPad X?",
    gold_value=GOLD,
    gold_doc_id="doc",
)
CHUNK = Chunk(
    chunk_id="doc:2:0",
    doc_id="doc",
    page=2,
    text="Lenovo PCF ThinkPad X\nElement: Product Weight | Unit: kg | Input: 1.3",
)


def said(answer: str) -> str:
    """A reply in the structured form the reader asks for."""
    return json.dumps({"answer": answer})


class FakeClient:
    """Answers with whatever `reply` returns for a request, and records every request."""

    def __init__(self, reply: Callable[[dict[str, Any]], tuple[str, str]]) -> None:
        self.requests: list[dict[str, Any]] = []
        self.messages = self
        self._reply = reply

    def create(self, **request: Any) -> SimpleNamespace:
        self.requests.append(request)
        text, stop = self._reply(request)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text=text),
            ],
            stop_reason=stop,
            usage=SimpleNamespace(
                input_tokens=1000,
                output_tokens=100,
                cache_creation_input_tokens=None,
                cache_read_input_tokens=None,
            ),
        )


def _reader(tmp_path: Path, client: FakeClient, cap: float = 10.0) -> LLMReader:
    return LLMReader(
        client=client,
        ledger=Ledger(tmp_path / "spend.json", cap),
        cache_dir=tmp_path / "cache",
        workers=2,
    )


def test_the_answer_key_never_reaches_the_reader(tmp_path: Path) -> None:
    unrelated = CHUNK.model_copy(update={"text": "Assembly Location | China"})
    q = Q.model_copy(update={"gold_value": 987.654})
    client = FakeClient(lambda _: (said(NOT_STATED), "end_turn"))
    _llm_read_all("C", [(q, [unrelated], True)], _reader(tmp_path, client))
    sent = json.dumps(client.requests)
    assert "987.654" not in sent and "987" not in sent
    assert q.text in sent and "Assembly Location" in sent


@pytest.mark.parametrize(
    ("text", "stop", "answer", "correct"),
    [
        (said("1.3 kg"), "end_turn", "1.3 kg", True),
        (said(" 1.3 kg "), "end_turn", "1.3 kg", True),
        (said("2.1 kg"), "end_turn", "2.1 kg", False),
        (said(NOT_STATED), "end_turn", "", False),
        (said(f"{NOT_STATED}."), "end_turn", "", False),
        ("", "refusal", "", False),
        ('{"answer": "1.3', "max_tokens", "", False),
        ("1.3 kg", "end_turn", "", False),
        ('{"value": "1.3 kg"}', "end_turn", "", False),
    ],
)
def test_replies_become_answers(
    tmp_path: Path, text: str, stop: str, answer: str, correct: bool
) -> None:
    reader = _reader(tmp_path, FakeClient(lambda _: (text, stop)))
    (a,) = _llm_read_all("C", [(Q, [CHUNK], True)], reader)
    assert a.text == answer and a.correct is correct
    assert a.margin == (float("inf") if answer else float("-inf"))


def test_no_chunks_means_no_call_and_a_decline(tmp_path: Path) -> None:
    client = FakeClient(lambda _: (said("1.3 kg"), "end_turn"))
    (a,) = _llm_read_all("C-oracle", [(Q, [], True)], _reader(tmp_path, client))
    assert client.requests == [] and a.text == ""


def test_replies_are_cached_across_readers(tmp_path: Path) -> None:
    first = FakeClient(lambda _: (said("1.3 kg"), "end_turn"))
    _llm_read_all("C", [(Q, [CHUNK], True)], _reader(tmp_path, first))
    again = FakeClient(lambda _: (said("wrong"), "end_turn"))
    reader = _reader(tmp_path, again)
    (a,) = _llm_read_all("C", [(Q, [CHUNK], True)], reader)
    assert len(first.requests) == 1 and again.requests == []
    assert a.text == "1.3 kg" and reader.calls == 0
    assert reader.answers_usd == pytest.approx(price("claude-haiku-5-5", 1000, 100))


def test_request_settings(tmp_path: Path) -> None:
    client = FakeClient(lambda _: (said("1.3 kg"), "end_turn"))
    _llm_read_all("C", [(Q, [CHUNK], True)], _reader(tmp_path, client))
    (req,) = client.requests
    assert req["model"] == "claude-haiku-5-5" and req["max_tokens"] == MAX_TOKENS
    assert "temperature" not in req  # rejected by the API version the SDK sends
    assert req["output_config"] == {
        "effort": EFFORT,
        "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
    }
    assert req["messages"][0]["content"].endswith(f"Question: {Q.text}")


def test_spending_is_recorded_and_survives_a_restart(tmp_path: Path) -> None:
    client = FakeClient(lambda _: (said("1.3 kg"), "end_turn"))
    _llm_read_all("C", [(Q, [CHUNK], True)], _reader(tmp_path, client))
    assert Ledger(tmp_path / "spend.json", 10.0).spent == pytest.approx(
        price("claude-haiku-5-5", 1000, 100)
    )


def test_the_cap_stops_calls_before_they_are_made(tmp_path: Path) -> None:
    client = FakeClient(lambda _: (said("1.3 kg"), "end_turn"))
    with pytest.raises(SpendCapReached):
        _llm_read_all("C", [(Q, [CHUNK], True)], _reader(tmp_path, client, cap=1e-6))
    assert client.requests == []
    assert Ledger(tmp_path / "spend.json", 10.0).spent == 0.0


def test_long_prompts_cost_more_per_token() -> None:
    assert price("claude-haiku-5-5", LONG_PROMPT + 1, 0) > 4 * price(
        "claude-haiku-5-5", LONG_PROMPT, 0
    )


def test_unknown_models_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        LLMReader("some-other-model", ledger=Ledger(tmp_path / "s.json", 1.0))
