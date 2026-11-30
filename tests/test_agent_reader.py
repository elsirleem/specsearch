"""The agentic reader, with a scripted fake client: no network, no key, no spending."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from specsearch.eval.agent_reader import (
    MAX_CALLS,
    PAGE_CHARS,
    SYSTEM,
    TOOLS,
    AgentReader,
    Episode,
    Library,
    first_message,
)
from specsearch.eval.llm_reader import (
    ANSWER_SCHEMA,
    EFFORT,
    NO_CONTEXT,
    NOT_STATED,
    Ledger,
    Reply,
    SpendCapReached,
    answer_text,
)
from specsearch.eval.llm_reader import SYSTEM as C_SYSTEM
from specsearch.schemas import Chunk, Question

QUESTION = "What is the product weight of the ThinkPad X?"
TITLE = "Lenovo PCF ThinkPad X"
SEEN = Chunk(
    chunk_id="doc:1:0", doc_id="doc", page=1, text=f"{TITLE}\nAssembly Location | China", body=""
)
FOUND = Chunk(
    chunk_id="doc:2:0",
    doc_id="doc",
    page=2,
    text=f"{TITLE}\nElement: Product Weight | Unit: kg | Input: 1.3",
    body="Element: Product Weight | Unit: kg | Input: 1.3",
)


def _c(answer: str) -> Reply:
    """C's reply to the same question, as its cache holds it."""
    return Reply(
        text=json.dumps({"answer": answer}),
        stop_reason="end_turn",
        input_tokens=500,
        output_tokens=50,
        usd=0.0001,
    )


C_DECLINED = _c(NOT_STATED)
Step = tuple[list[SimpleNamespace], str]


def text(answer: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=json.dumps({"answer": answer}))


def tool(name: str, **args: Any) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=f"t-{name}", name=name, input=args)


THINKING = SimpleNamespace(type="thinking", thinking="", signature="sig")


class ScriptedClient:
    """Replies with the next step of a script (the last step repeats); records every request."""

    def __init__(self, script: list[Step]) -> None:
        self.requests: list[dict[str, Any]] = []
        self.messages = self
        self._script = script

    def create(self, **request: Any) -> SimpleNamespace:
        self.requests.append(request)
        blocks, stop = self._script[min(len(self.requests), len(self._script)) - 1]
        return SimpleNamespace(
            content=[THINKING, *blocks],
            stop_reason=stop,
            usage=SimpleNamespace(
                input_tokens=1000,
                output_tokens=100,
                cache_creation_input_tokens=None,
                cache_read_input_tokens=None,
            ),
        )


def _library(searched: list[str] | None = None) -> Library:
    def search(query: str) -> list[Chunk]:
        if searched is not None:
            searched.append(query)
        return [FOUND]

    return Library(search, [SEEN, FOUND])


def _reader(tmp_path: Path, client: ScriptedClient, cap: float = 25.0) -> AgentReader:
    return AgentReader(
        client=client,
        ledger=Ledger(tmp_path / "spend.json", cap),
        cache_dir=tmp_path / "cache",
        workers=2,
    )


def _read(
    reader: AgentReader,
    library: Library | None = None,
    index: str = "idx",
    first: Reply = C_DECLINED,
) -> Episode:
    (episode,) = reader.read([(QUESTION, [SEEN])], library or _library(), index, [first])
    return episode


def test_when_c_answers_d_keeps_its_answer_and_calls_nothing(tmp_path: Path) -> None:
    client = ScriptedClient([([text("wrong")], "end_turn")])
    reader = _reader(tmp_path, client)
    e = _read(reader, first=_c("1.3 kg"))
    assert answer_text(e) == "1.3 kg" and not e.escalated and e.calls == 1
    assert client.requests == [] and reader.calls == 0 and e.usd == pytest.approx(0.0001)


def test_when_c_declines_the_agent_runs(tmp_path: Path) -> None:
    client = ScriptedClient([([text("1.3 kg")], "end_turn")])
    e = _read(_reader(tmp_path, client))
    assert answer_text(e) == "1.3 kg" and e.escalated and e.calls == 2 and e.tools == []


def test_when_c_had_nothing_to_read_the_agent_runs(tmp_path: Path) -> None:
    client = ScriptedClient([([text("1.3 kg")], "end_turn")])
    e = _read(_reader(tmp_path, client), first=NO_CONTEXT)
    assert e.escalated and e.calls == 1  # C made no call


def test_searches_then_answers(tmp_path: Path) -> None:
    searched: list[str] = []
    client = ScriptedClient(
        [([tool("search", query="ThinkPad X weight")], "tool_use"), ([text("1.3 kg")], "end_turn")]
    )
    e = _read(_reader(tmp_path, client), _library(searched))
    assert searched == ["ThinkPad X weight"]
    assert answer_text(e) == "1.3 kg" and e.calls == 3
    assert e.tools == ["search: ThinkPad X weight"]
    assistant, results = client.requests[1]["messages"][1:]
    assert assistant["content"][0] is THINKING  # thinking goes back unchanged
    (result,) = results["content"]
    assert result["tool_use_id"] == "t-search" and "is_error" not in result
    assert result["content"].startswith("[document doc, page 2]")
    assert "Input: 1.3" in result["content"]


def test_read_page_gives_the_title_once_then_the_page() -> None:
    library = _library()
    page, error = library.run("read_page", {"document": "doc", "page": 2})
    assert not error and page.count(TITLE) == 1 and page.endswith("Input: 1.3")
    for bad in ({"document": "doc", "page": 9}, {"document": "nope", "page": 1}, {}):
        assert library.run("read_page", bad)[1]
    assert library.run("search", {"query": " "})[1]
    assert library.run("delete_everything", {})[1]


def test_a_long_page_is_cut() -> None:
    long = FOUND.model_copy(update={"body": "x" * (PAGE_CHARS * 2)})
    page, _ = Library(lambda _: [], [long]).run("read_page", {"document": "doc", "page": 2})
    assert page.count("x") == PAGE_CHARS


def test_errors_reach_the_model_as_errors(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ([tool("read_page", document="doc", page=9)], "tool_use"),
            ([text(NOT_STATED)], "end_turn"),
        ]
    )
    e = _read(_reader(tmp_path, client))
    (result,) = client.requests[1]["messages"][2]["content"]
    assert result["is_error"] is True and answer_text(e) == ""


def test_the_call_limit_declines(tmp_path: Path) -> None:
    client = ScriptedClient([([tool("search", query="again")], "tool_use")])
    e = _read(_reader(tmp_path, client))
    assert len(client.requests) == MAX_CALLS and e.calls == 1 + MAX_CALLS
    assert e.stop_reason == "max_calls" and answer_text(e) == ""


def test_the_answer_key_never_reaches_the_model(tmp_path: Path) -> None:
    q = Question(
        question_id="d:weight",
        device_id="d",
        family="lenovo:x",
        field="weight",
        text=QUESTION,
        gold_value=987.654,
        gold_doc_id="doc",
    )
    client = ScriptedClient(
        [([tool("search", query="weight")], "tool_use"), ([text("1.3 kg")], "end_turn")]
    )
    # the reader is given what run_agent_answers gives it: question text, chunks, C's reply
    _reader(tmp_path, client).read([(q.text, [SEEN])], _library(), "idx", [C_DECLINED])
    sent = json.dumps(client.requests, default=vars)
    assert "987" not in sent and q.text in sent


def test_request_settings(tmp_path: Path) -> None:
    client = ScriptedClient([([text("1.3 kg")], "end_turn")])
    _read(_reader(tmp_path, client))
    (req,) = client.requests
    assert req["system"] == SYSTEM and SYSTEM.startswith(C_SYSTEM + "\n\n")
    assert req["tools"] == TOOLS and all(t["strict"] for t in TOOLS)
    assert req["output_config"] == {
        "effort": EFFORT,
        "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
    }
    assert req["thinking"] == {"type": "adaptive"} and "temperature" not in req
    assert req["messages"] == [{"role": "user", "content": first_message(QUESTION, [SEEN])}]
    assert "[document doc, page 1]" in req["messages"][0]["content"]


def test_episodes_are_cached_per_index(tmp_path: Path) -> None:
    first = ScriptedClient([([text("1.3 kg")], "end_turn")])
    _read(_reader(tmp_path, first))
    again = ScriptedClient([([text("wrong")], "end_turn")])
    reader = _reader(tmp_path, again)
    assert answer_text(_read(reader)) == "1.3 kg" and again.requests == [] and reader.calls == 0
    _read(reader, index="another index")
    assert len(again.requests) == 1


def test_the_cap_stops_calls_before_they_are_made(tmp_path: Path) -> None:
    client = ScriptedClient([([text("1.3 kg")], "end_turn")])
    with pytest.raises(SpendCapReached):
        _read(_reader(tmp_path, client, cap=1e-6))
    assert client.requests == []


def test_every_call_is_paid_for(tmp_path: Path) -> None:
    script: list[Step] = [([tool("search", query="q")], "tool_use"), ([text("1.3 kg")], "end_turn")]
    reader = _reader(tmp_path, ScriptedClient(script))
    e = _read(reader)
    assert reader.calls == 2 and e.input_tokens == 500 + 2000 and e.output_tokens == 50 + 200
    agent_usd = Ledger(tmp_path / "spend.json", 25.0).spent  # C's call was paid when C ran
    assert e.usd == pytest.approx(0.0001 + agent_usd)
