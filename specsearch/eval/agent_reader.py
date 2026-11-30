"""An agentic reader (D): C's reader, given tools to search again and to read a page in full.

D starts from exactly what C is shown, so D minus C is the value of letting the model look
further. The loop is written by hand and bounded, and every call goes through C's ledger and
cache. The tools reach the index and the parsed pages, never the answer key. See the addendum
of 30 November 2026 (an agentic reader) in docs/test-plan.md.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, cast

from pydantic import Field

from specsearch.cache import CACHE_DIR, content_key
from specsearch.eval.llm_reader import (
    ANSWER_SCHEMA,
    CHARS_PER_TOKEN_FLOOR,
    EFFORT,
    MAX_TOKENS,
    MODEL,
    SCHEMA_SHA256,
    WORKERS,
    CachedModel,
    Ledger,
    Reply,
    price,
)
from specsearch.schemas import Chunk

MAX_CALLS = 6
"""API calls per question. A reply still asking for a tool after this many counts as declined."""
PAGE_CHARS = 8_000
"""The most of one page `read_page` returns, after the document's title."""

SYSTEM = """\
You answer questions about electronic devices using excerpts from their manufacturers' product \
carbon footprint reports.

- Use only the excerpts and what your tools return, not outside knowledge.
- Each excerpt is labelled with its document and page. If the excerpts do not settle the \
question, use `search` to look for more, or `read_page` to read a page in full. Answer as soon \
as you can.
- The excerpts may describe several devices. Answer only for the device the question names.
- If an estimate is given both as a mean and as a percentile or upper bound, give the mean.
- Set `answer` to only the value and its unit as the excerpts give it, with no formatting or \
explanation, for example "12.3 kg", "350 kg CO2e", "18%", "4 years", "US" or "2021/03/15".
- If neither the excerpts nor your tools give the value for that device, set `answer` to \
NOT_STATED."""

PROMPT_SHA256 = hashlib.sha256(SYSTEM.encode()).hexdigest()

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search",
        "description": (
            "Search every report for passages that match a query, the way the excerpts were "
            "found. Returns the best matches, each labelled with its document and page, up to "
            "4,000 characters."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to look for, such as a device name and what is asked",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "read_page",
        "description": (
            f"Return one page of one report, up to {PAGE_CHARS:,} characters, after the "
            "report's title."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "document": {"type": "string", "description": "A document id from a label"},
                "page": {"type": "integer", "description": "A page number from a label"},
            },
            "required": ["document", "page"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]
TOOLS_SHA256 = hashlib.sha256(json.dumps(TOOLS, sort_keys=True).encode()).hexdigest()
_FIXED_CHARS = len(SYSTEM) + len(json.dumps(ANSWER_SCHEMA)) + len(json.dumps(TOOLS))


class Episode(Reply):
    """A reply, with how it was reached. `text` is the last reply, the answer object if any."""

    calls: int = 0
    tools: list[str] = Field(default_factory=list)
    """Each tool call, in order, such as "search: Lenovo M70 weight"."""


def label(c: Chunk) -> str:
    return f"[document {c.doc_id}, page {c.page}]\n{c.text}"


def first_message(question: str, chunks: Sequence[Chunk]) -> str:
    """What C is shown, with each chunk labelled so the model can ask for its page."""
    excerpts = "\n\n---\n\n".join(label(c) for c in chunks) or "(none)"
    return f"Excerpts:\n\n{excerpts}\n\nQuestion: {question}"


class Library:
    """What the tools reach: C's search for a new query, and the chunks of every page."""

    def __init__(self, search: Callable[[str], list[Chunk]], chunks: Sequence[Chunk]) -> None:
        self._search = search
        self._lock = threading.Lock()
        self._pages: dict[tuple[str, int], list[Chunk]] = {}
        for c in chunks:
            self._pages.setdefault((c.doc_id, c.page), []).append(c)

    def run(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        """A tool's result, and whether it is an error the model should see as one."""
        if name == "search":
            query = str(args.get("query", "")).strip()
            if not query:
                return "Error: the query is empty.", True
            with self._lock:  # one search at a time: the encoders are shared between threads
                found = self._search(query)
            return "\n\n---\n\n".join(label(c) for c in found) or "Nothing matched.", False
        if name == "read_page":
            try:
                key = (str(args["document"]), int(args["page"]))
            except (KeyError, TypeError, ValueError):
                return "Error: give a document id and a page number from a label.", True
            got = self._pages.get(key)
            if not got:
                return "Error: no such document and page.", True
            first = got[0]
            title = first.text[: len(first.text) - len(first.body)].strip() if first.body else ""
            body = "\n\n".join(c.body or c.text for c in got)[:PAGE_CHARS]
            return f"[document {key[0]}, page {key[1]}]\n{title}\n\n{body}".strip(), False
        return f"Error: there is no tool named {name}.", True


def _describe(name: str, args: dict[str, Any]) -> str:
    if name == "read_page":
        return f"read_page: {args.get('document')} page {args.get('page')}"
    return f"{name}: {args.get('query', json.dumps(args))}"


class AgentReader(CachedModel):
    """D: reads what C is shown, and may search and read pages before it answers."""

    row = Episode

    def __init__(
        self,
        model: str = MODEL,
        client: Any = None,
        ledger: Ledger | None = None,
        cache_dir: Path = CACHE_DIR / "agent_reader",
        workers: int = WORKERS,
    ) -> None:
        settings = {
            "model": model,
            "effort": EFFORT,
            "max_tokens": MAX_TOKENS,
            "prompt_sha256": PROMPT_SHA256,
            "answer_schema_sha256": SCHEMA_SHA256,
            "tools_sha256": TOOLS_SHA256,
            "max_calls": MAX_CALLS,
            "page_chars": PAGE_CHARS,
        }
        super().__init__(model, settings, client, ledger, cache_dir, workers)

    def _episode(self, user: str, library: Library) -> Episode:
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        prompt_tokens = math.ceil((_FIXED_CHARS + len(user)) / CHARS_PER_TOKEN_FLOOR)
        usd, tokens_in, tokens_out = 0.0, 0, 0
        used: list[str] = []
        for n in range(1, MAX_CALLS + 1):
            r, cost = self._call(
                price(self.name, prompt_tokens, MAX_TOKENS),
                model=self.name,
                max_tokens=MAX_TOKENS,
                system=SYSTEM,
                thinking={"type": "adaptive"},
                output_config={
                    "effort": EFFORT,
                    "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
                },
                tools=TOOLS,
                messages=list(messages),
            )
            usd += cost
            tokens_in += r.usage.input_tokens
            tokens_out += r.usage.output_tokens
            if r.stop_reason != "tool_use":
                return Episode(
                    text="".join(b.text for b in r.content if b.type == "text"),
                    stop_reason=r.stop_reason or "",
                    input_tokens=tokens_in,
                    output_tokens=tokens_out,
                    usd=usd,
                    calls=n,
                    tools=used,
                )
            results, added = [], 0
            for b in r.content:
                if b.type != "tool_use":
                    continue
                args = dict(b.input)
                content, is_error = library.run(b.name, args)
                used.append(_describe(b.name, args))
                result: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": b.id,
                    "content": content,
                }
                if is_error:
                    result["is_error"] = True
                results.append(result)
                added += len(content)
            # thinking and tool-use blocks go back unchanged, as the API requires
            messages += [
                {"role": "assistant", "content": r.content},
                {"role": "user", "content": results},
            ]
            # the next prompt is this one, plus what the model wrote, plus the tool results
            prompt_tokens = (
                r.usage.input_tokens
                + r.usage.output_tokens
                + math.ceil((added + 200 * len(results)) / CHARS_PER_TOKEN_FLOOR)
            )
        return Episode(
            text="",
            stop_reason="max_calls",
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            usd=usd,
            calls=MAX_CALLS,
            tools=used,
        )

    def read(
        self, items: Sequence[tuple[str, Sequence[Chunk]]], library: Library, index: str
    ) -> list[Episode]:
        """One episode per (question, chunks), in order. Runs only the uncached ones.

        `index` names the chunker and retriever the tools search, so an episode cached for one
        index is never reused for another.
        """
        users = [first_message(q, cs) for q, cs in items]
        keys = [content_key(f"{index}\n{u}") for u in users]
        todo = sorted({(k, u) for k, u in zip(keys, users, strict=True) if k not in self._cache})
        self._run_all([(k, partial(self._episode, u, library)) for k, u in todo])
        out = [cast(Episode, self._cache[k]) for k in keys]
        self.answers_usd += sum(e.usd for e in out)
        return out
