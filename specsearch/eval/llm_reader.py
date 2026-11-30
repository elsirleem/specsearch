"""An LLM reader: the text retrieve-then-read is given, read by a Claude model.

The reader sees the question and the chunks, never the answer key. Every reply is cached on disk
by model, settings, prompt and input, so a rerun or the report never pays twice, and a ledger of
what was spent enforces a hard cap across runs. See the addendum of 30 November 2026 in
docs/test-plan.md.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from specsearch.cache import CACHE_DIR, content_key

MODEL = "claude-haiku-5-5"
EFFORT = "low"
MAX_TOKENS = 2048
"""Thinking counts towards it, so it is well above the few tokens an answer needs."""
WORKERS = 8
CAP_USD = 25.0
"""Hard cap on what all LLM runs together may spend. Raising it is a decision for the author:
$10 for the LLM reader, raised to $25 for the agentic reader (test-plan.md addenda)."""
NOT_STATED = "NOT_STATED"
LEDGER = CACHE_DIR / "llm_reader" / "spend.json"

PRICES: dict[str, tuple[float, float, float, float]] = {
    # USD per million tokens: input, output; then input, output for prompts over LONG_PROMPT
    "claude-haiku-5-5": (0.10, 0.50, 0.50, 2.50),
}
LONG_PROMPT = 100_000
CHARS_PER_TOKEN_FLOOR = 2.0
"""For the worst case before a call. Report text runs at three to four characters a token."""

SYSTEM = """\
You answer questions about electronic devices using excerpts from their manufacturers' product \
carbon footprint reports.

- Use only the excerpts, not outside knowledge.
- The excerpts may describe several devices. Answer only for the device the question names.
- If an estimate is given both as a mean and as a percentile or upper bound, give the mean.
- Set `answer` to only the value and its unit as the excerpts give it, with no formatting or \
explanation, for example "12.3 kg", "350 kg CO2e", "18%", "4 years", "US" or "2021/03/15".
- If the excerpts do not state the value for that device, set `answer` to NOT_STATED."""

PROMPT_SHA256 = hashlib.sha256(SYSTEM.encode()).hexdigest()

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}
"""Structured output: the reply is {"answer": ...}, so no explanation can sit beside the value."""
SCHEMA_SHA256 = hashlib.sha256(json.dumps(ANSWER_SCHEMA, sort_keys=True).encode()).hexdigest()


class Reply(BaseModel):
    text: str
    """What the model wrote, as it wrote it."""
    stop_reason: str
    input_tokens: int
    output_tokens: int
    usd: float


def answer_text(r: Reply) -> str:
    """The answer to grade, or "" when the reader declined, refused or was cut off."""
    if r.stop_reason != "end_turn":
        return ""
    try:
        said = str(json.loads(r.text)["answer"]).strip()
    except (ValueError, KeyError, TypeError):
        return ""  # structured output rules this out; a reply that is not JSON counts as declined
    return "" if NOT_STATED in said else said


def price(
    model: str, input_tokens: int, output_tokens: int, cache_write: int = 0, cache_read: int = 0
) -> float:
    p_in, p_out, long_in, long_out = PRICES[model]
    if input_tokens + cache_write + cache_read > LONG_PROMPT:
        p_in, p_out = long_in, long_out
    paid_in = input_tokens + 1.25 * cache_write + 0.1 * cache_read
    return (paid_in * p_in + output_tokens * p_out) / 1e6


def worst_case_usd(model: str, user: str) -> float:
    chars = len(SYSTEM) + len(json.dumps(ANSWER_SCHEMA)) + len(user)
    tokens = math.ceil(chars / CHARS_PER_TOKEN_FLOOR)
    return price(model, tokens, MAX_TOKENS)


def user_message(question: str, chunks: Sequence[str]) -> str:
    excerpts = "\n\n---\n\n".join(chunks)
    return f"Excerpts:\n\n{excerpts}\n\nQuestion: {question}"


NO_CONTEXT = Reply(text="", stop_reason="no_context", input_tokens=0, output_tokens=0, usd=0.0)
"""For a question with nothing to read: no call is made, and it counts as declined."""


class SpendCapReached(RuntimeError):
    pass


class Ledger:
    """What the LLM reader has spent across runs. A call is made only if its worst case fits."""

    def __init__(self, path: Path, cap_usd: float) -> None:
        self.path, self.cap = path, cap_usd
        self.spent = float(json.loads(path.read_text())["usd"]) if path.exists() else 0.0
        self._held = 0.0
        self._lock = threading.Lock()

    def hold(self, usd: float) -> None:
        with self._lock:
            if self.spent + self._held + usd > self.cap:
                raise SpendCapReached(
                    f"spent ${self.spent:.2f} of the ${self.cap:.2f} cap; the next call "
                    f"could cost up to ${usd:.4f}"
                )
            self._held += usd

    def settle(self, held: float, actual: float) -> None:
        with self._lock:
            self._held -= held
            self.spent += actual
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps({"usd": self.spent}))
            tmp.replace(self.path)


class CachedModel:
    """What the LLM readers share: a client made on first use, the ledger, and a reply cache.

    The cache file is named by a hash of `settings`, so a change of model, prompt or settings
    starts a new file and never reuses a reply made under other settings.
    """

    row: type[Reply] = Reply

    def __init__(
        self,
        model: str,
        settings: dict[str, Any],
        client: Any,
        ledger: Ledger | None,
        cache_dir: Path,
        workers: int,
    ) -> None:
        if model not in PRICES:
            raise ValueError(f"no prices for {model}; add them to PRICES before using it")
        self.name = model
        self.settings = settings
        self.ledger = ledger or Ledger(LEDGER, CAP_USD)
        self.calls = 0
        """API calls this reader made; cached replies are not calls."""
        self.answers_usd = 0.0
        """What the replies it returned cost when they were made, cached or not."""
        self._client = client
        self._workers = workers
        self._lock = threading.Lock()
        self._path = cache_dir / f"{content_key(json.dumps(self.settings, sort_keys=True))}.jsonl"
        self._cache: dict[str, Reply] = {}
        if self._path.exists():
            for line in self._path.read_text().splitlines():
                row = json.loads(line)
                self._cache[row.pop("k")] = self.row(**row)

    def _api(self) -> Any:
        if self._client is None:
            # imported here so the pipeline and its tests run without the optional `llm` extra
            anthropic = importlib.import_module("anthropic")
            self._client = anthropic.Anthropic(max_retries=5)
        return self._client

    def _call(self, held: float, **request: Any) -> tuple[Any, float]:
        """One API call, made only if `held` (its worst-case cost) fits under the cap."""
        self.ledger.hold(held)
        try:
            r = self._api().messages.create(**request)
        except BaseException:
            self.ledger.settle(held, 0.0)
            raise
        u = r.usage
        usd = price(
            self.name,
            u.input_tokens,
            u.output_tokens,
            u.cache_creation_input_tokens or 0,
            u.cache_read_input_tokens or 0,
        )
        self.ledger.settle(held, usd)
        with self._lock:
            self.calls += 1
        return r, usd

    def _store(self, key: str, reply: Reply) -> None:
        with self._lock:
            self._cache[key] = reply
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a") as f:
                f.write(json.dumps({"k": key, **reply.model_dump()}) + "\n")

    def _run_all(self, todo: Sequence[tuple[str, Callable[[], Reply]]]) -> None:
        """Make and cache the replies for `todo`, in parallel; the first failure stops the rest."""
        if not todo:
            return

        def one(key: str, make: Callable[[], Reply]) -> None:
            self._store(key, make())

        with ThreadPoolExecutor(self._workers) as pool:
            futures = [pool.submit(one, k, make) for k, make in todo]
            try:
                for f in futures:
                    f.result()
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise


class LLMReader(CachedModel):
    """C: reads the chunks it is given and answers, in one call."""

    def __init__(
        self,
        model: str = MODEL,
        client: Any = None,
        ledger: Ledger | None = None,
        cache_dir: Path = CACHE_DIR / "llm_reader",
        workers: int = WORKERS,
    ) -> None:
        settings = {
            "model": model,
            "effort": EFFORT,
            "max_tokens": MAX_TOKENS,
            "prompt_sha256": PROMPT_SHA256,
            "answer_schema_sha256": SCHEMA_SHA256,
        }
        super().__init__(model, settings, client, ledger, cache_dir, workers)

    def _ask(self, user: str) -> Reply:
        r, usd = self._call(
            worst_case_usd(self.name, user),
            model=self.name,
            max_tokens=MAX_TOKENS,
            system=SYSTEM,
            thinking={"type": "adaptive"},
            output_config={
                "effort": EFFORT,
                "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
            },
            messages=[{"role": "user", "content": user}],
        )
        return Reply(
            text="".join(b.text for b in r.content if b.type == "text"),
            stop_reason=r.stop_reason or "",
            input_tokens=r.usage.input_tokens,
            output_tokens=r.usage.output_tokens,
            usd=usd,
        )

    def read(self, items: Sequence[tuple[str, Sequence[str]]]) -> list[Reply]:
        """One reply per (question, chunks), in order. Calls the API only for uncached inputs."""
        users = [user_message(q, cs) if cs else "" for q, cs in items]
        keys = [content_key(u) for u in users]
        todo = sorted(
            {(k, u) for k, u in zip(keys, users, strict=True) if u and k not in self._cache}
        )
        self._run_all([(k, partial(self._ask, u)) for k, u in todo])
        out = [self._cache[k] if u else NO_CONTEXT for k, u in zip(keys, users, strict=True)]
        self.answers_usd += sum(r.usd for r in out)
        return out
