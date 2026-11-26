"""Extractive question answering over retrieved text.

A local SQuAD2 model: no API cost, no vendor-specific rules, and it can say "no answer".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from specsearch.cache import CACHE_DIR, content_key

MODEL = "deepset/roberta-base-squad2"
MAX_ANSWER_TOKENS = 16


class Span(BaseModel):
    text: str
    margin: float
    """Best span score minus the no-answer score. Higher means more confident."""


class ExtractiveReader:
    def __init__(self, model: str = MODEL) -> None:
        self.name = model
        self._tok: Any = None
        self._path = CACHE_DIR / "reader" / f"{content_key(model)}.jsonl"
        self._cache: dict[str, Span] = {}
        if self._path.exists():
            for line in self._path.read_text().splitlines():
                row = json.loads(line)
                self._cache[row["k"]] = Span(text=row["t"], margin=row["m"])

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self._torch = torch
        self._device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._tok = AutoTokenizer.from_pretrained(self.name)
        self._net = AutoModelForQuestionAnswering.from_pretrained(self.name)
        self._net.to(self._device).eval()

    def _infer(self, pairs: list[tuple[str, str]]) -> list[Span]:
        if self._tok is None:
            self._load()
        enc = self._tok(
            [q for q, _ in pairs],
            [c for _, c in pairs],
            truncation="only_second",
            max_length=384,
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping").numpy()
        with self._torch.no_grad():
            out = self._net(**{k: v.to(self._device) for k, v in enc.items()})
        starts = out.start_logits.float().cpu().numpy()
        ends = out.end_logits.float().cpu().numpy()
        spans = []
        for i, (_, context) in enumerate(pairs):
            in_context = np.array([s == 1 for s in enc.sequence_ids(i)])
            s = np.where(in_context, starts[i], -np.inf)
            e = np.where(in_context, ends[i], -np.inf)
            grid = s[:, None] + e[None, :]
            n = len(s)
            width = np.arange(n)[None, :] - np.arange(n)[:, None]
            grid[(width < 0) | (width >= MAX_ANSWER_TOKENS)] = -np.inf
            a, b = np.unravel_index(int(np.argmax(grid)), grid.shape)
            null = float(starts[i][0] + ends[i][0])
            if not np.isfinite(grid[a, b]):
                spans.append(Span(text="", margin=-1e9))
                continue
            text = context[offsets[i][a][0] : offsets[i][b][1]].strip()
            spans.append(Span(text=text, margin=float(grid[a, b]) - null))
        return spans

    def read(self, pairs: list[tuple[str, str]], batch: int = 32) -> list[Span]:
        """One best span per (question, context) pair. Results are cached on disk."""
        keys = [content_key(q, c) for q, c in pairs]
        todo = {k: p for k, p in zip(keys, pairs, strict=True) if k not in self._cache}
        items = sorted(todo.items(), key=lambda kv: len(kv[1][1]))
        for i in range(0, len(items), batch):
            part = items[i : i + batch]
            found = self._infer([p for _, p in part])
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a") as f:
                for (k, _), span in zip(part, found, strict=True):
                    self._cache[k] = span
                    f.write(json.dumps({"k": k, "t": span.text, "m": span.margin}) + "\n")
        return [self._cache[k] for k in keys]


def best_span(spans: list[Span]) -> Span | None:
    return max(spans, key=lambda s: s.margin) if spans else None
