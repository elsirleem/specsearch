"""Content-hash disk cache for embeddings."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

CACHE_DIR = Path(".cache")


def content_key(*parts: str) -> str:
    """Hash with a length prefix per part, so ("ab", "c") and ("a", "bc") differ."""
    h = hashlib.sha256()
    for part in parts:
        raw = part.encode("utf-8")
        h.update(len(raw).to_bytes(8, "big"))
        h.update(raw)
    return h.hexdigest()


def cached_array(
    namespace: str, parts: Sequence[str], compute: Callable[[], np.ndarray]
) -> tuple[np.ndarray, bool]:
    """Returns (array, was_cached)."""
    path = CACHE_DIR / namespace / f"{content_key(*parts)}.npy"
    if path.exists():
        return np.load(path), True
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, value)
    tmp.replace(path)  # atomic, so an interrupted run never leaves a half-written entry
    return value, False
