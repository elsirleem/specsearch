"""Read KEY=value lines from a .env file into the environment. Values are never printed.

A variable already set in the environment wins, and an empty value is skipped, so a blank
placeholder never hides a key set elsewhere. `.env` is in .gitignore; `.env.example` shows the
format.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_FILE = Path(".env")


def load_env(path: Path = ENV_FILE) -> list[str]:
    """Set each variable the file gives a value that is not set already. Returns their names."""
    if not path.is_file():
        return []
    names = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and value and key not in os.environ:
            os.environ[key] = value
            names.append(key)
    return names
