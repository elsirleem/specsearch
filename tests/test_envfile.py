import os
from pathlib import Path

import pytest

from specsearch.envfile import load_env


@pytest.fixture
def environ(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """A stand-in for os.environ, so nothing leaks into other tests."""
    fake: dict[str, str] = {}
    monkeypatch.setattr(os, "environ", fake)
    return fake


def _ours(environ: dict[str, str]) -> dict[str, str]:
    """Without the variable pytest itself writes while a test runs."""
    return {k: v for k, v in environ.items() if k != "PYTEST_CURRENT_TEST"}


def test_sets_values_and_skips_the_rest(tmp_path: Path, environ: dict[str, str]) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "# a comment\n\nA_KEY=plain\nexport B_KEY='quoted value'\nC_KEY=\"x=y\"\n"
        "EMPTY_KEY=\nnot a variable\n"
    )
    assert load_env(env) == ["A_KEY", "B_KEY", "C_KEY"]
    assert _ours(environ) == {"A_KEY": "plain", "B_KEY": "quoted value", "C_KEY": "x=y"}


def test_the_environment_wins(tmp_path: Path, environ: dict[str, str]) -> None:
    environ["A_KEY"] = "from the shell"
    env = tmp_path / ".env"
    env.write_text("A_KEY=from the file\n")
    assert load_env(env) == []
    assert environ["A_KEY"] == "from the shell"


def test_no_file_is_fine(tmp_path: Path, environ: dict[str, str]) -> None:
    assert load_env(tmp_path / "missing") == [] and _ours(environ) == {}
