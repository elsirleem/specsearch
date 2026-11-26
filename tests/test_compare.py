import json

import pytest

from specsearch.eval import harness
from specsearch.eval.compare import compare, holm


def write(tmp, run, scores):
    d = tmp / run
    d.mkdir()
    (d / "scores.jsonl").write_text(
        "".join(
            json.dumps({"question_id": q, harness.PRIMARY: s}) + "\n" for q, s in scores.items()
        )
    )


def test_compare_pairs_by_question_id(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "RESULTS_DIR", tmp_path)
    write(tmp_path, "a", {"d1:x": 1.0, "d2:x": 1.0})
    write(tmp_path, "b", {"d2:x": 0.0, "d1:x": 1.0})
    r = compare("a", "b")
    assert r["diff"] == 0.5 and r["n_clusters"] == 2


def test_compare_refuses_different_question_sets(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "RESULTS_DIR", tmp_path)
    write(tmp_path, "a", {"d1:x": 1.0})
    write(tmp_path, "b", {"d2:x": 1.0})
    with pytest.raises(ValueError):
        compare("a", "b")


def test_holm_matches_a_worked_example():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_never_exceeds_one():
    assert max(holm([0.9, 0.8])) == 1.0
