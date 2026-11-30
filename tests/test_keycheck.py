import collections
from pathlib import Path

import pytest

from specsearch.eval.keycheck import (
    draw,
    expected_text,
    find_text,
    group_of,
    link_docs,
    read_sheet,
    sheet_rows,
    wilson,
    write_sheet,
)
from specsearch.eval.report import check_table
from specsearch.schemas import Page, Question


def _q(
    device: str, field: str = "weight", vendor: str = "dell", gold: float | str = 1.5
) -> Question:
    return Question(
        question_id=f"{device}:{field}",
        device_id=device,
        family=f"{vendor}:x",
        field=field,
        text=f"What is the product weight of {device}?",
        gold_value=gold,
        gold_doc_id=f"doc-{device}",
        gold_pages=[1],
    )


def _pool() -> list[Question]:
    return [
        _q(f"{v}{i}", f, v)
        for v in ("dell", "lenovo", "apple", "google")
        for i in range(30)
        for f in ("weight", "lifetime")
    ]


def test_draw_takes_one_question_per_device_and_balances_groups() -> None:
    picked = draw(_pool(), per_group=5, seed=0)
    assert len(picked) == len({q.device_id for q in picked}) == 15
    assert collections.Counter(group_of(q) for q in picked) == {"dell": 5, "lenovo": 5, "other": 5}


def test_draw_is_fixed_by_the_seed_and_ignores_input_order() -> None:
    first = [q.question_id for q in draw(_pool(), per_group=5, seed=0)]
    again = [q.question_id for q in draw(list(reversed(_pool())), per_group=5, seed=0)]
    assert first == again
    assert first != [q.question_id for q in draw(_pool(), per_group=5, seed=1)]


def test_draw_takes_every_device_of_a_small_group() -> None:
    qs = [_q(f"dell{i}") for i in range(30)] + [_q("fp1", vendor="fairphone")]
    picked = draw(qs, per_group=5)
    assert collections.Counter(group_of(q) for q in picked) == {"dell": 5, "other": 1}


def test_expected_text_reads_like_the_document() -> None:
    assert expected_text(_q("a", gold=11.0)) == "11 kg"
    assert expected_text(_q("a", gold=50.9655)) == "50.9655 kg"
    assert expected_text(_q("a", "gwp_use_ratio", gold=0.29)) == "29%"
    assert expected_text(_q("a", "assembly_location", gold="CN")) == "CN"


def test_find_text_is_the_grader_match_on_a_gold_page() -> None:
    q = _q("a", gold=1.5)
    elsewhere = Page(doc_id="doc-a", page=2, text="Weight 1.5 kg")
    gold = Page(doc_id="doc-a", page=1, text="Product weight:  1.50\nkg, typical")
    assert find_text(q, [elsewhere, gold]) == "1.50 kg"
    assert find_text(q, [Page(doc_id="doc-a", page=1, text="Height 1.5 m")]) == ""


def test_sheet_round_trip_normalises_verdicts(tmp_path: Path) -> None:
    path = tmp_path / "check.csv"
    rows = sheet_rows([_q("a"), _q("b")], lambda _: [], {"doc-a": "https://example.com/a.pdf"})
    assert rows[0]["document_url"] == "https://example.com/a.pdf"
    assert rows[1]["local_copy"].endswith("02.pdf")
    rows[0]["verdict"] = " Right "
    write_sheet(rows, path)
    assert [r["verdict"] for r in read_sheet(path)] == ["right", ""]


def test_unknown_verdict_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "check.csv"
    rows = sheet_rows([_q("a")], lambda _: [], {})
    rows[0]["verdict"] = "probably"
    write_sheet(rows, path)
    with pytest.raises(ValueError, match="check 1"):
        read_sheet(path)


def test_reviewed_needs_yes_and_a_verdict(tmp_path: Path) -> None:
    path = tmp_path / "check.csv"
    rows = sheet_rows([_q("a")], lambda _: [], {})
    rows[0]["reviewed"] = "maybe"
    write_sheet(rows, path)
    with pytest.raises(ValueError, match="'yes' or empty"):
        read_sheet(path)
    rows[0]["reviewed"] = "yes"
    write_sheet(rows, path)
    with pytest.raises(ValueError, match="no verdict"):
        read_sheet(path)


def test_link_docs_points_at_the_stored_document(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    (raw / "doc-a").mkdir(parents=True)
    (raw / "doc-a" / "doc").write_bytes(b"%PDF-1.4")
    rows = sheet_rows([_q("a"), _q("b")], lambda _: [], {})
    for r in rows:
        r["local_copy"] = str(tmp_path / "links" / Path(r["local_copy"]).name)
    link = tmp_path / "links" / "01.pdf"
    link.parent.mkdir()
    link.symlink_to(raw / "doc-a" / "doc")  # as the first version linked them
    assert link_docs(rows, raw) == 1
    assert link.read_bytes() == b"%PDF-1.4"
    assert not link.is_symlink()  # a real .pdf entry, which editor PDF viewers can open
    assert link.samefile(raw / "doc-a" / "doc")  # the stored copy itself, not a duplicate
    assert link_docs(rows, raw) == 1  # relinking replaces the old link


def test_wilson_interval() -> None:
    lo, hi = wilson(0, 20)
    assert lo == 0.0 and 0.16 < hi < 0.17
    lo, hi = wilson(10, 20)
    assert (lo + hi) / 2 == pytest.approx(0.5)
    assert wilson(0, 0) == (0.0, 1.0)


def test_check_table_counts_and_lists_flagged_entries(tmp_path: Path) -> None:
    path = tmp_path / "check.csv"
    rows = sheet_rows([_q("d1"), _q("d2"), _q("l1", vendor="lenovo")], lambda _: [], {})
    rows[0]["verdict"], rows[1]["verdict"] = "right", "wrong"
    rows[0]["reviewed"] = "Yes"
    rows[1]["note"] = "document gives 1.6 kg | for the 14-inch model"
    write_sheet(rows, path)
    table = check_table(path)
    assert "| Dell | 2 | 2 | 1 | 1 | 0 | 50.0% [9.5%, 90.5%] | 1 |" in table
    assert "| Lenovo | 1 | 0 | 0 | 0 | 0 | - | 0 |" in table
    assert any("1.6 kg \\| for the 14-inch" in line for line in table)
    assert check_table(tmp_path / "missing.csv") == [
        "Not drawn yet: run `specsearch check-sample`."
    ]
