from pathlib import Path

import pytest

from specsearch.eval.answer_run import Answer, load_answers, net_score, outcome, tune_threshold
from specsearch.schemas import Page
from specsearch.structured.parser import RecordStore, extract

DELL = """Dell AW2518H Monitor This product's estimated carbon footprint:
626 kgCO2e +/- 106 kgCO2e Report produced December, 2018 Dell uses PAIA
Product Weight
11.06 kg
Screen Size
25”
Assembly
Location
China
Product Lifetime
6 years
Use Location
EU
Energy Demand
(Yearly TEC)
50.9655 kWh"""
LENOVO = """Lenovo Product Carbon Footprint (PCF) Information Sheet
Issue Date 2019-12-04 Value: 550 kg of CO2e
that estimate has a mean of 343 kg of CO2e and
Product Weight
kg
4.00
Product Lifetime
years
Input
3"""


def pages(text):
    return [Page(doc_id="d", page=1, text=text)]


def test_dell_rules():
    r = extract(pages(DELL))
    assert r["gwp_total"] == "626 kgCO2e"
    assert r["weight"] == "11.06 kg"
    assert r["assembly_location"] == "China"
    assert r["yearly_tec"] == "50.9655 kWh"


def test_lenovo_rules_take_the_mean_not_the_headline_95th_percentile():
    r = extract(pages(LENOVO))
    assert r["gwp_total"].startswith("343")
    assert r["weight"] == "4.00"
    assert r["lifetime"] == "3"


def test_unknown_vendor_yields_no_record():
    assert extract(pages("Product Environmental Report 13-inch MacBook Air 161 kg")) == {}


def test_store_round_trip_and_missing_record():
    s = RecordStore()
    s.add("d1", {"weight": "4.00"})
    assert s.lookup("d1", "weight") == "4.00"
    assert s.lookup("d2", "weight") is None


def ans(margin, correct, answerable=True, text="x"):
    return Answer(
        question_id="q",
        system="B",
        answerable=answerable,
        text=text,
        margin=margin,
        correct=correct,
    )


def test_outcomes():
    assert outcome(ans(1.0, True), 0.0) == "correct"
    assert outcome(ans(1.0, False), 0.0) == "wrong"
    assert outcome(ans(-1.0, True), 0.0) == "abstain"
    assert outcome(ans(1.0, False, answerable=False), 0.0) == "wrong"
    assert outcome(ans(1.0, True, text=""), 0.0) == "abstain"


def test_threshold_is_tuned_to_refuse_low_confidence_mistakes():
    data = [ans(5, True), ans(4, True), ans(-2, False), ans(-3, False, answerable=False)]
    t = tune_threshold(data)
    assert -2 < t <= 4
    assert net_score(data, t) == 0.5


def test_infinite_margins_survive_saving(tmp_path: Path):
    rows = [ans(float("inf"), True), ans(float("-inf"), False, text="")]
    (tmp_path / "answers.jsonl").write_text("".join(a.model_dump_json() + "\n" for a in rows))
    assert [a.margin for a in load_answers(tmp_path)] == [float("inf"), float("-inf")]


@pytest.mark.parametrize("n", [0, 1])
def test_extract_handles_short_documents(n):
    assert extract(pages("") * n) == {}
