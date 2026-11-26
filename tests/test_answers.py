import pytest

from specsearch.eval.answers import canonical_gold, evidence_spans, find_values, is_correct


def vals(kind, text, **kw):
    return [round(v, 4) if isinstance(v, float) else v for v, _, _ in find_values(kind, text, **kw)]


@pytest.mark.parametrize("text", ["11.06 kg", "11.06kg", "11060 g", "weighs 11.06 kg."])
def test_mass_spellings_are_one_answer(text):
    assert is_correct("weight", text, 11.06)


@pytest.mark.parametrize("text", ["50.9655 kWh", "50965.5 Wh", "0.0509655 MWh"])
def test_energy_units_are_converted(text):
    assert is_correct("yearly_tec", text, 50.9655)


@pytest.mark.parametrize("text", ["626 kgCO2e", "626 kg CO2e", "626 kg of CO2e", "626 kg CO2 eq"])
def test_emission_spellings(text):
    assert is_correct("gwp_total", text, 626.0)


def test_thousands_separator_is_not_a_decimal():
    assert is_correct("gwp_total", "1,534 kg CO2e", 1534.0)
    assert not is_correct("gwp_total", "1,534 kg CO2e", 1.534)


def test_near_miss_is_wrong():
    assert not is_correct("weight", "1.36 kg", 1.41)
    assert not is_correct("screen_size", "13.3 inches", 13.0)


def test_two_different_values_is_not_an_answer():
    assert not is_correct("gwp_total", "343 kg CO2e or 550 kg CO2e", 343.0)


def test_empty_or_unrelated_answer_is_wrong():
    assert not is_correct("weight", "", 1.0)
    assert not is_correct("weight", "unknown", 1.0)


def test_bare_number_is_read_in_the_fields_unit():
    assert is_correct("weight", "4.00", 4.0)
    assert not is_correct("weight", "5.00", 4.0)


def test_mass_does_not_swallow_emissions():
    assert vals("mass", "626 kg CO2e") == []


@pytest.mark.parametrize(
    "text", ["463 kgCO2e +/- 92 kgCO2e", "463 +/- 92 kg", "463 kg of CO2e \u00b1 92 kg of CO2e"]
)
def test_uncertainty_is_not_a_second_answer(text):
    assert is_correct("gwp_total", text, 463.0)
    assert not is_correct("gwp_total", text, 92.0)


@pytest.mark.parametrize(
    "text", ["years | 5", "kg | Input: 4.00", "kg | Input: Input | Mean: 4.00"]
)
def test_unit_first_survives_cell_separators(text):
    kind = "time" if "years" in text else "mass"
    assert vals(kind, text, unit_first=True) in ([5.0], [4.0])


def test_table_rows_count_as_evidence():
    assert evidence_spans("weight", "Element: Product Weight | Unit: kg | Input: 4.00", 4.0)
    assert evidence_spans("weight", "Product Weight | kg | Input | 11.6", 11.6)


def test_unit_first_only_when_asked():
    assert vals("mass", "Product Weight kg 4.00") == []
    assert vals("mass", "Product Weight kg 4.00", unit_first=True) == [4.0]


def test_dates():
    assert is_correct("report_date", "Report produced December, 2018", "December 2018")
    assert is_correct("report_date", "2019-12-04", "December 2019")
    assert is_correct("report_date", "2018/07/12", "July 2018")
    assert is_correct("report_date", "November 10, 2020", "November 2020")
    assert is_correct("report_date", "March 2019", "2019")
    assert not is_correct("report_date", "2018", "December 2018")


def test_places():
    assert is_correct("use_location", "Worldwide", "WW")
    assert is_correct("assembly_location", "China", "CN")
    assert not is_correct("use_location", "please contact us", "US")


def test_ratio_is_compared_at_whole_percent():
    assert is_correct("gwp_use_ratio", "25.7%", 0.257)
    assert is_correct("gwp_use_ratio", "26%", 0.257)
    assert not is_correct("gwp_use_ratio", "28%", 0.257)


def test_evidence_needs_a_label_nearby():
    assert evidence_spans("weight", "Product Weight 11.06 kg", 11.06)
    assert not evidence_spans("weight", "ships with 11.06 kg of cardboard", 11.06)


def test_uncomparable_gold_is_reported_not_guessed():
    assert canonical_gold("use_location", "Atlantis") is None


def test_input_column_between_unit_and_value():
    assert vals("mass", "Weight kg Input 1.3 Primary Data", unit_first=True) == [1.3]
    assert evidence_spans("lifetime", "Product Lifetime years Input 5 Low COV", 5.0)


def test_spelled_out_years():
    assert evidence_spans("lifetime", "assuming four years of use: 305 kg CO2e", 4.0)
    assert is_correct("lifetime", "three-year", 3.0)


def test_dotted_dates():
    assert is_correct("report_date", "2019.7.16", "July 2019")


@pytest.mark.parametrize("text", ["2020.4.21", "1.2.3", "v2", "10/12", "..."])
def test_things_that_are_not_bare_numbers_are_wrong_not_a_crash(text):
    assert not is_correct("weight", text, 2.0)


def test_bare_thousands():
    assert is_correct("gwp_total", "1,534", 1534.0)
