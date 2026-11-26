"""The parsers added after the first test scoring: per-vendor rules for more vendors, and a
vendor-independent parser. Texts below are shortened from development documents."""

from test_structured import DELL, LENOVO

from specsearch.eval.answers import is_correct
from specsearch.schemas import Page
from specsearch.structured import generic
from specsearch.structured.parser import ALL_VENDORS, extract

GOOGLE = """Product Environmental Report Google Nest Cam. Estimated GHG emissions for Nest Cam
(indoor, wired) assuming five years of use:5 65 kg CO2e Recycling 1% Production 15%
Annual energy use estimate8 19 kWh/y 20 kWh/y Transportation 1% Customer Use 83%"""
APPLE = """iPhone 13 mini Environmental Report. Apple is committed. iPhone 13 mini life cycle
61 kg carbon emissions3 85% Production 2% Transport 12% Use <1% End-of-life processing"""


def page(text: str, layout: str = "") -> list[Page]:
    return [Page(doc_id="d", page=1, text=text, layout_text=layout)]


def test_first_parser_still_ignores_new_vendors_by_default():
    assert extract(page(GOOGLE)) == {}
    assert extract(page(DELL)) == extract(page(DELL), ALL_VENDORS)


def test_vendor_rules_for_google_and_apple():
    g = extract(page(GOOGLE), ALL_VENDORS)
    assert g["gwp_total"] == "65 kg CO2e"
    assert g["yearly_tec"] == "20 kWh"  # the dataset records the 230 V column
    assert g["gwp_use_ratio"] == "83%"
    a = extract(page(APPLE), ALL_VENDORS)
    assert a["gwp_total"] == "61 kg carbon emissions"
    assert a["gwp_manufacturing_ratio"] == "85%"
    assert a["gwp_use_ratio"] == "12%"


def test_generic_parser_reads_dell_and_lenovo_without_knowing_the_vendor():
    d = generic.extract(page(DELL))
    assert d["gwp_total"] == "626 kgCO2e"
    assert d["weight"] == "11.06 kg"
    # places keep up to two capitalised words ("United States"); the grader reads "China"
    assert is_correct("assembly_location", d["assembly_location"], "China")
    assert d["yearly_tec"] == "50.9655 kWh"
    assert d["report_date"] == "December, 2018"
    lv = generic.extract(page(LENOVO))
    assert lv["gwp_total"].startswith("343")  # the mean, not the headline figure
    assert lv["weight"] == "kg 4.00"
    assert lv["report_date"] == "2019-12-04"


def test_generic_parser_skips_a_footnote_but_not_another_number():
    assert generic.extract(page("DEVICE Weight1 3340 g"))["weight"] == "3340 g"
    assert "gwp_total" not in generic.extract(page("GHG emissions of Pixel 6: 85 kg CO2e"))


def test_shares_in_either_order():
    assert generic.shares(
        "Recycling 1% Production 15% Transportation 1% Customer Use 83%", False
    ) == {
        "gwp_manufacturing_ratio": "15%",
        "gwp_use_ratio": "83%",
    }
    apple = generic.shares("85% Production 2% Transport 12% Use <1% End-of-life processing", False)
    assert apple == {"gwp_manufacturing_ratio": "85%", "gwp_use_ratio": "12%"}
    # a list that starts with an unrelated share but ends with one is label-first
    lenovo = generic.shares("Packaging 1% Drive 2% Transportation 3% 0% Use 52% EoL 0%", False)
    assert lenovo["gwp_use_ratio"] == "52%"


def test_header_row_is_paired_by_column_only_in_position_sorted_text():
    row = "Production Transportation Customer use Recycling 16% 2% 81% 1%"
    assert generic.shares(row, True) == {"gwp_manufacturing_ratio": "16%", "gwp_use_ratio": "81%"}
    assert generic.shares(row, False) == {}
    shuffled = "Production Transportation Customer use Recycling 1% 81% 2% 16%"
    assert generic.extract(page(shuffled, row))["gwp_use_ratio"] == "81%"


def test_column_rule_does_not_run_on_stored_text_order():
    text = "Product Environmental Report Google Production Transportation Customer use Recycling"
    shuffled = text + " 1% 81% 2% 16%"
    assert "gwp_use_ratio" not in extract(page(shuffled), ALL_VENDORS)
    assert extract(page(shuffled, text + " 16% 2% 81% 1%"), ALL_VENDORS)["gwp_use_ratio"] == "81%"
