"""Answer comparison: are two written values the same answer?

"65 W", "65W" and "0.065 kW" are one answer; "Dec 2018" and "December, 2018" are one answer.
Everything is converted to a canonical unit per kind, then compared with a small tolerance.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from specsearch.fields import FIELDS, Kind

REL_TOL = 0.005

_UNITS: dict[Kind, dict[str, float]] = {
    "mass": {"kg": 1.0, "kgs": 1.0, "kilogram": 1.0, "kilograms": 1.0, "g": 0.001, "grams": 0.001,
             "lb": 0.45359237, "lbs": 0.45359237, "pounds": 0.45359237},
    "energy": {"kwh": 1.0, "wh": 0.001, "mwh": 1000.0, "kwh/year": 1.0, "kwh/yr": 1.0},
    "time": {"year": 1.0, "years": 1.0, "yr": 1.0, "yrs": 1.0, "months": 1 / 12, "month": 1 / 12},
    "length": {"inch": 1.0, "inches": 1.0, "in": 1.0, '"': 1.0, "”": 1.0, "″": 1.0,
               "''": 1.0, "-inch": 1.0, "cm": 1 / 2.54, "mm": 1 / 25.4},
    "emission": {"kgco2e": 1.0, "kgco2eq": 1.0, "kgco2": 1.0, "kgco2-eq": 1.0,
                 "kgcarbonemissions": 1.0,
                 "tco2e": 1000.0, "kg": 1.0},
    "ratio": {"%": 0.01, "percent": 0.01},
}  # fmt: skip

_NUM = r"(?<![\w.,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)"
_UNIT_RE: dict[Kind, re.Pattern[str]] = {
    "mass": re.compile(_NUM + r"\s*(kgs?|kilograms?|grams|g|lbs?|pounds)\b(?!\s*co)", re.I),
    "energy": re.compile(_NUM + r"\s*(kwh|mwh|wh)\b", re.I),
    "time": re.compile(_NUM + r"\s*[- ]?\s*(years?|yrs?|months?)\b", re.I),
    "length": re.compile(_NUM + r"\s*(-inch|inches|inch|in\b|\"|”|″|''|cm\b|mm\b)", re.I),
    "emission": re.compile(
        _NUM + r"\s*(kg\s*(?:of\s*)?co\s*2\s*-?\s*e?q?|kg\s*carbon\s*emissions|t\s*co2e|kg)", re.I
    ),
    "ratio": re.compile(_NUM + r"\s*(%|percent)", re.I),
}

# Lenovo tables put the unit in its own column, so a row reads "Product Weight kg 4.00"
# chunk text may separate the cells ("kg | Input: 4.00"), so separators are allowed between
_SEP = r"(?:[\s|:]+(?:input|mean|unit))*[\s|:]+"
_UNIT_FIRST_UNITS: dict[Kind, str] = {
    "mass": "kg",
    "energy": "kwh",
    "time": "years?",
    "length": "inches|inch",
}
_UNIT_FIRST_RE: dict[Kind, re.Pattern[str]] = {
    kind: re.compile(rf"\b({units}){_SEP}(\d+(?:\.\d+)?)(?![\w.])", re.I)
    for kind, units in _UNIT_FIRST_UNITS.items()
}
_WORDS = {
    w: i
    for i, w in enumerate(
        ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"], start=1
    )
}
_WORD_YEARS_RE = re.compile(r"\b(" + "|".join(_WORDS) + r")[- ]years?\b", re.I)
_BARE_RE = re.compile(r"^\W*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)\W*$")

_PLACES: dict[str, list[str]] = {
    "EU": ["eu", "europe", "european union"],
    "US": ["us", "u.s.", "usa", "united states", "north america"],
    "CN": ["china", "cn"],
    "WW": ["worldwide", "world", "global", "ww"],
    "DE": ["germany", "de"],
    "ASIA": ["asia"],
}
_MONTHS = {
    m: i
    for i, names in enumerate(
        [
            "jan january",
            "feb february",
            "mar march",
            "apr april",
            "may",
            "jun june",
            "jul july",
            "aug august",
            "sep sept september",
            "oct october",
            "nov november",
            "dec december",
        ],
        start=1,
    )  # fmt: skip
    for m in names.split()
}
_DATE_RE = re.compile(
    r"\b("
    + "|".join(sorted(_MONTHS, key=len, reverse=True))
    + r")\b\.?,?\s*(?:\d{1,2}(?:st|nd|rd|th)?,?\s+)?((?:19|20)\d{2})\b",
    re.I,
)
_ISO_RE = re.compile(r"\b((?:19|20)\d{2})[-/.](\d{1,2})(?:[-/.]\d{1,2})?\b")
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")


def _to_float(raw: str) -> float:
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", raw):
        return float(raw.replace(",", ""))
    return float(raw.replace(",", "."))


def canonical_place(text: str) -> str | None:
    t = text.strip().lower()
    for code, names in _PLACES.items():
        if t == code.lower() or t in names:
            return code
    return None


def find_values(
    kind: Kind, text: str, unit_first: bool = False
) -> Iterator[tuple[float | str, int, int]]:
    """Every value of `kind` in `text`, in canonical units, with its character span."""
    if kind == "place":
        for code, names in _PLACES.items():
            for name in names:
                # two-letter codes must be uppercase in the text, or "us"/"de" match prose
                flags = 0 if len(name) <= 2 else re.I
                pat = re.escape(name.upper() if len(name) <= 2 else name)
                for m in re.finditer(rf"(?<!\w){pat}(?!\w)", text, flags):
                    yield code, m.start(), m.end()
        return
    if kind == "date":
        for m in _DATE_RE.finditer(text):
            yield f"{int(m.group(2)):04d}-{_MONTHS[m.group(1).lower()]:02d}", m.start(), m.end()
        for m in _ISO_RE.finditer(text):
            yield f"{m.group(1)}-{int(m.group(2)):02d}", m.start(), m.end()
        for m in _YEAR_RE.finditer(text):
            yield m.group(1), m.start(), m.end()
        return
    for m in _UNIT_RE[kind].finditer(text):
        unit = re.sub(r"\s+", "", m.group(2).lower())
        scale = _UNITS[kind].get(unit)
        if scale is None and kind == "emission":
            scale = 1000.0 if unit.startswith("t") else 1.0
        if scale is not None:
            yield _to_float(m.group(1)) * scale, m.start(), m.end()
    if kind == "time":
        for m in _WORD_YEARS_RE.finditer(text):
            yield float(_WORDS[m.group(1).lower()]), m.start(), m.end()
    if unit_first and kind in _UNIT_FIRST_RE:
        for m in _UNIT_FIRST_RE[kind].finditer(text):
            yield _to_float(m.group(2)) * _UNITS[kind][m.group(1).lower()], m.start(), m.end()


def canonical_gold(field: str, gold: float | str) -> float | str | None:
    """Gold value in the same canonical form `find_values` yields. None if not comparable."""
    kind = FIELDS[field].kind
    if kind == "place":
        return canonical_place(str(gold))
    if kind == "date":
        found = [v for v, _, _ in find_values("date", str(gold))]
        return found[0] if found else None
    return float(gold)


def same_value(kind: Kind, a: float | str, b: float | str) -> bool:
    if kind == "date":
        x, y = str(a), str(b)
        return x == y or (len(y) == 4 and x[:4] == y)  # a year-only gold accepts any month
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    if kind == "ratio":
        return abs(a - b) <= 0.0051  # documents round shares to a whole percent
    return abs(a - b) <= max(REL_TOL * abs(b), 1e-9)


def answer_values(field: str, answer_text: str) -> list[float | str]:
    """Every value of the field's kind in an answer, in canonical units, as the grader reads it."""
    kind = FIELDS[field].kind
    # "463 kg +/- 92 kg" gives one answer and its uncertainty, not two answers
    cleaned = re.sub(
        r"(?:\+/-|\+-|\u00b1)\s*\d+(?:[.,]\d+)?\s*(?:kg\s*(?:of\s*)?co\s*2\s*e?q?|kg)?",
        "",
        answer_text,
        flags=re.I,
    )
    values = [v for v, _, _ in find_values(kind, cleaned, unit_first=True)]
    if kind == "date":
        months = [v for v in values if len(str(v)) == 7]
        values = months or values
    if not values and kind not in ("place", "date"):
        # a table cell often holds the number alone; read it in the field's own unit
        bare = _BARE_RE.match(cleaned.strip())
        if bare is not None:
            values = [_to_float(bare.group(1))]
    return values


def is_correct(field: str, answer_text: str, gold: float | str) -> bool:
    """Does the answer contain exactly one distinct value, and is it the right one?"""
    want = canonical_gold(field, gold)
    if want is None:
        raise ValueError(f"gold {gold!r} for {field} has no canonical form")
    values = answer_values(field, answer_text)
    return bool(values) and all(same_value(FIELDS[field].kind, v, want) for v in values)


def evidence_spans(field: str, text: str, gold: float | str) -> list[tuple[int, int]]:
    """Spans where the gold value appears with one of the field's labels nearby."""
    spec = FIELDS[field]
    want = canonical_gold(field, gold)
    if want is None:
        return []
    low = text.lower()
    spans = []
    for value, start, end in find_values(spec.kind, text, unit_first=True):
        if not same_value(spec.kind, value, want):
            continue
        around = low[max(0, start - spec.window) : end + spec.window]
        if any(label in around for label in spec.labels):
            spans.append((start, end))
    return spans
