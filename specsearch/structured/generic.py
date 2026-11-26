"""A vendor-independent parser: one set of label-and-value patterns, with no vendor detection.

Written by reading development documents of every vendor (docs/test-plan.md, addendum). Its
labels are its own and are not imported from `specsearch/fields.py`, which the grader uses to
locate evidence, so the system under test and the grader do not share a pattern.

Each field has patterns in priority order. The first pattern that matches anywhere in the
document wins; stored text order is tried before position-sorted text.
"""

from __future__ import annotations

import re

from specsearch.schemas import Page

_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_WORD_NUM = r"one|two|three|four|five|six|seven|eight|nine|ten"
_MONTH = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_VALUE = {
    "emission": rf"(?i:(?:{_NUM})\s*(?:kg|t)\s*(?:of\s+)?"
    r"(?:CO\s*2\s*(?:-?\s*e(?:q(?:uivalent)?)?\b)?|carbon emissions))",
    "mass": rf"(?i:(?:{_NUM})\s*(?:kg|g|lbs?)\b(?!\s*(?:of\s+)?CO))",
    "length": rf"(?i:(?:{_NUM})\s*(?:inches|inch|-inch|in\b|\"|”|″|cm\b|mm\b))",
    "time": rf"(?i:(?:{_NUM}|{_WORD_NUM})\s*[- ]?\s*years?\b)",
    "energy": rf"(?i:(?:{_NUM})\s*kWh)",
    "date": rf"(?i:(?:{_MONTH})\.?,?\s+(?:\d{{1,2}}(?:st|nd|rd|th)?,?\s+)?(?:19|20)\d{{2}}"
    r"|(?:19|20)\d{2}[-/.]\d{1,2}[-/.]\d{1,2})",
    "place": r"[A-Z][A-Za-z]+(?: [A-Z][a-z]+)?",
}
_UNIT_FIRST = {"mass": "kg", "length": "inch(?:es)?", "time": "years?", "energy": "kwh"}
# Table cells that sit between a label and its value: "Weight | kg | Input: 4.00"
_FILL = r"(?i:(?:\s*(?:\||:|no unit|unit|input|mean))*)\s*"
# Between a label and its value: no digits, except a footnote stuck to a word ("Weight1 3340 g")
_GAP = r"(?:[^\d]|(?<=[A-Za-z:)])\d{1,2}(?![\d.,]))"


def _after(label: str, kind: str, gap: int) -> str:
    return rf"(?i:{label}){_GAP}{{0,{gap}}}?({_VALUE[kind]})"


def _before(kind: str, label: str, gap: int) -> str:
    return rf"({_VALUE[kind]}){_GAP}{{0,{gap}}}?(?i:{label})"


def _unit_first(label: str, kind: str) -> str:
    return rf"(?i:{label}){_FILL}((?i:{_UNIT_FIRST[kind]}){_FILL}(?:{_NUM}))(?![\d.])"


def _cell(label: str, kind: str) -> str:
    return rf"(?i:{label}){_FILL}(?:in\s+)?({_VALUE[kind]})"


PATTERNS: dict[str, list[str]] = {
    "gwp_total": [
        _after(r"has a mean of|mean value of", "emission", 10),
        _after(
            r"total (?:product )?(?:carbon )?footprint|total (?:ghg|greenhouse gas) emissions"
            r"|total gwp\b",
            "emission",
            80,
        ),
        _after(
            r"carbon footprint|greenhouse gas emissions|ghg emissions|life ?cycle", "emission", 80
        ),
        _before("emission", r"total greenhouse gas|total (?:ghg )?emissions|total carbon", 5),
        _after(r"estimated (?:to be|at)", "emission", 5),
    ],
    "weight": [
        _after(r"product weight|device weight|net weight|weight of the product", "mass", 40),
        _unit_first(r"product weight|weight", "mass"),
        _after(r"\bweight", "mass", 30),
    ],
    "screen_size": [
        _after(r"screen size|display size|screen diagonal|display diagonal", "length", 30),
        _unit_first(r"screen size|display size", "length"),
        _after(r"\b(?:screen|display)\b", "length", 20),
    ],
    "lifetime": [
        _after(
            r"product lifetime|lifetime|life time|service life|lifespan|use period|period of use",
            "time",
            30,
        ),
        _unit_first(r"product lifetime|lifetime", "time"),
        _before("time", r"of (?:product )?use|life ?cycle|scenario", 3),
    ],
    "yearly_tec": [
        _after(
            r"yearly tec|\btec\b|typical energy consumption|annual energy (?:use|consumption)"
            r"|yearly energy|energy demand|energy consumption per year",
            "energy",
            40,
        ),
    ],
    "use_location": [
        _cell(r"use location|location of use|use region|use country", "place"),
    ],
    "assembly_location": [
        _cell(
            r"assembly location|final assembly location|assembly site|assembled in"
            r"|manufacturing location",
            "place",
        ),
    ],
    "report_date": [
        _cell(
            r"report produced|issue date|date of issue|report date|date of publication"
            r"|publication date|published(?: on)?",
            "date",
        ),
    ],
}

_PHASES = {
    "use": r"customer use|product use|use phase|use stage|usage|\buse\b",
    "manufacturing": r"production|manufacturing|manufacture",
    "other": r"transport(?:ation)?|logistics|distribution|shipping|recycling"
    r"|end[- ]of[- ]life(?: processing)?|\beol\b|disposal",
}
_SHARE_TOKEN = re.compile(
    "|".join(rf"(?P<{k}>{v})" for k, v in _PHASES.items()) + rf"|(?P<pct><?\s*(?:{_NUM})\s*%)",
    re.I,
)
_RUN_GAP = 30
"""Tokens further apart than this many characters belong to different lists."""


def shares(text: str, positional: bool) -> dict[str, str]:
    """Read lists of life-cycle phases and their shares, in either order.

    In `positional` (position-sorted) text, a header row of labels followed by as many shares
    is paired by column ("Production Transportation Customer use Recycling 81% 4% 14% 1%");
    stored text order can shuffle those shares, so it is never paired by column. Otherwise a
    list that starts with a
    share and ends with a label pairs each share with the label after it ("85% Production 2%
    Transport"); any other list pairs each label with the share after it ("Production 15%
    Transportation 1%"). Lists need two labels and two shares; the first list wins.
    """
    tokens = [(m.start(), m.end(), m.lastgroup, m.group()) for m in _SHARE_TOKEN.finditer(text)]
    runs: list[list[tuple[int, int, str | None, str]]] = []
    for t in tokens:
        if runs and t[0] - runs[-1][-1][1] <= _RUN_GAP:
            runs[-1].append(t)
        else:
            runs.append([t])
    out: dict[str, str] = {}
    for run in runs:
        kinds = [k for _, _, k, _ in run]
        if kinds.count("pct") < 2 or len(kinds) - kinds.count("pct") < 2:
            continue
        found: dict[str, str] = {}
        n_labels = next((i for i, k in enumerate(kinds) if k == "pct"), len(kinds))
        if positional and n_labels >= 2 and kinds[n_labels : 2 * n_labels] == ["pct"] * n_labels:
            for i in range(n_labels):
                found.setdefault(str(kinds[i]), run[n_labels + i][3].strip())
        else:
            # the share sits right before its label, or right after it
            j = -1 if kinds[0] == "pct" and kinds[-1] != "pct" else 1
            for i, kind in enumerate(kinds):
                if kind in (None, "pct") or not 0 <= i + j < len(run) or kinds[i + j] != "pct":
                    continue
                found.setdefault(kind, run[i + j][3].strip())
        for phase, field in (
            ("use", "gwp_use_ratio"),
            ("manufacturing", "gwp_manufacturing_ratio"),
        ):
            if phase in found:
                out.setdefault(field, found[phase])
    return out


def pattern_count() -> int:
    return sum(len(p) for p in PATTERNS.values()) + 1  # the phase-list reader counts as one


def extract(pages: list[Page]) -> dict[str, str]:
    """Field -> text as written, for any vendor."""
    texts = [
        re.sub(r"\s+", " ", " ".join(p.text for p in pages)),
        re.sub(r"\s+", " ", " ".join(p.layout_text for p in pages)),
    ]
    out: dict[str, str] = {}
    for field, patterns in PATTERNS.items():
        for pattern in patterns:
            m = next((m for t in texts if (m := re.search(pattern, t))), None)
            if m:
                out[field] = m.group(1).strip()
                break
    for t, positional in zip(texts, (False, True), strict=True):
        for field, value in shares(t, positional).items():
            out.setdefault(field, value)
    return out
