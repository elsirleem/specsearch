"""Path A: a per-vendor parser that writes records to SQLite, queried with SQL.

Rules were written by reading development-split documents only. The first parser scored (system
A) had rules for Dell and Lenovo; `ORIGINAL_VENDORS` keeps that run reproducible. Rules for
Google, Apple, Microsoft and Fairphone were added afterwards (system A-vendor, see
docs/test-plan.md, addendum). Asus and Seagate have no development documents, so no rules.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from specsearch.schemas import Page

Rule = str | tuple[str, ...]
"""One pattern, or several tried in order. The value is the first non-empty group."""

LAYOUT = "(?#layout)"
"""A regex comment marking a pattern that reads columns, so it only runs on position-sorted
text: stored text order can shuffle the cells of a row."""

VENDOR_RULES: dict[str, dict[str, Rule]] = {
    "dell": {
        "gwp_total": r"estimated carbon footprint:\s*([\d.,]+\s*kg\s*CO2e)",
        "report_date": r"Report produced\s+([A-Za-z]+,?\s+\d{4})",
        "weight": r"Product Weight\s+([\d.]+\s*kg)",
        "screen_size": r"Screen Size\s+([\d.]+\s*[”\"])",
        "lifetime": r"Product Lifetime\s+([\d.]+\s*years?)",
        "assembly_location": r"Assembly\s+Location\s+([A-Z][A-Za-z]+)",
        "use_location": r"Use Location\s+([A-Z][A-Za-z]+)",
        "yearly_tec": r"Energy Demand\s+\(Yearly TEC\)\s+([\d.]+\s*kWh)",
        "gwp_use_ratio": r"\bUse\s+([\d.]+\s*%)",
        "gwp_manufacturing_ratio": r"\bManufacturing\s+([\d.]+\s*%)",
    },
    "lenovo": {
        "gwp_total": r"has a mean of\s+([\d.,]+\s*kg\s*of\s*CO2e)",
        "report_date": r"Issue Date\s+(\d{4}[-/.]\d{1,2}[-/.]\d{1,2})",
        "weight": r"Product Weight\s+kg\s+(?:Input\s+)?([\d.]+)",
        "screen_size": r"Screen Size\s+inches\s+(?:Input\s+)?([\d.]+)",
        "lifetime": r"Product Lifetime\s+years\s+(?:Input\s+)?([\d.]+)",
        "assembly_location": r"Assembly Location\s+no unit\s+(?:Input\s+)?([A-Za-z]+)",
        "use_location": r"Use Location\s+no unit\s+(?:Input\s+)?([A-Za-z]+)",
    },
    "google": {
        # "Total GHG emissions over four-year life cycle: 15.9 kg CO2e", or
        # "Estimated GHG emissions for Nest Cam ... assuming five years of use:5 65 kg CO2e"
        "gwp_total": r"(?i)(?:Total|Estimated) GHG emissions[^:]{0,90}:\d{0,2}\s*"
        r"([\d.,]+\s*kg\s*CO2\s*e)",
        "lifetime": r"(?i)(?:over|assuming)\s+(\w+[- ]years?)",
        # two columns, 115 V then 230 V; the dataset records the second
        "yearly_tec": r"Annual energy use estimate\d{0,2}\s*[\d.]+\s*kWh(?:/y)?\s*([\d.]+\s*kWh)",
        # either "Production 15% ... Customer use 83%", or a header row then a row of shares:
        # "Production Transportation Customer use Recycling 16% 2% 81% 1%"
        "gwp_use_ratio": (
            r"(?i)Customer use\s+([\d.]+\s*%)",
            LAYOUT + r"Production \w+ Customer use Recycling [\d.]+% [\d.]+% ([\d.]+%)",
        ),
        "gwp_manufacturing_ratio": (
            r"Production\s+([\d.]+\s*%)",
            LAYOUT + r"Production \w+ Customer use Recycling ([\d.]+%)",
        ),
    },
    "apple": {
        "gwp_total": (
            r"Total product footprint\s+([\d.,]+\s*kg\s*CO2e)",
            r"life cycle\s+([\d.,]+\s*kg carbon emissions)",
            r"([\d.,]+\s*kg\s*CO2e)\s*Total greenhouse gas emissions",
        ),
        # Bulleted lists put the label first ("• Production 78%"); charts put the share first
        # ("85% Production", "42% ⦁ Production").
        "gwp_manufacturing_ratio": (
            r"•\s*Production\s+([\d.]+%)",
            r"([\d.]+%)\s*⦁?\s*Production",
        ),
        "gwp_use_ratio": (
            r"•\s*Product use\s+([\d.]+%)",
            r"([\d.]+%)\s*⦁?\s*(?:Customer use|Use)\b",
        ),
        "screen_size": r"(\d+(?:\.\d+)?-inch)\s+(?:MacBook|iMac|iPad)",
    },
    "microsoft": {
        "gwp_total": r"Greenhouse gas emissions\s+([\d.,]+\s*kg\s*CO2-equivalent)",
        "weight": r"DEVICE\s+Weight\d?\s+([\d.,]+\s*k?g)",
        "lifetime": r"(\w+ years) of product use",
        "gwp_manufacturing_ratio": r"Manufacturing \(([\d.]+%)\)",
        "gwp_use_ratio": r"Product use \(([\d.]+%)\)",
    },
    "fairphone": {
        "gwp_total": r"total GWP for the .{0,40}? is estimated to be\s+([\d.,]+\s*kg\s*CO2e)",
        "lifetime": r"\((\d+-year) scenario\)",
        "assembly_location": r"final assembly process is based on .{0,60}? in ([A-Z][a-z]+)",
    },
}
ORIGINAL_VENDORS = ("dell", "lenovo")
ALL_VENDORS = tuple(VENDOR_RULES)


def detect_vendor(text: str) -> str | None:
    low = text.lower()
    if "lenovo product carbon footprint" in low:
        return "lenovo"
    if "dell uses paia" in low or "dell" in low[:200]:
        return "dell"
    if "fairphone" in low:
        return "fairphone"
    if "ecoprofile" in low and "microsoft" in low:
        return "microsoft"
    if "product environmental report" in low and "google" in low:
        return "google"
    if "environmental report" in low and "apple" in low:
        return "apple"
    return None


def pattern_count(vendor: str) -> int:
    return sum(1 if isinstance(r, str) else len(r) for r in VENDOR_RULES[vendor].values())


def extract(pages: list[Page], vendors: tuple[str, ...] = ORIGINAL_VENDORS) -> dict[str, str]:
    """Field -> text as written. Empty when the vendor is unknown or not in `vendors`.

    Dell and Lenovo rules read the stored text order only, as when they were first scored.
    Later vendors fall back to position-sorted text when the stored order finds nothing.
    """
    text = re.sub(r"\s+", " ", " ".join(p.text for p in pages))
    vendor = detect_vendor(text)
    if vendor is None or vendor not in vendors:
        return {}
    texts = [(text, False)]
    if vendor not in ORIGINAL_VENDORS:
        texts.append((re.sub(r"\s+", " ", " ".join(p.layout_text for p in pages)), True))
    out = {}
    for field, rule in VENDOR_RULES[vendor].items():
        found = _first(rule, texts)
        if found:
            out[field] = found
    return out


def _first(rule: Rule, texts: list[tuple[str, bool]]) -> str | None:
    for t, positional in texts:
        for pattern in (rule,) if isinstance(rule, str) else rule:
            if pattern.startswith(LAYOUT) and not positional:
                continue
            m = re.search(pattern, t)
            if m:
                return next((g for g in m.groups() if g), "").strip()
    return None


class RecordStore:
    def __init__(self, path: Path | str = ":memory:") -> None:
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS record (doc_id TEXT, field TEXT, value TEXT, "
            "PRIMARY KEY (doc_id, field))"
        )

    def add(self, doc_id: str, values: dict[str, str]) -> None:
        self._db.executemany(
            "INSERT OR REPLACE INTO record VALUES (?, ?, ?)",
            [(doc_id, f, v) for f, v in values.items()],
        )
        self._db.commit()

    def lookup(self, doc_id: str, field: str) -> str | None:
        row = self._db.execute(
            "SELECT value FROM record WHERE doc_id = ? AND field = ?", (doc_id, field)
        ).fetchone()
        return row[0] if row else None
