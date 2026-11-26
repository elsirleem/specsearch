"""Loads ground-truth device rows from the two source datasets."""

from __future__ import annotations

import csv
import hashlib
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from pathlib import Path

from specsearch.schemas import Device

BOAVIZTA_CSV = Path("data/boavizta/boavizta-data-us.csv")
PRIVATE_XLSX = Path("data/private/device-data.xlsx")

_NUMERIC = {
    "gwp_total", "gwp_use_ratio", "yearly_tec", "lifetime", "weight", "screen_size",
    "gwp_manufacturing_ratio",
}  # fmt: skip
_TEXT = {"use_location", "assembly_location", "report_date"}
_XL = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def doc_id_for(url: str) -> str:
    return hashlib.sha256(url.strip().encode()).hexdigest()[:12]


def is_url(value: str) -> bool:
    return value.strip().lower().startswith(("http://", "https://"))


def _boavizta_id(row: dict[str, str]) -> str:
    maker, name = row["manufacturer"].strip(), row["name"].strip()
    url = (row.get("sources") or "").strip()
    return "b-" + hashlib.sha256(f"{maker}\0{name}\0{url}".encode()).hexdigest()[:10]


def boavizta_add_methods(path: Path = BOAVIZTA_CSV) -> dict[str, str]:
    """Device id -> how Boavizta says the row was added (its `add_method` column)."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {
            _boavizta_id(row): (row.get("add_method") or "").strip() or "(blank)"
            for row in csv.DictReader(f)
        }


def load_boavizta(path: Path = BOAVIZTA_CSV) -> list[Device]:
    devices = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            values: dict[str, float | str] = {}
            for key in _NUMERIC:
                raw = (row.get(key) or "").strip()
                if raw:
                    try:
                        values[key] = float(raw)
                    except ValueError:
                        continue
            for key in _TEXT:
                raw = (row.get(key) or "").strip()
                if raw:
                    values[key] = raw
            url = (row.get("sources") or "").strip()
            name = row["name"].strip()
            maker = row["manufacturer"].strip()
            devices.append(
                Device(
                    device_id=_boavizta_id(row),
                    corpus="boavizta",
                    manufacturer=maker,
                    name=name,
                    category=(row.get("subcategory") or "").strip(),
                    urls=[url] if is_url(url) else [],
                    values=values,
                )
            )
    return devices


def _xlsx_rows(path: Path) -> Iterator[dict[str, str]]:
    z = zipfile.ZipFile(path)
    shared: list[str] = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(_XL + "si"):
            shared.append("".join(t.text or "" for t in si.iter(_XL + "t")))
    sheet = sorted(n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml", n))[0]
    for r in ET.fromstring(z.read(sheet)).iter(_XL + "row"):
        out: dict[str, str] = {}
        for c in r.iter(_XL + "c"):
            m = re.match(r"[A-Z]+", c.get("r") or "")
            v = c.find(_XL + "v")
            if m is None or v is None or v.text is None:
                continue
            out[m.group()] = shared[int(v.text)] if c.get("t") == "s" else v.text
        yield out


def load_private(path: Path = PRIVATE_XLSX) -> list[Device]:
    """The private device export. Not in git."""
    rows = list(_xlsx_rows(path))
    header = {col: name.strip() for col, name in rows[0].items()}
    wanted = {
        "Total emissions (kg)": "gwp_total",
        "% of usage from the total": "gwp_use_ratio",
        "Product lifetime (years)": "lifetime",
        "Device weight (kg)": "weight",
        "Screen size (inches)": "screen_size",
    }
    devices = []
    for r in rows[1:]:
        named = {header[c]: v.strip() for c, v in r.items() if c in header and v.strip()}
        if "Model" not in named:
            continue
        values: dict[str, float | str] = {}
        for src, dst in wanted.items():
            try:
                values[dst] = float(named[src])
            except (KeyError, ValueError):
                continue
        urls = [
            named[k]
            for k in ("Link to Emissions page", "Link to specification page")
            if is_url(named.get(k, ""))
        ]
        devices.append(
            Device(
                device_id="s-" + hashlib.sha256(named["Model"].encode()).hexdigest()[:10],
                corpus="private",
                manufacturer=named.get("Brand", ""),
                name=named["Model"],
                category=named.get("Device type", ""),
                urls=list(dict.fromkeys(urls)),
                values=values,
            )
        )
    return devices
