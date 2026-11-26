"""PDF -> pages of text and tables. One JSON file per document, so parsing runs once."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf

from specsearch.ingest.fetch import RAW_DIR
from specsearch.schemas import Page

PARSED_DIR = Path("data/parsed")


def _cell_text(words: list[tuple], bbox: tuple[float, float, float, float] | None) -> str:
    """Join the words whose centre lies in the cell.

    Table.extract() rebuilds text per character and drops decimal points out of place
    ("4.00" becomes "4 00 ."), so cell text is rebuilt from whole words instead.
    """
    if bbox is None:
        return ""
    x0, y0, x1, y1 = bbox
    inside = [w for w in words if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1]
    inside.sort(key=lambda w: (round(w[1]), w[0]))
    return " ".join(w[4] for w in inside)


def parse_pdf(doc_id: str, body: bytes) -> list[Page]:
    pages = []
    with pymupdf.open(stream=body, filetype="pdf") as doc:
        for i, pg in enumerate(doc, start=1):
            words = pg.get_text("words")
            tables: list[list[list[str]]] = []
            try:
                for t in pg.find_tables().tables:
                    rows = [[_cell_text(words, c) for c in r.cells] for r in t.rows]
                    rows = [r for r in rows if any(r)]
                    if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
                        tables.append(rows)
            except Exception:  # table detection is best effort; the text layer is authoritative
                tables = []
            pages.append(
                Page(
                    doc_id=doc_id,
                    page=i,
                    text=pg.get_text(),
                    layout_text=pg.get_text(sort=True),
                    tables=tables,
                )
            )
    return pages


def load_pages(doc_id: str) -> list[Page]:
    """Parsed pages for a fetched PDF; [] when it is missing, unreadable, or not a PDF."""
    out = PARSED_DIR / f"{doc_id}.json"
    if out.exists():
        return [Page(**p) for p in json.loads(out.read_text())]
    raw = RAW_DIR / doc_id / "doc"
    if not raw.exists():
        return []
    body = raw.read_bytes()
    pages: list[Page] = []
    if body[:5] == b"%PDF-":
        try:
            pages = parse_pdf(doc_id, body)
        except Exception:
            pages = []
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([p.model_dump() for p in pages]))
    return pages
