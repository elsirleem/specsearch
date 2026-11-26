"""Chunking strategies. Each maps a document's pages to chunks; nothing else varies."""

from __future__ import annotations

import re
from collections.abc import Callable

from specsearch.schemas import Chunk, Page

WINDOW = 800
OVERLAP = 150


def _squeeze(text: str) -> str:
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", text)).strip()


def _windows(text: str) -> list[str]:
    text = _squeeze(text)
    out, start = [], 0
    while start < len(text):
        end = min(start + WINDOW, len(text))
        if end < len(text):
            cut = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            end = cut if cut > start + WINDOW // 2 else end
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(text):
            break
        start = max(end - OVERLAP, start + 1)
    return out


def _blocks(text: str) -> list[str]:
    """Merge blank-line separated blocks up to the window size, never splitting a small block."""
    out: list[str] = []
    for block in re.split(r"\n\s*\n", _squeeze(text)):
        for piece in _windows(block) if len(block) > WINDOW else [block.strip()]:
            if piece and out and len(out[-1]) + len(piece) + 1 <= WINDOW:
                out[-1] += "\n" + piece
            elif piece:
                out.append(piece)
    return out


def _header_of(table: list[list[str]]) -> int | None:
    """Index of a header row: at least two filled cells, none containing a digit."""
    for i, row in enumerate(table[:3]):
        filled = [c for c in row if c]
        if len(filled) >= 2 and not any(ch.isdigit() for c in filled for ch in c):
            if i + 1 < len(table) and len(filled) >= 3:
                return i
    return None


def _table_text(table: list[list[str]]) -> str:
    return "\n".join(" | ".join(c for c in row if c) for row in table)


def _row_texts(table: list[list[str]]) -> list[str]:
    h = _header_of(table)
    out = []
    for i, row in enumerate(table):
        if i == h or not any(row):
            continue
        if h is not None and i > h:
            head = table[h]
            parts = [
                f"{head[j]}: {c}" if j < len(head) and head[j] else c
                for j, c in enumerate(row)
                if c
            ]
            out.append(" | ".join(parts))
        else:  # no header: treat the row as label/value pairs
            cells = [c for c in row if c]
            out.append(
                " | ".join(
                    f"{cells[j]}: {cells[j + 1]}" if j + 1 < len(cells) else cells[j]
                    for j in range(0, len(cells), 2)
                )
            )
    return out


def _fixed(p: Page) -> list[str]:
    return _windows(p.text)


def _fixed_layout(p: Page) -> list[str]:
    return _windows(p.layout_text)


def _layout(p: Page) -> list[str]:
    return _blocks(p.layout_text)


def _table_unit(p: Page) -> list[str]:
    return _windows(p.text) + [t for t in map(_table_text, p.tables) if t]


def _row_header(p: Page) -> list[str]:
    return _windows(p.text) + [r for t in p.tables for r in _row_texts(t) if r]


STRATEGIES: dict[str, Callable[[Page], list[str]]] = {
    "fixed": _fixed,
    "fixed_layout": _fixed_layout,
    "layout": _layout,
    "table_unit": _table_unit,
    "row_header": _row_header,
}


def doc_title(pages: list[Page]) -> str:
    """First text on the first page. Uses only the document, never the question or the answer."""
    return " ".join(pages[0].layout_text.split())[:120] if pages else ""


def chunk_document(strategy: str, pages: list[Page], titled: bool = False) -> list[Chunk]:
    title = doc_title(pages) if titled else ""
    out = []
    for p in pages:
        for i, text in enumerate(STRATEGIES[strategy](p)):
            out.append(
                Chunk(
                    chunk_id=f"{p.doc_id}:{p.page}:{i}",
                    doc_id=p.doc_id,
                    page=p.page,
                    text=f"{title}\n{text}" if title else text,
                    body=text,
                )
            )
    return out
