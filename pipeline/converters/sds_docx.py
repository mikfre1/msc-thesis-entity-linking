"""Safety data sheet reference documents from DOCX (auxiliary).

Library:      python-docx
Keeps:        body paragraphs and tables in document order, including
              those inside content controls, and text boxes
Drops:        page headers and footers, comments, tracked-change history,
              images
Blocks:       ``heading`` for a paragraph in a heading or title style,
              ``paragraph`` otherwise, one ``table`` per table with merged
              cells emitted once, and one ``paragraph`` per text box marked
              ``locator.textbox``
Limitations:  role is ``auxiliary``. The three files are the R/S-phrase and
              GHS-symbol lists: reference material about safety data sheets,
              not sheets. They are converted and counted, and kept out of the
              main records unless ``include_auxiliary`` is set

Text boxes
----------

``Paragraph.text`` in python-docx reads a paragraph's own runs and never
descends into a drawing, so text inside a text box is invisible to it. A
document laid out in text boxes therefore converts to *nothing* and looks
empty, so the text boxes are collected separately.

Word writes each text box twice -- once in the modern drawing and once in a VML
fallback for old readers -- so identical box text is kept once.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..normalize import linearize_table
from .base import Converter, Part, register

#: Style-name prefixes that make a paragraph a heading, in both languages.
HEADING_STYLES = ("heading", "title", "überschrift", "titel")


class SdsDocx(Converter):
    name = "sds_docx"
    version = "0.2.0"
    library = "python-docx"
    extensions = (".docx",)
    role = "auxiliary"

    def extract(self, path: Path, cfg: Any) -> tuple[list[Part], dict[str, Any]]:
        from docx import Document
        from docx.oxml.ns import qn
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        doc = Document(str(path))
        body = doc.element.body

        parts: list[Part] = []
        n_paragraphs = n_tables = n_table_errors = 0
        table_index = 0

        for i, child in _block_items(body):
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                para = Paragraph(child, doc)
                text = para.text
                if not text.strip():
                    continue
                kind = "heading" if _is_heading(para) else "paragraph"
                parts.append((kind, text, {"body_index": i}))
                n_paragraphs += 1
            elif tag == "tbl":
                try:
                    rows = _table_rows(Table(child, doc))
                except Exception:  # noqa: BLE001 -- a malformed grid loses one table, not the file
                    n_table_errors += 1
                    rows = []
                if rows:
                    parts.append(("table", linearize_table(rows),
                                  {"body_index": i, "table": table_index}))
                    n_tables += 1
                table_index += 1

        boxes: list[str] = []
        for box in body.iter(qn("w:txbxContent")):
            text = "\n".join(
                "".join(t.text or "" for t in p.iter(qn("w:t")))
                for p in box.iter(qn("w:p"))
            ).strip()
            if text and text not in boxes:
                boxes.append(text)
        for bi, text in enumerate(boxes):
            parts.append(("paragraph", text, {"textbox": bi}))

        # Where the document's text lives, as character counts. The first full
        # run left one DOCX empty with no text boxes, so these say which
        # container is holding its text -- or that it has none at all.
        body_chars = sum(len(t.text or "") for t in body.iter(qn("w:t")))
        header_footer_chars = 0
        for section in doc.sections:
            for part in (section.header, section.footer):
                try:
                    if part.is_linked_to_previous:
                        continue
                    header_footer_chars += sum(
                        len(t.text or "") for t in part._element.iter(qn("w:t")))
                except Exception:  # noqa: BLE001 -- diagnostics must not fail a file
                    pass

        meta = {
            "paragraphs": n_paragraphs,
            "tables": n_tables,
            "tables_unreadable": n_table_errors,
            "textboxes": len(boxes),
            "content_controls": sum(1 for _ in body.iter(qn("w:sdt"))),
            "body_text_chars": body_chars,
            "header_footer_chars": header_footer_chars,
            "embedded_objects": sum(1 for _ in body.iter(qn("w:object"))),
            "drawings": sum(1 for _ in body.iter(qn("w:drawing"))),
        }
        return parts, meta


def _block_items(body: Any):
    """Top-level paragraphs and tables in document order, including those
    inside block-level content controls.

    ``<w:sdt>`` wraps content in ``<w:sdtContent>``, and templated documents
    put whole sections inside them. Iterating the body's direct children alone
    walks straight past that text. The locator index is the position of the
    top-level element, so a paragraph inside a control points at its control.
    """
    for i, child in enumerate(body.iterchildren()):
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "sdt":
            for content in child.iterchildren():
                if content.tag.rsplit("}", 1)[-1] == "sdtContent":
                    for _, inner in _block_items(content):
                        yield i, inner
        else:
            yield i, child


def _is_heading(para: Any) -> bool:
    try:
        name = (para.style.name or "") if para.style is not None else ""
    except Exception:  # noqa: BLE001 -- a missing style is not a heading
        return False
    return name.strip().lower().startswith(HEADING_STYLES)


def _table_rows(table: Any) -> list[list[str]]:
    """Rows of cell text, a merged cell once.

    python-docx returns a horizontally merged cell once per grid column it
    spans, so a merged header row would otherwise read "Bedeutung | Bedeutung |
    Bedeutung". The underlying ``<w:tc>`` element is the same object each time.
    """
    rows: list[list[str]] = []
    for row in table.rows:
        seen: list[Any] = []
        cells: list[str] = []
        for cell in row.cells:
            if any(cell._tc is tc for tc in seen):
                continue
            seen.append(cell._tc)
            cells.append(cell.text)
        if any(c.strip() for c in cells):
            rows.append(cells)
    return rows


register(SdsDocx(), folders=["Data Safety Sheets"])
