"""Publication full text from PDF.

Library:      PyMuPDF
Keeps:        text blocks in reading order, column-aware, grouped into paragraphs
Drops:        running headers and footers, images and any text in them (no
              OCR). Reference lists are KEPT by default and marked with
              ``locator.after_references``; ``imm.drop_references`` cuts them
              out instead
Blocks:       one ``paragraph`` per PDF text block, in column-aware reading
              order. No heading detection: a PDF carries font size, not
              structure, and guessing headings from it would invent a document
              outline that is not in the file
Limitations:  column detection is a heuristic on block geometry; a page with
              three columns or a complex figure layout degrades to
              top-to-bottom order and is counted in ``meta.pages_single_column``.
              The references cut finds where a reference list *starts*, not
              where it ends, so a document with per-chapter bibliographies
              keeps its middle ones

The column problem
------------------

``get_text("blocks", sort=True)`` sorts by vertical then horizontal position.
On a single-column page that is reading order. On a two-column publication it
is not: the left and right columns interleave band by band, so the output
alternates between two unrelated sentences for the length of the page. This is
the same failure the slide converter avoids, and it matters more here because
publications are where the full-text entities live.

So each page is split at its gutter. Blocks that span the gutter -- a title, a
wide figure, a full-width table -- act as separators: everything above them is
flushed column by column before they are emitted. That handles the normal shape
of a paper, which is a full-width title, then columns, then possibly a
full-width figure, then more columns.

A page with no clear gutter is read top-to-bottom, which is correct for a
single-column page and is the honest degradation for a layout too complex to
resolve.

Running headers and footers
---------------------------

A journal stamps its name, the article title and a page number onto every page.
Left in, they appear hundreds of times in the text, they break sentences across
the page boundary, and they hand the recogniser the same phrase over and over.

They are found by frequency, not by position alone: a line that appears near
the top or bottom margin on at least half the pages is furniture. Page numbers
are caught by normalizing digits before comparing, so "Seite 3" and "Seite 4"
count as the same line.

That first pass only looks at small margin blocks, so it misses a footer that
PyMuPDF merged into a larger block, such as a safety data sheet with "Seite n
von m" in every section. A second pass (``pdf.edge_furniture``) works on
single lines and their own position:
a line in one of the two outermost rows of text, within the outer 8% of the
page, recurring on at least half the pages.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from .base import Converter, Part, register

#: A references heading. Short line, at the start of a block, in either
#: language. Anchored and length-limited so a sentence that merely mentions the
#: word ("as discussed in the references section") does not truncate a paper.
REFERENCE_HEADINGS = re.compile(
    r"^\s*(?:\d+\.?\s*)?"
    r"(references?|literature\s+cited|bibliography"
    r"|literatur(?:verzeichnis)?|quellen(?:verzeichnis)?|referenzen)"
    r"\s*:?\s*$",
    re.IGNORECASE,
)

#: Digits collapse before a line is compared across pages, so a page number
#: does not make every footer look unique.
_DIGITS = re.compile(r"\d+")

#: Fraction of page height treated as the header or footer margin.
MARGIN_FRACTION = 0.12

#: A line must appear on at least this share of pages to count as furniture.
REPEAT_FRACTION = 0.5

#: Below this many pages, frequency means nothing and nothing is stripped.
MIN_PAGES_FOR_REPEAT = 4

#: A references heading is only believed if it falls at least this far into the
#: document. Overridable as ``imm.references_min_fraction``.
#:
#: ``refs_page`` is set once and never reset, so without a floor a document
#: with per-chapter bibliographies, such as a dissertation, would be truncated
#: at chapter one's. In an ordinary paper the references come near the end, so
#: a floor of 0.5 leaves its cut untouched.
#:
#: When no heading clears the floor, nothing is cut. That keeps a reference
#: list in the text, which costs some author surnames that a recogniser may
#: read as organisms -- a real cost, and a much smaller one than losing most of
#: a dissertation.
DEFAULT_REFERENCES_MIN_FRACTION = 0.5

#: A block may be furniture only if it is this small. This is the guard that
#: stops the whole mechanism from eating body text.
#:
#: Without it, a paragraph that begins inside the top margin is a candidate,
#: and every one of its wrapped lines is compared across pages -- so any
#: repetition strips real prose. The fixture caught exactly that: its body text
#: starts at y=70 on a 842pt page, inside the 12% margin, and the first
#: paragraph of both columns vanished.
#:
#: A running head is one or two short lines: a journal name, an author list, a
#: page number. A body paragraph is six wrapped lines. Bounding the BLOCK
#: rather than the line is what separates them, because the individual lines of
#: a wrapped paragraph are short too.
MAX_FURNITURE_BLOCK_LINES = 2
MAX_FURNITURE_BLOCK_CHARS = 200

#: The line-level pass. A line is at the page edge if it lies entirely
#: within this outer share of the page -- tighter than MARGIN_FRACTION, because
#: this pass has no block-size guard ...
EDGE_FRACTION = 0.08
#: ... and is in one of this many outermost rows of text on that side.
EDGE_ROWS = 2
#: Points between line tops that still count as one row.
ROW_TOLERANCE = 2.0

#: "Seite 3 von 9", "Page 3 of 9", "3 / 9"-style page numbering. Used only to
#: COUNT page-number lines removed and kept, as the report's check that the
#: footer passes worked; it never decides what is removed.
PAGE_PHRASE = re.compile(
    r"(?i)\b(?:seite|page|pag\.?|blatt|p\.)\s*\d{1,4}\s*(?:von|of|/|de|di|sur)\s*\d{1,4}\b")


class ImmPdf(Converter):
    name = "imm_pdf"
    version = "0.6.0"
    library = "pymupdf"
    extensions = (".pdf",)
    role = "main"
    config_keys = (("imm", "drop_references"), ("imm", "references_min_fraction"),
                   ("pdf", "edge_furniture"), ("pdf", "page_number_lines"))

    def extract(self, path: Path, cfg: Any) -> tuple[list[Part], dict[str, Any]]:
        import pymupdf

        drop_refs = bool(_setting(cfg, "drop_references", True))
        min_fraction = float(_setting(cfg, "references_min_fraction",
                                      DEFAULT_REFERENCES_MIN_FRACTION))
        doc = pymupdf.open(str(path))

        try:
            pages = [_page_blocks(page) for page in doc]
            page_sizes = [(page.rect.width, page.rect.height) for page in doc]
            images = [len(page.get_images(full=True)) for page in doc]
            encryption = doc.metadata.get("encryption") if doc.metadata else None
        finally:
            doc.close()

        found = find_all_furniture(cfg, pages, page_sizes)
        furniture, edge = found["furniture"], found["edge"]
        fstats: Counter[str] = Counter()

        # Pass 1: furniture removal and reading order, page by page.
        ordered_pages: list[tuple[int, list[dict[str, Any]], bool]] = []
        stripped_lines = 0
        for index, (blocks, (width, height)) in enumerate(zip(pages, page_sizes), 1):
            kept, removed = _strip_furniture(blocks, furniture, height, edge, fstats,
                                             found["numbered"], found["recurring"])
            stripped_lines += removed
            ordered, two_col = _reading_order(kept, width)
            ordered_pages.append((index, ordered, two_col))

        two_column_pages = sum(1 for _, _, two_col in ordered_pages if two_col)

        # Pass 2: choose the cut. This cannot be decided while walking, because
        # the floor is a fraction of the page count and the page count is only
        # known once the walk is done.
        candidates = [
            index for index, ordered, _ in ordered_pages
            for block in ordered
            if _is_references_heading(block["text"].strip())
        ]
        # The heading is located whether or not it is used as a cut, because
        # `locator.after_references` has to be set either way: keeping the text
        # is only useful if the text is still distinguishable.
        refs_page, first_candidate = _choose_reference_cut(
            candidates, len(pages), min_fraction)

        parts: list[Part] = []
        chars_after_refs = 0
        cut_reached = False

        for index, ordered, _ in ordered_pages:
            for block in ordered:
                text = block["text"].strip()
                if not text:
                    continue

                if refs_page is not None and index >= refs_page:
                    if not cut_reached and _is_references_heading(text):
                        cut_reached = True
                        if drop_refs:
                            continue
                    if cut_reached:
                        chars_after_refs += len(text)
                        if drop_refs:
                            continue

                locator: dict[str, Any] = {"page": index,
                                           "pdf_block": block["number"]}
                if cut_reached:
                    # Kept, and marked. Downstream can exclude references by
                    # locator instead of by re-extracting the corpus.
                    locator["after_references"] = True
                parts.append(("paragraph", text, locator))

        meta: dict[str, Any] = {
            "n_pages": len(pages),
            "pages_two_column": two_column_pages,
            "pages_single_column": len(pages) - two_column_pages,
            **furniture_meta(stripped_lines, furniture, edge, fstats, pages),
            "references_heading_page": refs_page,
            "references_candidates": len(candidates),
            "references_first_candidate_fraction": (
                round(first_candidate / len(pages), 3)
                if first_candidate and pages else None
            ),
            "references_floor_rejected_a_cut": (
                first_candidate is not None and refs_page is None
            ),
            "references_min_fraction": min_fraction,
            # Where the cut fell, as a share of the document. The number that
            # tells a normal paper (~0.85, references at the end) apart from a
            # dissertation cut at chapter one's bibliography (~0.2), which
            # would silently discard most of the thesis.
            "references_page_fraction": (
                round(refs_page / len(pages), 3)
                if refs_page and pages else None
            ),
            "chars_after_references": chars_after_refs,
            "references_dropped": drop_refs,
            "drop_references": drop_refs,
            "encrypted": bool(encryption),
            "images": sum(images),
            "pages_with_images_no_text": sum(
                1 for blocks, n in zip(pages, images)
                if n and not any(b["text"].strip() for b in blocks)
            ),
        }
        meta["likely_scanned"] = (
            meta["n_pages"] > 0
            and meta["pages_with_images_no_text"] >= meta["n_pages"] / 2
        )
        return parts, meta


def _setting(cfg: Any, key: str, default: Any) -> Any:
    getter = getattr(cfg, "get", None)
    return getter("imm", key, default=default) if getter else default


def edge_furniture_enabled(cfg: Any) -> bool:
    """``pdf.edge_furniture``: the line-level footer pass, on by default."""
    getter = getattr(cfg, "get", None)
    value = getter("pdf", "edge_furniture", default=True) if getter else True
    return bool(True if value is None else value)


def furniture_meta(
    lines_removed: int,
    furniture: set[str],
    edge: set[str],
    stats: Counter[str],
    pages: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    """The furniture counts both PDF converters report. No text, only counts.

    ``page_phrases_kept`` is the check: page-numbering lines ("Seite 3 von 9")
    still in the text after both passes. ``lines_unaligned`` counts blocks the
    edge pass could not examine, which is where to look if that stays high.
    """
    return {
        "furniture_lines_removed": lines_removed,
        "furniture_patterns": len(furniture),
        "furniture_margin_lines": stats["margin_lines"],
        "furniture_edge_patterns": len(edge),
        "furniture_edge_lines": stats["edge_lines"],
        "furniture_chars_removed": stats["chars"],
        "furniture_page_number_lines": stats["page_number_lines"],
        "furniture_page_number_companions": stats["page_number_companions"],
        "page_phrases_removed": stats["page_phrases_removed"],
        "page_phrases_kept": stats["page_phrases_kept"],
        # Position labels only ("bottom <=8% row0 recurs"): where the
        # page-number lines were, so a footer the passes miss can be located
        # from the report.
        "page_phrases_removed_where": _labels(stats, "where_removed|"),
        "page_phrases_kept_where": _labels(stats, "where_kept|"),
        "blocks_unaligned": sum(1 for page in pages for b in page
                                if b.get("lines") is None),
    }


def _labels(stats: Counter[str], prefix: str) -> dict[str, int]:
    return {k[len(prefix):]: v for k, v in sorted(stats.items()) if k.startswith(prefix)}


def page_number_lines_enabled(cfg: Any) -> bool:
    """``pdf.page_number_lines``: the page-number pass, on by default."""
    getter = getattr(cfg, "get", None)
    value = getter("pdf", "page_number_lines", default=True) if getter else True
    return bool(True if value is None else value)


def find_all_furniture(cfg: Any, pages: list[list[dict[str, Any]]],
                       sizes: list[tuple[float, float]]) -> dict[str, set[str]]:
    """Everything the three passes need, found once per document."""
    # Found either way: ``recurring`` also labels the lines the report
    # describes, and the label should not change when the pass is off.
    numbered, recurring = _find_page_number_lines(pages)
    if not page_number_lines_enabled(cfg):
        numbered = set()
    return {
        "furniture": _find_furniture(pages, sizes),
        "edge": _find_edge_furniture(pages, sizes) if edge_furniture_enabled(cfg) else set(),
        "numbered": numbered,
        "recurring": recurring,
    }


def _page_blocks(page: Any) -> list[dict[str, Any]]:
    """Text blocks for one page.

    ``sort=True`` gives (y, x) order, which this converter then re-orders by
    column. Block type 1 is an image; images are counted elsewhere and never
    contribute text, because OCR is out of scope.

    Each block also carries ``lines``: the vertical extent of every text line,
    from ``get_text("dict")``, aligned to the block's own lines -- or ``None``
    when the two extractions disagree about the block, in which case the
    line-level footer pass leaves that block alone. The block text itself
    always comes from ``"blocks"``, exactly as before, so adding this changes
    no text anywhere except where a footer line is removed.
    """
    boxes = _line_boxes(page)
    out: list[dict[str, Any]] = []
    for x0, y0, x1, y1, text, number, block_type in page.get_text("blocks", sort=True):
        if block_type != 0:
            continue
        lines = boxes.get(_bbox_key((x0, y0, x1, y1)))
        if lines is not None and len(lines) != len(text.rstrip("\n").split("\n")):
            lines = None
        out.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1,
                    "text": text, "number": number, "lines": lines})
    return out


def _bbox_key(bbox: Any) -> tuple[float, ...]:
    return tuple(round(float(v), 1) for v in bbox)


def _line_boxes(page: Any) -> dict[tuple[float, ...], list[tuple[float, float]]]:
    """Block bbox -> [(y0, y1) per line]. Matched by bbox, not block number,
    because the two extraction modes need not number blocks the same way."""
    out: dict[tuple[float, ...], list[tuple[float, float]]] = {}
    try:
        data = page.get_text("dict")
    except Exception:  # noqa: BLE001
        return out
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        out[_bbox_key(block["bbox"])] = [
            (float(line["bbox"][1]), float(line["bbox"][3]))
            for line in block.get("lines", [])
        ]
    return out


# --------------------------------------------------------------------------
# running headers and footers
# --------------------------------------------------------------------------


def _normalize_line(line: str) -> str:
    """Comparison key for a line across pages: digits collapse to ``#``."""
    return _DIGITS.sub("#", " ".join(line.split())).strip().lower()


def _could_be_furniture(block: dict[str, Any], height: float) -> bool:
    """Position AND size. Either test alone strips real text.

    Frequency alone would remove a section heading that recurs. Position alone
    would remove whatever happens to start high on the page. Size is the third
    test and the one that matters most: furniture is a short block.
    """
    margin_top = height * MARGIN_FRACTION
    margin_bottom = height * (1 - MARGIN_FRACTION)
    if not (block["y0"] <= margin_top or block["y1"] >= margin_bottom):
        return False
    text = block["text"]
    return (len(text.strip().splitlines()) <= MAX_FURNITURE_BLOCK_LINES
            and len(text) <= MAX_FURNITURE_BLOCK_CHARS)


def _find_furniture(
    pages: list[list[dict[str, Any]]],
    sizes: list[tuple[float, float]],
) -> set[str]:
    """Normalized lines that appear in the margins of at least half the pages.

    Frequency AND position AND size -- see :func:`_could_be_furniture`.
    """
    if len(pages) < MIN_PAGES_FOR_REPEAT:
        return set()

    seen: Counter[str] = Counter()
    for blocks, (_, height) in zip(pages, sizes):
        on_this_page: set[str] = set()
        for block in blocks:
            if not _could_be_furniture(block, height):
                continue
            for line in block["text"].splitlines():
                key = _normalize_line(line)
                if key:
                    on_this_page.add(key)
        seen.update(on_this_page)

    threshold = max(2, int(len(pages) * REPEAT_FRACTION))
    return {key for key, n in seen.items() if n >= threshold}


def _edge_rows(
    blocks: list[dict[str, Any]],
    height: float,
) -> list[list[tuple[int, int]]]:
    """Edge lines grouped by row, outermost first on each side.

    Returns ``[top_row_1, top_row_2, bottom_row_1, bottom_row_2]`` (ranks
    beyond EDGE_ROWS omitted), each a list of (block index, line index). A
    line is only in a row's list if it also lies inside the outer
    EDGE_FRACTION of the page.
    """
    at = _edge_positions(blocks, height, ranked=True)
    out: list[list[tuple[tuple[int, int], bool]]] = []
    for side in ("top", "bottom"):
        for rank in range(EDGE_ROWS):
            out.append(sorted((pos, ok) for pos, (s, r, ok) in at.items()
                              if s == side and r == rank))
    return out


def _peel(
    rows: list[list[tuple[tuple[int, int], bool]]],
    is_furniture: Any,
    stop_at: int = EDGE_ROWS,
) -> set[tuple[int, int]]:
    """Positions to remove, peeling inward from each edge.

    A row is taken only if every line in it qualifies and is furniture, and
    the next row inward is looked at only if the outer one was taken.
    Furniture is contiguous from the page edge; a recurring table row just
    above a footer is not furniture, and without this rule it went with it --
    the tests caught exactly that.
    """
    out: set[tuple[int, int]] = set()
    for side in (rows[:EDGE_ROWS], rows[EDGE_ROWS:]):
        for row in side[:stop_at]:
            if not row or not all(ok and is_furniture(pos) for pos, ok in row):
                break
            out.update(pos for pos, _ in row)
    return out


def _edge_positions(
    blocks: list[dict[str, Any]],
    height: float,
    ranked: bool = False,
) -> Any:
    """Lines at the page edge: inside the outer EDGE_FRACTION of the page AND
    in one of the EDGE_ROWS outermost rows of text on that side.

    Returns a set of (block index, line index), or with ``ranked`` a dict of
    those to (side, rank). The zone alone would take a line of a table that
    runs close to the margin; the rank alone would take whatever the last line
    of a short page is.
    """
    rows: list[tuple[float, float, int, int, int]] = []   # y0, y1, len, bi, li
    for bi, block in enumerate(blocks):
        lines = block.get("lines")
        if not lines:
            continue
        texts = block["text"].rstrip("\n").split("\n")
        for li, (y0, y1) in enumerate(lines):
            rows.append((y0, y1, len(texts[li].strip()), bi, li))
    if not rows:
        return {} if ranked else set()

    # Lines whose tops are within ROW_TOLERANCE points of the previous one
    # share a row: the left and right halves of one footer are two lines on
    # one baseline.
    row_of: dict[int, int] = {}
    row, last_top = -1, None
    for k in sorted(range(len(rows)), key=lambda k: rows[k][0]):
        if last_top is None or rows[k][0] - last_top > ROW_TOLERANCE:
            row += 1
        row_of[k] = row
        last_top = rows[k][0]
    last = row

    # Every line of the outer rows is listed, qualifying or not: a row with one
    # line outside the zone, or one long line, is not a furniture row, and
    # _peel has to see that line to know it.
    out: dict[tuple[int, int], tuple[str, int, bool]] = {}
    for k, (y0, y1, length, bi, li) in enumerate(rows):
        r = row_of[k]
        short = 0 < length <= MAX_FURNITURE_BLOCK_CHARS
        if r < EDGE_ROWS:
            out[(bi, li)] = ("top", r, short and y1 <= height * EDGE_FRACTION)
        elif last - r < EDGE_ROWS:
            out[(bi, li)] = ("bottom", last - r,
                             short and y0 >= height * (1 - EDGE_FRACTION))
    if ranked:
        return out
    return {pos for pos, (_, _, ok) in out.items() if ok}


def _find_edge_furniture(
    pages: list[list[dict[str, Any]]],
    sizes: list[tuple[float, float]],
) -> set[str]:
    """Normalized edge lines that recur on at least half the pages.

    The second furniture pass. The first one only looks at a
    margin block of at most two lines, and so misses a footer that PyMuPDF
    merged into the block above it -- a table running down to the footer is
    enough. Here the unit is the line and its own position, so the footer is
    found whatever block it landed in; the edge test keeps it from reaching
    into body text.
    """
    if len(pages) < MIN_PAGES_FOR_REPEAT:
        return set()
    threshold = max(2, int(len(pages) * REPEAT_FRACTION))
    page_rows = [(_edge_rows(blocks, height), blocks)
                 for blocks, (_, height) in zip(pages, sizes)]

    def key_of(blocks: list[dict[str, Any]], pos: tuple[int, int]) -> str:
        bi, li = pos
        return _normalize_line(blocks[bi]["text"].rstrip("\n").split("\n")[li])

    # Rank by rank, inward: a row's keys are counted only on pages where every
    # row outside it was already furniture. That is the same peeling rule the
    # removal applies, so nothing is learned from a row that would never be
    # reached.
    found: set[str] = set()
    for depth in range(EDGE_ROWS):
        seen: Counter[str] = Counter()
        for rows, blocks in page_rows:
            def known(pos: tuple[int, int], blocks=blocks) -> bool:
                return key_of(blocks, pos) in found
            peeled = _peel(rows, known, stop_at=depth)
            keys: set[str] = set()
            for side in (rows[:EDGE_ROWS], rows[EDGE_ROWS:]):
                outer = side[:depth]
                if not all(all(pos in peeled for pos, _ in row) and row
                           for row in outer):
                    continue
                row = side[depth]
                if row and all(ok for _, ok in row):
                    keys.update(k for k in (key_of(blocks, pos) for pos, _ in row) if k)
            seen.update(keys)
        new = {key for key, n in seen.items() if n >= threshold} - found
        if not new:
            break
        found |= new
    return found


def _line_rows(blocks: list[dict[str, Any]]) -> dict[tuple[int, int], tuple[int, int, float, float]]:
    """(block index, line index) -> (row, last row, y0, y1) for aligned lines.

    Rows are numbered top to bottom with the same clustering as the edge pass.
    """
    lines = [(y0, y1, bi, li)
             for bi, block in enumerate(blocks) if block.get("lines")
             for li, (y0, y1) in enumerate(block["lines"])]
    out: dict[tuple[int, int], tuple[int, int, float, float]] = {}
    row, last_top = -1, None
    rows: list[tuple[int, float, float, int, int]] = []
    for y0, y1, bi, li in sorted(lines):
        if last_top is None or y0 - last_top > ROW_TOLERANCE:
            row += 1
        last_top = y0
        rows.append((row, y0, y1, bi, li))
    for r, y0, y1, bi, li in rows:
        out[(bi, li)] = (r, row, y0, y1)
    return out


def _find_page_number_lines(
    pages: list[list[dict[str, Any]]],
) -> tuple[set[str], set[str]]:
    """(page-number keys, every recurring short key), wherever the lines sit.

    The third pass, for footers such as "Seite n von m" that do not sit at
    the page edge, where the edge pass looks. A line that
    carries a page-number phrase AND recurs, digits masked, on at least half
    the pages is running furniture wherever it sits: a mention in the body
    ("siehe Seite 3") does not recur, and nothing else carries a page count.

    The second set is for the lines sharing a row with a page-number line: the
    supplier name and product number beside "Seite 3 von 9" go with it if they
    recur too.
    """
    if len(pages) < MIN_PAGES_FOR_REPEAT:
        return set(), set()
    seen: Counter[str] = Counter()
    numbered: set[str] = set()
    for blocks in pages:
        keys: set[str] = set()
        for block in blocks:
            for line in block["text"].rstrip("\n").split("\n"):
                text = line.strip()
                if not 0 < len(text) <= MAX_FURNITURE_BLOCK_CHARS:
                    continue
                key = _normalize_line(text)
                keys.add(key)
                if PAGE_PHRASE.search(text):
                    numbered.add(key)
        seen.update(keys)
    threshold = max(2, int(len(pages) * REPEAT_FRACTION))
    recurring = {key for key, n in seen.items() if n >= threshold}
    return numbered & recurring, recurring


#: Distance of a page-number line from the nearer page edge, for the report.
_DIST_BUCKETS = ((0.04, "<=4%"), (0.08, "<=8%"), (0.12, "<=12%"),
                 (0.20, "<=20%"), (1.01, ">20%"))


def _where(pos: tuple[int, int], rows: dict[tuple[int, int], tuple[int, int, float, float]],
           height: float, recurs: bool) -> str:
    """Where a line sits, as a label with no text in it:
    "bottom <=8% row0 recurs". Row 0 is the outermost row on that side."""
    tag = "recurs" if recurs else "unique"
    if pos not in rows or not height:
        return f"unaligned {tag}"
    row, last, y0, y1 = rows[pos]
    if (y0 + y1) / 2 >= height / 2:
        side, dist, rank = "bottom", (height - y1) / height, last - row
    else:
        side, dist, rank = "top", y0 / height, row
    bucket = next(label for limit, label in _DIST_BUCKETS if dist <= limit)
    return f"{side} {bucket} row{rank if rank < 3 else '3+'} {tag}"


def _strip_furniture(
    blocks: list[dict[str, Any]],
    furniture: set[str],
    height: float,
    edge_furniture: set[str] | None = None,
    stats: Counter[str] | None = None,
    numbered: set[str] | None = None,
    recurring: set[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Drop furniture lines. Returns (blocks, lines removed).

    Applied per line rather than per block: a footer block can hold both a page
    number and the first line of a paragraph, and dropping the whole block
    would lose real text.

    Three passes, and ``stats`` (if given) counts them apart: ``margin_lines``
    from small margin blocks, ``edge_lines`` from the line-level edge pass,
    ``page_number_lines`` and ``page_number_companions`` from the page-number
    pass; plus ``chars`` removed, the page-number phrases removed and kept,
    and ``where_removed|...`` / ``where_kept|...`` position labels for every
    page-number line.
    """
    edge_furniture = edge_furniture or set()
    numbered = numbered or set()
    recurring = recurring or set()
    stats = stats if stats is not None else Counter()
    texts = [block["text"].rstrip("\n").split("\n") for block in blocks]
    edge_at: set[tuple[int, int]] = set()
    if edge_furniture:
        def is_edge_furniture(pos: tuple[int, int]) -> bool:
            bi, li = pos
            return _normalize_line(texts[bi][li]) in edge_furniture
        edge_at = _peel(_edge_rows(blocks, height), is_edge_furniture)

    rows = _line_rows(blocks)
    number_at: set[tuple[int, int]] = set()
    companion_at: set[tuple[int, int]] = set()
    if numbered:
        number_at = {(bi, li) for bi, lines in enumerate(texts)
                     for li, line in enumerate(lines)
                     if _normalize_line(line) in numbered}
        hit_rows = {rows[pos][0] for pos in number_at if pos in rows}
        companion_at = {pos for pos, (row, *_) in rows.items()
                        if row in hit_rows and pos not in number_at
                        and _normalize_line(texts[pos[0]][pos[1]]) in recurring}

    out: list[dict[str, Any]] = []
    removed = 0

    for bi, block in enumerate(blocks):
        margin = bool(furniture) and _could_be_furniture(block, height)
        lines = texts[bi]
        kept_lines = []
        for li, line in enumerate(lines):
            key = _normalize_line(line)
            if margin and key in furniture:
                stats["margin_lines"] += 1
            elif (bi, li) in edge_at:
                stats["edge_lines"] += 1
            elif (bi, li) in number_at:
                stats["page_number_lines"] += 1
            elif (bi, li) in companion_at:
                stats["page_number_companions"] += 1
            else:
                kept_lines.append(line)
                if PAGE_PHRASE.search(line):
                    stats["page_phrases_kept"] += 1
                    stats["where_kept|" + _where((bi, li), rows, height,
                                                 key in recurring)] += 1
                continue
            removed += 1
            stats["chars"] += len(line.strip())
            if PAGE_PHRASE.search(line):
                stats["page_phrases_removed"] += 1
                stats["where_removed|" + _where((bi, li), rows, height,
                                                key in recurring)] += 1
        if len(kept_lines) == len(lines):
            out.append(block)
        elif kept_lines:
            # The line boxes no longer line up with the text; nothing later
            # needs them.
            out.append({**block, "text": "\n".join(kept_lines), "lines": None})
    return out, removed


# --------------------------------------------------------------------------
# reading order
# --------------------------------------------------------------------------


def _reading_order(
    blocks: list[dict[str, Any]],
    width: float,
) -> tuple[list[dict[str, Any]], bool]:
    """Order one page's blocks. Returns (ordered, page_was_two_column)."""
    if not blocks:
        return [], False

    mid = width / 2
    left = [b for b in blocks if b["x1"] <= mid * 1.05]
    right = [b for b in blocks if b["x0"] >= mid * 0.95]
    spanning = [b for b in blocks if b not in left and b not in right]

    # Two columns only if both sides carry real content. One stray block on the
    # right of a single-column page must not trigger a split.
    if len(left) < 2 or len(right) < 2:
        return sorted(blocks, key=lambda b: (b["y0"], b["x0"])), False

    ordered: list[dict[str, Any]] = []
    pending_left: list[dict[str, Any]] = []
    pending_right: list[dict[str, Any]] = []

    def flush() -> None:
        ordered.extend(sorted(pending_left, key=lambda b: b["y0"]))
        ordered.extend(sorted(pending_right, key=lambda b: b["y0"]))
        pending_left.clear()
        pending_right.clear()

    for block in sorted(blocks, key=lambda b: (b["y0"], b["x0"])):
        if block in spanning:
            # A full-width element separates what is above it from what is
            # below: a wide figure between two stretches of columns must not
            # let the upper-left column run into the lower-left one.
            flush()
            ordered.append(block)
        elif block in left:
            pending_left.append(block)
        else:
            pending_right.append(block)
    flush()
    return ordered, True


def _choose_reference_cut(
    candidates: list[int],
    n_pages: int,
    min_fraction: float | None,
) -> tuple[int | None, int | None]:
    """Pick the page to cut at. Returns (chosen, first candidate seen).

    The first candidate at or past ``min_fraction`` of the document. Not the
    first candidate outright, which truncates a dissertation at chapter one's
    bibliography; and not the last, which would keep a paper's reference list
    whenever an appendix mentions the word again.

    ``min_fraction`` of ``None`` means references are not being dropped at all.
    """
    if not candidates or not n_pages:
        return None, None
    first = candidates[0]
    if min_fraction is None:
        return None, first
    floor = min_fraction * n_pages
    for page in candidates:
        if page >= floor:
            return page, first
    # Every candidate is too early to believe. Cutting at one would risk most
    # of the document; keeping the references costs some author surnames.
    return None, first


def _is_references_heading(text: str) -> bool:
    """True for a block that opens the reference list.

    Only the first line is tested, and only when the block is short. A long
    block beginning with "References" is a paragraph about references; the
    heading itself is a line on its own.
    """
    stripped = text.strip()
    if len(stripped) > 40:
        first, _, _ = stripped.partition("\n")
        return bool(REFERENCE_HEADINGS.match(first)) and len(first) <= 40
    return bool(REFERENCE_HEADINGS.match(stripped.partition("\n")[0]))


register(ImmPdf(), folders=["IMM_Publication"])
