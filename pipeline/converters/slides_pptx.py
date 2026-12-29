"""PowerPoint lecture decks.

Library:      python-pptx
Keeps:        slide text from every shape, table cell text, speaker notes
Drops:        images and any text inside them (no OCR), animations, slide
              masters and layout placeholders that carry no slide-level text,
              comments, hidden slides are kept but flagged; footer, date and
              slide-number placeholders, and any short shape repeated on at
              least half the slides (``slides.drop_footers``)
Blocks:       one ``slide_body`` per slide with text, title first then shapes in
              reading order; one ``slide_notes`` per slide that has notes; one
              ``table`` per slide table only when ``slides.tables_as_blocks``
              is set, otherwise tables are folded into the ``slide_body``
Limitations:  reading order is inferred from shape geometry, not stored in the
              file; a shape with no explicit position falls back to document
              order and is counted in ``meta.shapes_without_position``

Why reading order has to be inferred
------------------------------------

A slide is not prose. It is a set of independently positioned text boxes, and
the order they appear in the file is the order somebody happened to add them --
a title typed last is last in the XML. So the converter sorts by position:
shapes are grouped into horizontal bands, and within a band ordered left to
right.

The band is what makes this work on real decks. Two boxes side by side are
never at exactly the same ``top``, so a plain sort by ``(top, left)`` would
interleave two columns line by line. Grouping tops that fall within
``band_tolerance`` of each other into one row fixes that, and the tolerance is
a fraction of slide height so it scales with the deck's aspect ratio.

The title is placed first regardless of geometry, because a title placeholder
is a title whatever its coordinates say.

Groups
------

Real decks nest shapes in groups, and text inside a group is invisible to a
converter that only iterates the top level. This one recurses.

It deliberately does **not** transform group-child coordinates into slide
space. A child's ``top``/``left`` live in the group's own coordinate system
(``chOff``/``chExt``), and converting them properly means reading the group
transform out of the XML. Instead the group is ordered as a unit by its own
position, and its children are ordered among themselves. That is correct
whenever a group is visually coherent, which is what a group is for.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from .base import Converter, Part, register

#: EMU per inch, for turning positions into something readable in a locator.
EMU_PER_INCH = 914400

#: Fallback slide height in EMU (10 x 7.5 inches, 4:3) when the file omits one.
DEFAULT_SLIDE_HEIGHT = 6858000

#: Media file extensions.
MEDIA_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".emf", ".wmf",
    ".svg", ".mp4", ".wmv", ".avi", ".m4v", ".mov", ".wav", ".mp3",
})


class SlidesPptx(Converter):
    name = "slides_pptx"
    version = "0.4.0"
    library = "python-pptx"
    extensions = (".pptx",)
    role = "main"
    config_keys = (("slides", "band_tolerance"), ("slides", "tables_as_blocks"),
                   ("slides", "drop_footers"))

    def extract(self, path: Path, cfg: Any) -> tuple[list[Part], dict[str, Any]]:
        from pptx import Presentation

        prs = Presentation(str(path))
        slide_height = prs.slide_height or DEFAULT_SLIDE_HEIGHT
        tolerance = float(_setting(cfg, "band_tolerance", 0.02)) * slide_height
        tables_as_blocks = bool(_setting(cfg, "tables_as_blocks", False))

        drop_footers = bool(_setting(cfg, "drop_footers", True))

        # Pass 1: collect every slide. Repeated footers can only be recognised
        # once the whole deck has been seen, so nothing is emitted yet.
        collected_slides: list[tuple[int, Any, _Collected, str]] = []
        for index, slide in enumerate(prs.slides, start=1):
            collected = _Collected()
            _walk(slide.shapes, collected, tolerance, depth=0,
                  drop_chrome=drop_footers)
            collected_slides.append((index, slide, collected, _title_text(slide)))

        def on_edge(c: _Collected) -> list[tuple[int, int, int, str]]:
            return [it for it in c.items if c.at_edge(it, slide_height)]

        repeated = (find_repeated_shapes([(on_edge(c), title)
                                          for _, _, c, title in collected_slides])
                    if drop_footers else set())
        repeated_dropped = 0
        repeated_chars = 0

        parts: list[Part] = []
        media_per_slide: list[int] = []
        slides_with_notes = 0
        notes_parts_present = 0
        notes_recovered_outside = 0
        slides_with_text = 0
        shapes_without_position = 0
        table_count = 0
        group_count = 0
        n_slides = 0
        chrome_dropped = 0
        chrome_chars = 0

        for index, slide, collected, title in collected_slides:
            n_slides += 1
            media_per_slide.append(collected.media)
            shapes_without_position += collected.no_position
            table_count += len(collected.tables)
            group_count += collected.groups
            chrome_dropped += collected.chrome
            chrome_chars += collected.chrome_chars

            if repeated:
                kept = []
                for item in collected.items:
                    text = item[3]
                    if (text.strip() != title and footer_key(text) in repeated
                            and collected.at_edge(item, slide_height)):
                        repeated_dropped += 1
                        repeated_chars += len(text.strip())
                    else:
                        kept.append(item)
                collected.items = kept

            ordered = collected.ordered_text(tolerance)

            # The title is emitted first and removed from the body stream, or a
            # deck whose title box sits below the content would repeat it.
            body_bits = [t for t in ordered if t != title] if title else ordered
            if title:
                body_bits = [title] + body_bits

            if tables_as_blocks:
                for t_index, rows in enumerate(collected.tables):
                    parts.append(("table", _linearize(rows),
                                  {"slide": index, "table": t_index}))
            else:
                body_bits.extend(_linearize_inline(rows)
                                 for rows in collected.tables)

            body = "\n".join(b for b in body_bits if b.strip())
            if body.strip():
                slides_with_text += 1
                parts.append(("slide_body", body, {"slide": index}))

            notes, notes_part, stray = _notes(slide)
            notes_parts_present += int(notes_part)
            notes_recovered_outside += int(stray)
            if notes:
                slides_with_notes += 1
                parts.append(("slide_notes", notes,
                              {"slide": index, "kind": "notes"}))

        meta: dict[str, Any] = {
            "n_slides": n_slides,
            "slides_with_text": slides_with_text,
            "slides_with_notes": slides_with_notes,
            "notes_parts_present": notes_parts_present,
            "notes_parts_empty": notes_parts_present - slides_with_notes,
            "notes_recovered_outside_placeholder": notes_recovered_outside,
            "slides_empty": n_slides - slides_with_text,
            "media_total": sum(media_per_slide),
            "media_files_in_archive": _media_files_in_archive(path),
            "media_files_any_extension": _media_files_in_archive(path, anywhere=True),
            "media_per_slide": media_per_slide,
            "tables": table_count,
            "groups": group_count,
            "shapes_without_position": shapes_without_position,
            "tables_as_blocks": tables_as_blocks,
            "drop_footers": drop_footers,
            "footer_placeholders_dropped": chrome_dropped,
            "footer_placeholder_chars": chrome_chars,
            "repeated_patterns": len(repeated),
            "repeated_shapes_dropped": repeated_dropped,
            "repeated_shape_chars": repeated_chars,
        }
        return parts, meta


def _setting(cfg: Any, key: str, default: Any) -> Any:
    getter = getattr(cfg, "get", None)
    return getter("slides", key, default=default) if getter else default


class _Collected:
    """Shapes gathered from one slide, with their positions."""

    def __init__(self) -> None:
        #: (top, left, sequence, text). ``sequence`` keeps document order as
        #: the tie-break, so the sort is total and therefore deterministic.
        self.items: list[tuple[int, int, int, str]] = []
        self.tables: list[list[list[str]]] = []
        self.media = 0
        self.groups = 0
        self.no_position = 0
        #: footer/date/slide-number placeholders skipped, and their characters
        self.chrome = 0
        self.chrome_chars = 0
        #: sequence -> bottom edge, for shapes whose height is known
        self.bottoms: dict[int, int] = {}
        self._seq = 0

    def at_edge(self, item: tuple[int, int, int, str], slide_height: int) -> bool:
        """Whether a shape sits in the top or bottom band of the slide.

        A footer sits at the edge. Without this, two body boxes that differ
        only by a number ("Fall 3", "Fall 4") are one pattern after digit
        masking, and would be dropped as a footer -- the tests caught that.
        """
        top = item[0]
        if top >= 1 << 40:
            return False                # no position: not known to be at the edge
        bottom = self.bottoms.get(item[2])
        return (top >= slide_height * (1 - SLIDE_EDGE_BOTTOM)
                or (bottom is not None and bottom <= slide_height * SLIDE_EDGE_TOP))

    def add(self, top: int | None, left: int | None, text: str,
            height: int | None = None) -> None:
        if not text or not text.strip():
            return
        if top is None or left is None:
            self.no_position += 1
            # Sorted last, in document order. A shape with no explicit position
            # inherits one from the layout; resolving that is more machinery
            # than it is worth, and the count is reported so a deck where this
            # happens often is visible.
            top, left = 1 << 40, self._seq
        self.items.append((int(top), int(left), self._seq, text))
        if height is not None and top < 1 << 40:
            self.bottoms[self._seq] = int(top) + int(height)
        self._seq += 1

    def ordered_text(self, tolerance: float) -> list[str]:
        return [text for _, _, _, text in band_sort(self.items, tolerance)]


def band_sort(
    items: list[tuple[int, int, int, str]],
    tolerance: float,
) -> list[tuple[int, int, int, str]]:
    """Order shapes top-to-bottom, then left-to-right within a band.

    Two boxes side by side are never at exactly the same ``top``. Sorting by
    ``(top, left)`` therefore interleaves two columns line by line, turning a
    two-column slide into alternating fragments. Grouping tops that fall within
    ``tolerance`` into one band and sorting that band by ``left`` is what keeps
    a column together.

    A band is opened by the first shape in it and extends by ``tolerance`` from
    that shape's top -- not from the running maximum, which would let a long
    diagonal run of shapes collapse into a single band.
    """
    if not items:
        return []
    ordered = sorted(items, key=lambda it: (it[0], it[1], it[2]))
    out: list[tuple[int, int, int, str]] = []
    band: list[tuple[int, int, int, str]] = []
    band_top: float | None = None

    for item in ordered:
        if band_top is None or item[0] - band_top <= tolerance:
            if band_top is None:
                band_top = item[0]
            band.append(item)
        else:
            out.extend(sorted(band, key=lambda it: (it[1], it[2])))
            band = [item]
            band_top = item[0]
    out.extend(sorted(band, key=lambda it: (it[1], it[2])))
    return out


def _walk(shapes: Any, into: _Collected, tolerance: float, depth: int,
          drop_chrome: bool = False) -> None:
    """Collect text, tables and media from a shape tree.

    ``depth`` guards against a malformed file with a cyclic or absurdly nested
    group. Twenty is far beyond anything a human builds in PowerPoint.

    ``drop_chrome`` skips footer, date, slide-number and header placeholders.
    """
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    if depth > 20:
        return

    for shape in shapes:
        stype = getattr(shape, "shape_type", None)

        if drop_chrome and _is_chrome_placeholder(shape):
            into.chrome += 1
            if getattr(shape, "has_text_frame", False):
                into.chrome_chars += len((shape.text_frame.text or "").strip())
            continue

        if stype == MSO_SHAPE_TYPE.GROUP:
            into.groups += 1
            inner = _Collected()
            _walk(shape.shapes, inner, tolerance, depth + 1, drop_chrome)
            into.chrome += inner.chrome
            into.chrome_chars += inner.chrome_chars
            into.media += inner.media
            into.no_position += inner.no_position
            into.groups += inner.groups
            into.tables.extend(inner.tables)
            # The group is one positional unit: its children are ordered among
            # themselves and then inserted at the group's own position. This
            # avoids transforming child coordinates out of the group's
            # chOff/chExt space, which is where this would otherwise get subtle.
            text = "\n".join(inner.ordered_text(tolerance))
            into.add(shape.top, shape.left, text, shape.height)
            continue

        if _is_media(stype, MSO_SHAPE_TYPE):
            into.media += 1
            continue

        if getattr(shape, "has_table", False):
            rows = [[cell.text or "" for cell in row.cells]
                    for row in shape.table.rows]
            into.tables.append(rows)
            continue

        if getattr(shape, "has_text_frame", False):
            into.add(shape.top, shape.left, shape.text_frame.text or "",
                     getattr(shape, "height", None))


def _is_chrome_placeholder(shape: Any) -> bool:
    """A footer, date, slide-number or header placeholder on a slide."""
    if not getattr(shape, "is_placeholder", False):
        return False
    try:
        from pptx.enum.shapes import PP_PLACEHOLDER

        return shape.placeholder_format.type in {
            PP_PLACEHOLDER.FOOTER, PP_PLACEHOLDER.DATE,
            PP_PLACEHOLDER.SLIDE_NUMBER, PP_PLACEHOLDER.HEADER,
        }
    except Exception:  # noqa: BLE001
        return False


#: A shape is a repeated footer if its text, digits masked, appears on at least
#: this share of the deck's slides ...
REPEAT_FRACTION = 0.5
#: ... and on at least this many, in a deck of at least MIN_SLIDES_FOR_REPEAT.
MIN_REPEAT_SLIDES = 3
MIN_SLIDES_FOR_REPEAT = 4
#: Longer shapes are content whatever they repeat: a footer is a line or two.
MAX_FOOTER_CHARS = 200
#: ... and it must sit in the bottom 20% or the top 12% of the slide.
SLIDE_EDGE_BOTTOM = 0.20
SLIDE_EDGE_TOP = 0.12

_DIGITS = re.compile(r"\d+")


def footer_key(text: str) -> str:
    """Comparison key for a shape across slides: whitespace collapsed,
    lowercased, digits masked, so "02.09.2023  19" and "02.09.2023  20" match."""
    return _DIGITS.sub("#", " ".join(text.split())).lower()


def find_repeated_shapes(slides: list[tuple[list[tuple[int, int, int, str]], str]]) -> set[str]:
    """Keys of shapes that repeat on at least half the slides of a deck.

    Placeholders catch footers that were made as footers. This catches the
    other kind: a text box with the talk's name, the speakers and the date,
    copied onto every slide by hand or through the layout. Left in, it adds the
    same names and date to every ``slide_body`` of the deck -- which a
    recogniser counts once per slide.

    The slide title is never a candidate, and neither is a long shape. A deck
    with fewer than four slides is left alone: repetition means nothing there.
    """
    if len(slides) < MIN_SLIDES_FOR_REPEAT:
        return set()
    seen: dict[str, int] = {}
    for items, title in slides:
        keys = {footer_key(text) for _, _, _, text in items
                if text.strip() and text.strip() != title
                and len(text.strip()) <= MAX_FOOTER_CHARS}
        for key in keys:
            if key.strip("# "):
                seen[key] = seen.get(key, 0) + 1
    threshold = max(MIN_REPEAT_SLIDES, math.ceil(len(slides) * REPEAT_FRACTION))
    return {key for key, n in seen.items() if n >= threshold}


def _is_media(stype: Any, enum: Any) -> bool:
    """Picture-like shapes. Counted, never opened -- OCR is out of scope."""
    media_types = {enum.PICTURE, enum.LINKED_PICTURE, enum.MEDIA,
                   enum.CHART, enum.EMBEDDED_OLE_OBJECT, enum.LINKED_OLE_OBJECT}
    return stype in media_types


def _title_text(slide: Any) -> str:
    """The title placeholder's text, or "".

    ``shapes.title`` raises on some malformed decks rather than returning None,
    so this swallows anything: a missing title is not a reason to lose a slide.
    """
    try:
        title = slide.shapes.title
    except Exception:  # noqa: BLE001
        return ""
    if title is None or not getattr(title, "has_text_frame", False):
        return ""
    return (title.text_frame.text or "").strip()


def _notes(slide: Any) -> tuple[str, bool, bool]:
    """Speaker notes, plus the two counts needed to explain a disagreement.

    Returns ``(text, part_exists, text_outside_placeholder)``.

    Why three values and not one. "Slides with speaker notes" can mean
    different things:

    * **part_exists** -- PowerPoint attaches a notes slide *part* to a slide
      for all sorts of reasons, including the user clicking into the notes pane
      once and typing nothing. ``has_notes_slide`` is true for every one of
      them. Counting those gives a large number that means very little.
    * **text** -- the notes placeholder actually contains something. This is
      what "a slide with speaker notes" means in a Data chapter.
    * **text_outside_placeholder** -- the notes part exists, its placeholder is
      empty, but some other shape on the notes slide has real text. If this is
      ever non-zero we are genuinely losing notes and the low count is our bug,
      not a definitional difference.

    Reporting all three makes the disagreement answerable from one run instead
    of arguable.

    ``has_notes_slide`` is checked before touching ``notes_slide``, because
    reading that property CREATES the part in python-pptx -- which would make
    every slide look like it has notes and quietly modify the in-memory model.
    """
    try:
        if not slide.has_notes_slide:
            return "", False, False
        notes_slide = slide.notes_slide
    except Exception:  # noqa: BLE001
        return "", False, False

    frame = getattr(notes_slide, "notes_text_frame", None)
    text = (frame.text or "").strip() if frame is not None else ""
    if text:
        return text, True, False

    # The placeholder is empty. Before concluding the slide has no notes, look
    # at the rest of the notes slide: the notes can live in some other box.
    recovered = _recover_notes_text(notes_slide)
    return recovered, True, bool(recovered)


def _recover_notes_text(notes_slide: Any) -> str:
    """Notes text sitting outside the notes placeholder.

    Every notes slide carries furniture -- a slide-image placeholder, a date, a
    footer, a slide number -- and none of that is a speaker note. Capturing it
    would quietly append "17.09.2026" or a deck's footer to a document,
    which is worse than the missing notes it set out to fix, and invisible in
    any aggregate.

    So the chrome placeholder types are excluded by name and everything else is
    taken. Named rather than guessed at: a date placeholder is not a note
    whatever it contains, and a bare number is a page number whatever
    placeholder it sits in.
    """
    try:
        from pptx.enum.shapes import PP_PLACEHOLDER

        chrome = {
            PP_PLACEHOLDER.SLIDE_NUMBER,
            PP_PLACEHOLDER.DATE,
            PP_PLACEHOLDER.FOOTER,
            PP_PLACEHOLDER.HEADER,
            PP_PLACEHOLDER.SLIDE_IMAGE,
        }
    except Exception:  # noqa: BLE001
        return ""

    found: list[str] = []
    try:
        for shape in notes_slide.shapes:
            if not getattr(shape, "has_text_frame", False):
                continue
            if getattr(shape, "is_placeholder", False):
                try:
                    if shape.placeholder_format.type in chrome:
                        continue
                except Exception:  # noqa: BLE001
                    pass
            body = (shape.text_frame.text or "").strip()
            if body and not body.isdigit():
                found.append(body)
    except Exception:  # noqa: BLE001
        return ""
    return "\n".join(found)


def _media_files_in_archive(path: Path, anywhere: bool = False) -> int:
    """Distinct media FILES embedded in the .pptx, from the ZIP index.

    Not the same question as ``media_total``, which counts media *shapes*
    placed on slides. One logo used on forty slides is one file and forty
    shapes.

    ``anywhere=True`` counts every file under ``ppt/media/`` OR carrying a media extension
    anywhere in the package, which also picks up ``docProps/thumbnail.jpeg``
    and anything under ``ppt/embeddings/``. Reported alongside so the two runs
    reconcile in the report itself rather than resting on someone re-reading
    the old code.

    Reads the archive's central directory only: no member is decompressed and
    no image is ever opened.
    """
    import zipfile

    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    except Exception:  # noqa: BLE001
        return -1

    if not anywhere:
        return sum(1 for name in names if name.lower().startswith("ppt/media/"))
    return sum(1 for name in names
               if name.lower().startswith("ppt/media/")
               or Path(name.lower()).suffix in MEDIA_EXTENSIONS)


def _linearize(rows: list[list[str]]) -> str:
    """Table -> a ``table`` block body: cells by " | ", rows by newline."""
    from ..normalize import linearize_table
    return linearize_table(rows)


def _linearize_inline(rows: list[list[str]]) -> str:
    """Table -> text inside a ``slide_body`` block.

    The row separator is the problem here. A ``slide_body`` is not a ``table``
    block, so normalization collapses its newlines to spaces -- and a MIC table
    flattened that way reads ``... MHK E. coli | Ampicillin ...``, where "MHK
    E. coli" looks like one phrase and is exactly the kind of false span that
    costs precision on the organism label.

    So rows are separated by " || " rather than a newline: two pipes survive
    whitespace collapsing, cannot be confused with the single pipe between
    cells, and keep the row boundary visible to anything reading the text.

    Setting ``slides.tables_as_blocks: true`` in config emits slide tables as
    real ``table`` blocks instead, which preserves the structure properly at
    the cost of one block per table. See .
    """
    return " || ".join(" | ".join(c.strip() for c in row) for row in rows)


register(SlidesPptx(), folders=["Lecture_Slides"])
