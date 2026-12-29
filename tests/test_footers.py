"""Running footers on slides and in PDFs.

Both kinds can survive a simple pass: a talk's name, speakers and date at
the end of every slide body, and "page n of m" inside every section of a safety
data sheet, with the block-level furniture pass reporting 0 lines removed.
Each test here builds one of those shapes, or one of the ways a fix for them
could eat real text.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.config import DEFAULTS
from pipeline.converters import route
from pipeline.converters.slides_pptx import find_repeated_shapes, footer_key
from pipeline.schema import validate_record


class Cfg:
    """DEFAULTS, with ``(section, key) -> value`` overrides."""

    normalize_rules = DEFAULTS["normalize"]

    def __init__(self, **overrides):
        self.overrides = {tuple(k.split("__")): v for k, v in overrides.items()}

    def get(self, *keys, default=None):
        if tuple(keys) in self.overrides:
            return self.overrides[tuple(keys)]
        node = DEFAULTS
        for k in keys:
            if isinstance(node, dict) and k in node:
                node = node[k]
            else:
                return default
        return node


def convert(path: Path, folder: str, **overrides):
    return route(folder, path.suffix).convert(
        path=path, folder=folder, rel_path=path.name, cfg=Cfg(**overrides),
        bundle_version="test", source_hash="h")


# ===========================================================================
# slides
# ===========================================================================

FOOTER = "Invented Lecture Series  Prof. A. Beispiel  01.02.2023"


def _deck(tmp_path: Path, n_slides: int, footer_box: bool = True,
          footer_placeholder: bool = False, footer_on=None) -> Path:
    """A deck with a title and a body box per slide, and a footer on
    ``footer_on`` slides (all of them by default)."""
    from pptx import Presentation
    from pptx.enum.shapes import PP_PLACEHOLDER
    from pptx.util import Inches

    prs = Presentation()
    layout = prs.slide_layouts[5]           # title only
    footer_on = range(n_slides) if footer_on is None else footer_on
    for i in range(n_slides):
        slide = prs.slides.add_slide(layout)
        slide.shapes.title.text = f"Titel {i + 1}"
        box = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(8), Inches(2))
        box.text_frame.text = f"Inhalt der Folie {i + 1} mit Escherichia coli"
        if i not in footer_on:
            continue
        if footer_box:
            f = slide.shapes.add_textbox(Inches(1), Inches(7), Inches(6), Inches(0.3))
            f.text_frame.text = FOOTER
            n = slide.shapes.add_textbox(Inches(9), Inches(7), Inches(0.5), Inches(0.3))
            n.text_frame.text = str(i + 1)
        if footer_placeholder:
            for ph in layout.placeholders:
                if ph.placeholder_format.type in (PP_PLACEHOLDER.FOOTER,
                                                  PP_PLACEHOLDER.SLIDE_NUMBER):
                    clone = slide.shapes.clone_placeholder(ph)
                    clone  # noqa: B018 -- python-pptx returns None here
            for shape in slide.placeholders:
                if shape.placeholder_format.type == PP_PLACEHOLDER.FOOTER:
                    shape.text_frame.text = "Platzhalter Fusszeile Beispiel"
                elif shape.placeholder_format.type == PP_PLACEHOLDER.SLIDE_NUMBER:
                    shape.text_frame.text = str(i + 1)
    out = tmp_path / "deck.pptx"
    prs.save(str(out))
    return out


def test_a_footer_box_on_every_slide_is_dropped(tmp_path):
    rec = convert(_deck(tmp_path, 6), "Lecture_Slides")
    assert "Invented Lecture Series" not in rec.text
    assert "Escherichia coli" in rec.text
    assert rec.meta["repeated_shapes_dropped"] == 6
    assert rec.meta["repeated_shape_chars"] > 0
    assert rec.meta["repeated_patterns"] == 1
    validate_record(rec)


def test_every_slide_title_survives(tmp_path):
    rec = convert(_deck(tmp_path, 6), "Lecture_Slides")
    for i in range(1, 7):
        assert f"Titel {i}" in rec.text


def test_a_footer_placeholder_is_dropped_even_on_one_slide(tmp_path):
    """A placeholder says what it is; it needs no repetition to be believed."""
    rec = convert(_deck(tmp_path, 2, footer_box=False, footer_placeholder=True),
                  "Lecture_Slides")
    assert "Platzhalter Fusszeile" not in rec.text
    assert rec.meta["footer_placeholders_dropped"] >= 2
    assert rec.meta["footer_placeholder_chars"] > 0


def test_a_box_on_fewer_than_half_the_slides_is_kept(tmp_path):
    rec = convert(_deck(tmp_path, 8, footer_on={0, 1, 2}), "Lecture_Slides")
    assert "Invented Lecture Series" in rec.text
    assert rec.meta["repeated_shapes_dropped"] == 0


def test_a_short_deck_is_left_alone(tmp_path):
    rec = convert(_deck(tmp_path, 3), "Lecture_Slides")
    assert "Invented Lecture Series" in rec.text


def test_drop_footers_false_keeps_everything(tmp_path):
    rec = convert(_deck(tmp_path, 6, footer_placeholder=True), "Lecture_Slides",
                  slides__drop_footers=False)
    assert "Invented Lecture Series" in rec.text
    assert "Platzhalter Fusszeile" in rec.text
    assert rec.meta["repeated_shapes_dropped"] == 0
    assert rec.meta["footer_placeholders_dropped"] == 0


def test_footer_key_masks_digits_and_whitespace():
    assert footer_key("Vortrag  02.09.2023  19") == footer_key("Vortrag 02.09.2023 20")


def test_a_long_shape_is_never_a_footer():
    long = "x" * 250
    slides = [([(0, 0, 0, long)], "") for _ in range(6)]
    assert find_repeated_shapes(slides) == set()


def test_a_bare_page_number_alone_is_not_a_pattern():
    """"#" after masking says nothing; a numbered list would match it."""
    slides = [([(0, 0, 0, str(i))], "") for i in range(6)]
    assert find_repeated_shapes(slides) == set()


# ===========================================================================
# PDFs
# ===========================================================================

TABLE_ROW = "Eigenschaft Wert Keine Daten verfuegbar"


def _pdf(tmp_path: Path, n_pages: int, merged_footer: bool = True,
         name: str = "sheet.pdf") -> Path:
    """Pages whose last text block runs from the body down into the footer.

    ``insert_textbox`` writes one block per call, so putting the footer line
    at the end of the body's textbox reproduces what the corpus showed: the
    footer inside a block of many lines, which the block-size guard (at most
    two lines) rules out of the first pass.
    """
    import pymupdf

    doc = pymupdf.open()
    for p in range(n_pages):
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(pymupdf.Rect(60, 90, 535, 700),
                            f"ABSCHNITT {p + 1}: Abschnittstitel\n"
                            + "Enthaelt Ethanol und Wasser in Spuren.\n" * 6,
                            fontsize=10)
        lines = [TABLE_ROW] * 4
        if merged_footer:
            lines.append(f"Musterfirma - X100 Seite {p + 1} von {n_pages}")
        # ~12.5pt leading from y=727: the table rows start above y=774.6 (the
        # outer 8%) and the footer, the next line, starts inside it -- the
        # geometry of a real sheet, where content stops at the margin and the
        # footer sits right below it, merged into the same block. (An empty
        # line in between makes PyMuPDF split the block, and the old pass
        # handles that case already.)
        page.insert_textbox(pymupdf.Rect(60, 727, 535, 830), "\n".join(lines),
                            fontsize=9, lineheight=1.3)
    out = tmp_path / name
    doc.save(str(out))
    doc.close()
    return out


@pytest.fixture
def merged(tmp_path):
    return convert(_pdf(tmp_path, 6), "Data Safety Sheets")


def test_a_footer_merged_into_a_block_is_removed(merged):
    assert "Musterfirma" not in merged.text
    assert "Seite" not in merged.text
    assert merged.meta["furniture_edge_lines"] == 6
    assert merged.meta["page_phrases_removed"] == 6
    assert merged.meta["page_phrases_kept"] == 0
    validate_record(merged)


def test_the_rest_of_that_block_survives(merged):
    """The table rows above the footer repeat on every page too, but they are
    not in the two outermost rows -- that is what the row test is for."""
    assert merged.text.count("Keine Daten verfuegbar") == 6 * 4


def test_the_block_level_pass_alone_misses_it(tmp_path):
    """The case this fix exists for, shown failing without it."""
    rec = convert(_pdf(tmp_path, 6), "Data Safety Sheets", pdf__edge_furniture=False,
                  pdf__page_number_lines=False)
    assert "Musterfirma" in rec.text
    assert rec.meta["furniture_edge_lines"] == 0
    assert rec.meta["page_phrases_kept"] == 6


def test_edge_lines_need_to_recur(tmp_path):
    """Without a footer, the last row of each page is the same table row --
    which recurs, but is not in the outer 8% of the page."""
    rec = convert(_pdf(tmp_path, 6, merged_footer=False), "Data Safety Sheets")
    assert rec.text.count("Keine Daten verfuegbar") == 6 * 4


def test_a_short_document_keeps_its_footer(tmp_path):
    rec = convert(_pdf(tmp_path, 3), "Data Safety Sheets")
    assert "Musterfirma" in rec.text
    assert rec.meta["furniture_edge_patterns"] == 0


def test_publications_get_the_same_pass(tmp_path):
    rec = convert(_pdf(tmp_path, 6), "IMM_Publication")
    assert "Musterfirma" not in rec.text
    assert rec.meta["furniture_edge_lines"] == 6


def test_the_two_column_fixture_is_unchanged_by_the_edge_pass(corpus):
    """A regression: body text starting in the top margin, repeated on
    every page, must survive the new pass exactly as it survived the old."""
    path = corpus / "IMM_Publication" / "pdf" / "pub_two_column.pdf"
    on = convert(path, "IMM_Publication")
    off = convert(path, "IMM_Publication", pdf__edge_furniture=False)
    assert on.text == off.text
    assert on.meta["blocks_unaligned"] == 0


def test_the_edge_setting_changes_the_resume_key():
    conv = route("Data Safety Sheets", ".pdf")
    assert (conv.settings_fingerprint(Cfg())
            != conv.settings_fingerprint(Cfg(pdf__edge_furniture=False)))


def test_peeling_stops_at_the_first_row_that_is_not_furniture():
    """A recurring row just inside a non-furniture outer row is kept: the
    footer passes only ever remove rows contiguous with the page edge."""
    from pipeline.converters.imm_pdf import _peel

    outer, inner = (0, 1), (0, 0)
    rows = [[], [], [(outer, True)], [(inner, True)]]
    assert _peel(rows, lambda pos: pos == inner) == set()
    assert _peel(rows, lambda pos: True) == {outer, inner}


def test_a_row_with_one_line_outside_the_zone_is_not_peeled():
    from pipeline.converters.imm_pdf import _peel

    rows = [[], [], [((0, 1), True), ((1, 0), False)], []]
    assert _peel(rows, lambda pos: True) == set()


# ===========================================================================
# the page-number pass
# ===========================================================================


def _sheet_with_inner_footer(tmp_path: Path, n_pages: int = 6) -> Path:
    """A footer ABOVE the edge zone, merged into the block above it, with the
    supplier line beside it on the same row -- the shape the edge pass
    misses: page-number lines, and no recurring line at the edge.

    A small unique line sits below the footer on every page, so the footer is
    not the outermost row either.
    """
    import pymupdf

    doc = pymupdf.open()
    for p in range(n_pages):
        page = doc.new_page(width=595, height=842)
        body = f"ABSCHNITT {p + 1}: Titel\n" + "Enthaelt Ethanol in Spuren.\n" * 4
        page.insert_textbox(pymupdf.Rect(60, 90, 535, 700), body, fontsize=10)
        # table rows then the footer, one block, footer at ~y=735 (87%)
        page.insert_textbox(pymupdf.Rect(60, 690, 300, 760),
                            f"{TABLE_ROW}\n{TABLE_ROW}\n{TABLE_ROW}\n"
                            f"Seite {p + 1} von {n_pages}",
                            fontsize=9, lineheight=1.3)
        page.insert_text((330, 737.4), "Musterfirma - X100", fontsize=9)  # same row
        page.insert_text((60, 830), f"Druck {p * 7 + 3}", fontsize=6)
    out = tmp_path / "inner.pdf"
    doc.save(str(out))
    doc.close()
    return out


def test_a_recurring_page_number_line_goes_wherever_it_sits(tmp_path):
    rec = convert(_sheet_with_inner_footer(tmp_path), "Data Safety Sheets")
    assert "Seite" not in rec.text
    assert rec.meta["furniture_page_number_lines"] == 6
    assert rec.meta["page_phrases_kept"] == 0
    validate_record(rec)


def test_the_supplier_line_on_the_same_row_goes_with_it(tmp_path):
    rec = convert(_sheet_with_inner_footer(tmp_path), "Data Safety Sheets")
    assert "Musterfirma" not in rec.text
    assert rec.meta["furniture_page_number_companions"] == 6


def test_the_table_rows_above_it_stay(tmp_path):
    rec = convert(_sheet_with_inner_footer(tmp_path), "Data Safety Sheets")
    assert rec.text.count("Keine Daten verfuegbar") == 6 * 3


def test_the_edge_pass_alone_misses_this_shape(tmp_path):
    """Why the third pass exists: not in the outer 8%, not the outermost row."""
    rec = convert(_sheet_with_inner_footer(tmp_path), "Data Safety Sheets",
                  pdf__page_number_lines=False)
    assert "Seite" in rec.text
    assert rec.meta["page_phrases_kept"] == 6


def test_a_page_reference_in_the_body_stays(tmp_path):
    """A page reference in running text occurs on one page. It does not
    recur, so it is not a page-number line."""
    from pipeline.converters.imm_pdf import _find_page_number_lines

    pages = [[{"text": f"siehe Seite {p} von 9 fuer Details\n"}] for p in (3,)] + \
            [[{"text": "anderer Text\n"}] for _ in range(5)]
    numbered, _ = _find_page_number_lines(pages)
    assert numbered == set()


def test_kept_page_number_lines_report_where_they_are(tmp_path):
    rec = convert(_sheet_with_inner_footer(tmp_path), "Data Safety Sheets",
                  pdf__page_number_lines=False)
    where = rec.meta["page_phrases_kept_where"]
    assert sum(where.values()) == 6
    # 87% down, second row from the bottom, recurring
    assert all(k.startswith("bottom <=20% row1 recurs") or k.startswith("bottom <=12%")
               for k in where), where


def test_position_labels_carry_no_text(tmp_path):
    rec = convert(_sheet_with_inner_footer(tmp_path), "Data Safety Sheets")
    for label in list(rec.meta["page_phrases_removed_where"]) + \
            list(rec.meta["page_phrases_kept_where"]):
        assert "Seite" not in label and "Muster" not in label
        assert set(label.split()[0]) <= set("topbmunaligned")


def test_the_page_number_setting_changes_the_resume_key():
    conv = route("Data Safety Sheets", ".pdf")
    assert (conv.settings_fingerprint(Cfg())
            != conv.settings_fingerprint(Cfg(pdf__page_number_lines=False)))
