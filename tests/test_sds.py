"""The three Data Safety Sheets converters.

Section detection carries the weight. Each rule in sds_pdf exists to stop one
specific way of getting it wrong, and each has a test that builds exactly that
case: a cross-reference that wraps to the start of a line, a numbered list
inside a section, a heading merged into the block above it, a sheet with only
bare numbers.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.config import DEFAULTS, load_config
from pipeline.converters import route
from pipeline.schema import validate_record

FOLDER = "Data Safety Sheets"


class Cfg:
    normalize_rules = DEFAULTS["normalize"]

    def get(self, *keys, default=None):
        node = DEFAULTS
        for k in keys:
            if isinstance(node, dict) and k in node:
                node = node[k]
            else:
                return default
        return node


def convert(path: Path, name: str | None = None):
    name = name or path.name
    return route(FOLDER, path.suffix).convert(
        path=path, folder=FOLDER, rel_path=name, cfg=Cfg(),
        bundle_version="test", source_hash="h")


@pytest.fixture
def sds(corpus):
    return corpus / FOLDER


def sections_of(rec):
    return [b.locator["section"] for b in rec.blocks if b.type == "sds_section"]


def make_pdf(tmp_path: Path, pages: list[list[tuple[str, str]]], name="t.pdf") -> Path:
    """A PDF from pages of (kind, text) items, each item its own text block.

    kind "line" is one line at its own position; kind "box" is wrapped prose.
    Written block by block so that "first line of a block" means what it will
    mean in the real corpus.
    """
    import pymupdf

    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page(width=595, height=842)
        y = 90
        for kind, text in items:
            if kind == "line":
                page.insert_text((60, y), text, fontsize=11)
                y += 30
            else:
                rect = pymupdf.Rect(60, y, 535, y + 120)
                page.insert_textbox(rect, text, fontsize=10)
                y += 130
    out = tmp_path / name
    doc.save(str(out))
    doc.close()
    return out


BODY = ("Enthaelt Ethanol. Von Zuendquellen fernhalten und die Behaelter "
        "dicht geschlossen halten.")


# ===========================================================================
# sds_pdf on the fixtures
# ===========================================================================


@pytest.mark.parametrize("name,language", [("sds_german.pdf", "de"),
                                           ("sds_english.pdf", "en")])
def test_named_sections_are_detected_in_both_languages(sds, name, language):
    rec = convert(sds / name)
    assert validate_record(rec) == []
    assert sections_of(rec) == [1, 2, 3, 4]
    assert rec.meta["section_scheme"] == "named"
    assert rec.meta["section_language"] == language
    assert rec.meta["section_gaps"] == 0


def test_each_section_starts_with_its_own_heading(sds):
    rec = convert(sds / "sds_german.pdf")
    first = [b for b in rec.blocks if b.type == "sds_section"][0]
    assert first.text_of(rec.text).startswith("ABSCHNITT 1")


def test_a_sheet_with_no_headings_falls_back_to_paragraphs(sds):
    """Spec: if detection fails, paragraph blocks and sections_detected = 0."""
    rec = convert(sds / "sds_no_sections.pdf")
    assert rec.meta["sections_detected"] == 0
    assert rec.meta["section_scheme"] == "none"
    assert {b.type for b in rec.blocks} == {"paragraph"}


def test_an_encrypted_sheet_is_flagged_and_still_read(sds):
    """The flag must come from metadata, since
    PyMuPDF clears is_encrypted after the empty-password authentication."""
    rec = convert(sds / "sds_encrypted.pdf")
    assert rec.status == "ok"
    assert rec.meta["encrypted"] is True
    assert rec.meta["encrypted_and_readable"] is True


def test_a_single_named_heading_is_not_a_one_section_sheet(sds):
    """The encrypted fixture has one ABSCHNITT line. One match is as likely a
    stray cross-reference as a heading, so it counts as detection failing."""
    rec = convert(sds / "sds_encrypted.pdf")
    assert rec.meta["sections_detected"] == 0


def test_a_scanned_sheet_is_empty_and_flagged(sds):
    rec = convert(sds / "sds_scanned.pdf")
    assert rec.status == "empty"
    assert rec.meta["likely_scanned"] is True
    assert rec.error_class is None


# ===========================================================================
# the rules that separate headings from prose
# ===========================================================================


def test_a_wrapped_cross_reference_does_not_open_a_section(tmp_path):
    """German prose wraps so that "Abschnitt 8" lands at the start of a line.
    It is mid-block and not capitalised, so it is prose."""
    wrapped = ("Hinweise zur persoenlichen Schutzausruestung finden sich in\n"
               "Abschnitt 8. Die Angaben dort gelten fuer alle Taetigkeiten.")
    pdf = make_pdf(tmp_path, [[
        ("line", "ABSCHNITT 1: Bezeichnung"), ("box", BODY),
        ("line", "ABSCHNITT 2: Gefahren"), ("box", wrapped),
        ("line", "ABSCHNITT 3: Zusammensetzung"), ("box", BODY),
    ]])
    rec = convert(pdf)
    assert sections_of(rec) == [1, 2, 3]
    section_2 = [b for b in rec.blocks if b.locator.get("section") == 2][0]
    assert "Abschnitt 8" in section_2.text_of(rec.text)


def test_section_numbers_only_go_up(tmp_path):
    """A cross-reference back to an earlier section cannot reopen it."""
    pdf = make_pdf(tmp_path, [[
        ("line", "ABSCHNITT 1: Bezeichnung"), ("box", BODY),
        ("line", "ABSCHNITT 2: Gefahren"), ("box", BODY),
        ("line", "ABSCHNITT 1: siehe oben"),
        ("line", "ABSCHNITT 3: Zusammensetzung"), ("box", BODY),
    ]])
    assert sections_of(convert(pdf)) == [1, 2, 3]


def test_nothing_above_sixteen_is_a_section(tmp_path):
    pdf = make_pdf(tmp_path, [[
        ("line", "SECTION 1: Identification"), ("box", BODY),
        ("line", "SECTION 2: Hazards"), ("box", BODY),
        ("line", "SECTION 17: Not a REACH section"),
    ]])
    assert sections_of(convert(pdf)) == [1, 2]


def test_sections_can_span_pages(tmp_path):
    pdf = make_pdf(tmp_path, [
        [("line", "SECTION 1: Identification"), ("box", BODY)],
        [("box", BODY), ("line", "SECTION 2: Hazards"), ("box", BODY)],
    ])
    rec = convert(pdf)
    first = [b for b in rec.blocks if b.locator.get("section") == 1][0]
    assert first.locator["page"] == 1 and first.locator["end_page"] == 2


def test_a_skipped_heading_is_reported_as_a_gap(tmp_path):
    """A heading no pattern caught merges into the previous section. That is
    not detectable from inside the text, but it is from the numbering."""
    pdf = make_pdf(tmp_path, [[
        ("line", "SECTION 1: Identification"), ("box", BODY),
        ("line", "Section three, oddly typeset"), ("box", BODY),
        ("line", "SECTION 4: First aid"), ("box", BODY),
    ]])
    rec = convert(pdf)
    assert sections_of(rec) == [1, 4]
    assert rec.meta["section_gaps"] == 2


def test_text_before_section_one_is_kept_as_a_preamble(tmp_path):
    pdf = make_pdf(tmp_path, [[
        ("line", "Sicherheitsdatenblatt gemaess Verordnung 1907/2006"),
        ("line", "ABSCHNITT 1: Bezeichnung"), ("box", BODY),
        ("line", "ABSCHNITT 2: Gefahren"), ("box", BODY),
    ]])
    rec = convert(pdf)
    assert rec.blocks[0].type == "paragraph"
    assert rec.blocks[0].locator.get("preamble") is True
    assert rec.meta["preamble_chars"] > 0


def test_bare_numbers_are_used_only_when_named_headings_are_absent(tmp_path):
    pdf = make_pdf(tmp_path, [[
        ("line", "1. Identification of the substance"), ("box", BODY),
        ("line", "2. Hazards identification"), ("box", BODY),
        ("line", "3. Composition"), ("box", BODY),
    ]])
    rec = convert(pdf)
    assert sections_of(rec) == [1, 2, 3]
    assert rec.meta["section_scheme"] == "bare"


def test_two_bare_numbers_are_not_enough(tmp_path):
    """"1." and "2." could as easily be a list. Three, from 1, at the start of
    a block, is the bar."""
    pdf = make_pdf(tmp_path, [[
        ("line", "1. Handschuhe tragen"), ("box", BODY),
        ("line", "2. Schutzbrille tragen"), ("box", BODY),
    ]])
    assert convert(pdf).meta["sections_detected"] == 0


def test_bare_numbering_must_start_at_one(tmp_path):
    pdf = make_pdf(tmp_path, [[
        ("line", "4. Erste-Hilfe-Massnahmen"), ("box", BODY),
        ("line", "5. Brandbekaempfung"), ("box", BODY),
        ("line", "6. Unbeabsichtigte Freisetzung"), ("box", BODY),
    ]])
    assert convert(pdf).meta["sections_detected"] == 0


def test_named_headings_win_over_numbered_lists_inside_sections(tmp_path):
    """A list numbered 1., 2., 3. inside section 4 must not restart the count
    or be read as sections."""
    listing = "1. Frischluft zufuehren\n2. Arzt hinzuziehen\n3. Nicht erbrechen"
    pdf = make_pdf(tmp_path, [[
        ("line", "ABSCHNITT 3: Zusammensetzung"), ("box", BODY),
        ("line", "ABSCHNITT 4: Erste Hilfe"), ("box", listing),
        ("line", "ABSCHNITT 5: Brandbekaempfung"), ("box", BODY),
    ]])
    rec = convert(pdf)
    assert sections_of(rec) == [3, 4, 5]
    assert rec.meta["section_scheme"] == "named"


def test_a_capitalised_heading_is_trusted_mid_block():
    """Tight typesetting can merge a heading into the block above. ABSCHNITT in
    capitals is never prose, so it is accepted even when it is not the first
    line of its block."""
    from pipeline.converters.sds_pdf import compile_patterns, scan

    named = compile_patterns([("de", p) for p in
                              DEFAULTS["sds"]["section_patterns_de"]])
    lines = [(1, 0, 0, "ABSCHNITT 1: Bezeichnung"),
             (1, 0, 1, "Ethanol, vergaellt"),
             (1, 0, 2, "ABSCHNITT 2: Gefahren"),       # mid-block, capitals
             (1, 0, 3, "Abschnitt 3 enthaelt mehr")]   # mid-block, prose
    assert [n for _, n, _ in scan(lines, named, False, False)] == [1, 2]


def test_detection_is_deterministic(sds):
    a, b = convert(sds / "sds_german.pdf"), convert(sds / "sds_german.pdf")
    assert a.to_json() == b.to_json()


# ===========================================================================
# config validation for the heading patterns
# ===========================================================================


def test_an_invalid_heading_pattern_is_a_config_error(tmp_path, corpus):
    """Otherwise every sheet becomes an error record with the
    same stem -- a correct but useless report of a typo in config.yaml."""
    p = tmp_path / "c.yaml"
    p.write_text(
        f"data_root: {corpus.as_posix()}\n"
        f"work_root: {(tmp_path / 'w').as_posix()}\n"
        "sds:\n"
        "  section_patterns_de: ['^ABSCHNITT (\\\\d+']\n"
        "  section_patterns_en: ['^SECTION \\\\d+']\n",
        encoding="utf-8")
    problems = load_config(p).validate()
    assert any("section_patterns_de[0] is not a valid regex" in x for x in problems)
    assert any("section_patterns_en[0] has no capture group" in x for x in problems)


def test_the_default_patterns_are_valid(config_file):
    assert load_config(config_file).validate() == []


# ===========================================================================
# sds_docx (auxiliary)
# ===========================================================================


def test_docx_is_auxiliary_and_keeps_its_table(sds):
    rec = convert(sds / "phrases.docx")
    assert rec.role == "auxiliary"
    assert validate_record(rec) == []
    tables = [b for b in rec.blocks if b.type == "table"]
    assert len(tables) == 1
    assert "H225 | Fluessigkeit" in tables[0].text_of(rec.text)


def test_docx_heading_style_becomes_a_heading_block(sds):
    rec = convert(sds / "phrases.docx")
    assert rec.blocks[0].type == "heading"


def test_docx_keeps_document_order(sds):
    rec = convert(sds / "phrases.docx")
    assert [b.type for b in rec.blocks] == ["heading", "paragraph", "table", "paragraph"]


def test_docx_merged_cells_are_emitted_once(tmp_path):
    """python-docx returns a merged cell once per grid column it spans."""
    from docx import Document

    doc = Document()
    table = doc.add_table(rows=2, cols=3)
    merged = table.cell(0, 0).merge(table.cell(0, 2))
    merged.text = "Gefahrenhinweise"
    for c, v in enumerate(["H225", "H319", "H336"]):
        table.cell(1, c).text = v
    p = tmp_path / "merged.docx"
    doc.save(str(p))

    rec = convert(p)
    body = [b for b in rec.blocks if b.type == "table"][0].text_of(rec.text)
    assert body.splitlines()[0] == "Gefahrenhinweise"
    assert body.count("Gefahrenhinweise") == 1


def test_docx_text_box_content_is_not_lost(tmp_path):
    """Paragraph.text never descends into a drawing, so a document laid out
    in text boxes would convert to nothing."""
    from docx import Document
    from docx.oxml import parse_xml

    doc = Document()
    doc.add_paragraph("Titelzeile")
    box = parse_xml(
        '<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
        ' xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"'
        ' xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">'
        "<w:pict><w:txbxContent><w:p><w:r><w:t>H225 im Textfeld</w:t></w:r></w:p>"
        "</w:txbxContent></w:pict></w:r>")
    doc.paragraphs[0]._p.append(box)
    p = tmp_path / "box.docx"
    doc.save(str(p))

    rec = convert(p)
    assert "H225 im Textfeld" in rec.text
    assert rec.meta["textboxes"] == 1
    assert any(b.locator.get("textbox") == 0 for b in rec.blocks)


def test_an_empty_docx_is_empty_not_an_error(tmp_path):
    from docx import Document

    p = tmp_path / "leer.docx"
    Document().save(str(p))
    rec = convert(p)
    assert rec.status == "empty" and rec.error_class is None


# ===========================================================================
# sds_xlsx (auxiliary)
# ===========================================================================


def test_xlsx_gives_one_table_block_per_sheet(sds):
    rec = convert(sds / "inventory.xlsx")
    assert rec.role == "auxiliary"
    assert [b.type for b in rec.blocks] == ["table", "table"]
    assert [b.locator["sheet"] for b in rec.blocks] == [0, 1]
    assert rec.meta["n_sheets"] == 2


def test_xlsx_keeps_an_empty_cell_inside_a_row(sds):
    """A gap in a stock list is information; closing it shifts every column."""
    rec = convert(sds / "inventory.xlsx")
    first = rec.blocks[0].text_of(rec.text)
    assert "Ampicillin | 69-53-4 |" in first


def test_xlsx_writes_whole_numbers_without_a_decimal(sds):
    rec = convert(sds / "inventory.xlsx")
    first = rec.blocks[0].text_of(rec.text)
    assert "Ethanol | 64-17-5 | 12" in first
    assert "12.0" not in first


def test_xlsx_never_puts_a_sheet_name_in_a_locator(sds):
    """The masked peek prints locators unmasked, and a sheet name is text
    somebody typed."""
    rec = convert(sds / "inventory.xlsx")
    for b in rec.blocks:
        assert set(b.locator) == {"sheet"}


def test_xlsx_trims_trailing_empty_columns_and_counts_empty_sheets(tmp_path):
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws["A1"], ws["B1"], ws["F1"] = "Stoff", "CAS", None
    ws["A2"], ws["B2"] = "Ethanol", "64-17-5"
    ws["H9"] = "x"
    ws["H9"] = None                     # widens the used range, then empties it
    wb.create_sheet("leer")
    p = tmp_path / "wide.xlsx"
    wb.save(str(p))

    rec = convert(p)
    assert rec.blocks[0].text_of(rec.text) == "Stoff | CAS\nEthanol | 64-17-5"
    assert rec.meta["sheets_empty"] == 1


def test_a_corrupt_xlsx_is_an_error_record(tmp_path):
    p = tmp_path / "kaputt.xlsx"
    p.write_bytes(b"not a zip")
    rec = convert(p)
    assert rec.status == "error"
    assert "kaputt" not in rec.meta["error_stem"]


# ===========================================================================
# diagnostics for sheets with no detected sections (sds_pdf 0.2.0)
# ===========================================================================


def starred_sheet(tmp_path):
    """German sheets from some suppliers mark revised sections with an asterisk
    and write no heading word: "* 1 Bezeichnung". None of the configured
    patterns matches that."""
    return make_pdf(tmp_path, [[
        ("line", "* 1 Bezeichnung des Stoffs"), ("box", BODY),
        ("line", "* 2 Moegliche Gefahren"), ("box", BODY),
        ("line", "* 3 Zusammensetzung"), ("box", BODY),
    ]], name="starred.pdf")


def test_an_undetected_sheet_reports_the_shape_of_its_headings(tmp_path):
    rec = convert(starred_sheet(tmp_path))
    assert rec.meta["sections_detected"] == 0
    assert "* 9 A" in rec.meta["heading_prefix_shapes"]


def test_heading_shapes_never_contain_a_letter_of_the_document(tmp_path):
    """The shape is punctuation, masked digits and ONE case-class character.
    Nothing from the text survives -- which is what makes it reportable."""
    rec = convert(starred_sheet(tmp_path))
    for shape in rec.meta["heading_prefix_shapes"]:
        body, case = shape[:-1], shape[-1:]
        assert not any(c.isalpha() for c in body), shape
        assert case in ("A", "a") or case.isdigit() or not case.isalpha()
        assert not any(c.isdigit() and c != "9" for c in shape), shape


def test_candidate_patterns_are_scored_not_applied(tmp_path):
    """The candidate that fits must score, and the output must not change:
    the sheet still falls back to paragraphs."""
    rec = convert(starred_sheet(tmp_path))
    scores = rec.meta["candidate_sections"]
    assert scores["star_num"] == 3
    assert scores["star_opt_num_Cap"] == 3
    assert rec.meta["section_scheme"] == "none"
    assert {b.type for b in rec.blocks} == {"paragraph"}


def test_a_number_alone_on_its_line_is_a_candidate(tmp_path):
    pdf = make_pdf(tmp_path, [[
        ("line", "1"), ("box", "Bezeichnung des Stoffs. " + BODY),
        ("line", "2"), ("box", "Moegliche Gefahren. " + BODY),
        ("line", "3"), ("box", "Zusammensetzung. " + BODY),
    ]])
    rec = convert(pdf)
    assert rec.meta["candidate_sections"]["num_alone"] == 3


def test_detected_sheets_do_not_carry_candidate_scores(sds):
    """Scoring is only for the sheets that need it; a detected sheet carries
    no diagnostic payload beyond the repeat count."""
    rec = convert(sds / "sds_german.pdf")
    assert "candidate_sections" not in rec.meta
    assert "heading_prefix_shapes" not in rec.meta


def test_a_bundled_pdf_shows_its_numbering_restart(tmp_path):
    """Two sheets in one PDF. The detector cannot restart at 1, so the second
    sheet ends up inside the first sheet's last section -- the likely source of
    an oversized block. The repeat count makes that visible."""
    sheet = [("line", "ABSCHNITT 1: Bezeichnung"), ("box", BODY),
             ("line", "ABSCHNITT 2: Gefahren"), ("box", BODY)]
    rec = convert(make_pdf(tmp_path, [sheet, sheet], name="bundle.pdf"))
    assert sections_of(rec) == [1, 2]
    assert rec.meta["section_one_repeats"] == 1


def test_a_single_sheet_has_no_repeats(sds):
    assert convert(sds / "sds_german.pdf").meta["section_one_repeats"] == 0


# ===========================================================================
# sds_docx 0.2.0: content controls and where the text lives
# ===========================================================================


def test_docx_text_inside_a_content_control_is_extracted(tmp_path):
    """Templated documents put whole sections inside <w:sdt>. Walking only the
    body's direct children goes straight past them."""
    from docx import Document
    from docx.oxml import parse_xml

    doc = Document()
    doc.add_paragraph("Vor dem Steuerelement")
    sdt = parse_xml(
        '<w:sdt xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:sdtContent><w:p><w:r><w:t>H225 im Steuerelement</w:t></w:r></w:p>"
        "</w:sdtContent></w:sdt>")
    doc.element.body.insert(1, sdt)
    p = tmp_path / "sdt.docx"
    doc.save(str(p))

    rec = convert(p)
    assert "H225 im Steuerelement" in rec.text
    assert rec.meta["content_controls"] == 1


def test_docx_reports_where_its_text_lives(tmp_path):
    from docx import Document

    doc = Document()
    doc.sections[0].header.paragraphs[0].text = "Kopfzeile"
    doc.add_paragraph("Koerper")
    p = tmp_path / "hf.docx"
    doc.save(str(p))

    rec = convert(p)
    assert rec.meta["body_text_chars"] == len("Koerper")
    assert rec.meta["header_footer_chars"] == len("Kopfzeile")
    assert "Kopfzeile" not in rec.text          # headers are still dropped


def test_an_empty_docx_says_it_has_no_text_anywhere(tmp_path):
    from docx import Document

    p = tmp_path / "leer2.docx"
    Document().save(str(p))
    meta = convert(p).meta
    assert meta["body_text_chars"] == 0
    assert meta["header_footer_chars"] == 0


# ===========================================================================
# the extended tiers and bundled sheets (sds_pdf 0.3.0)
# ===========================================================================


def paged(items, per_page=4):
    """Spread (kind, text) items over pages, so a 9-section sheet fits."""
    return [items[i:i + per_page] for i in range(0, len(items), per_page)]


TITLES = ["Bezeichnung", "Gefahren", "Zusammensetzung", "Erste Hilfe",
          "Brandbekaempfung", "Freisetzung", "Handhabung", "Expositionsbegrenzung",
          "Eigenschaften", "Stabilitaet"]


def test_number_then_title_is_detected_with_enough_sections(tmp_path):
    """The form '1 Bezeichnung', without a dot or a heading word."""
    items = []
    for i, title in enumerate(TITLES, start=1):
        items += [("line", f"{i} {title}"), ("box", BODY)]
    rec = convert(make_pdf(tmp_path, paged(items)))
    assert sections_of(rec) == list(range(1, 11))
    assert rec.meta["section_scheme"] == "number_title"


def test_number_then_title_needs_eight(tmp_path):
    """Three '1 Title' lines are as likely a list as a sheet."""
    items = []
    for i, title in enumerate(TITLES[:3], start=1):
        items += [("line", f"{i} {title}"), ("box", BODY)]
    rec = convert(make_pdf(tmp_path, paged(items)))
    assert rec.meta["sections_detected"] == 0


def test_number_alone_is_found_even_mid_block(tmp_path):
    """The dominant shape among undetected sheets was '9. ' -- the number alone
    on its line -- and the candidate scan reached sixteen in only 7 of them,
    because PyMuPDF puts the number inside the previous section's block. With
    the title required on the next line, position can be ignored."""
    items = [("box", "1.\nBezeichnung des Stoffs\n" + BODY)]
    for i, title in enumerate(TITLES[1:], start=2):
        items.append(("box", f"{BODY}\n{i}.\n{title} und mehr\n{BODY}"))
    rec = convert(make_pdf(tmp_path, paged(items, per_page=3)))
    assert sections_of(rec) == list(range(1, 11))
    assert rec.meta["section_scheme"] == "number_alone"


def test_a_number_alone_without_a_title_after_it_is_not_a_heading(tmp_path):
    items = [("box", f"{i}.\nweiter im text {BODY}") for i in range(1, 11)]
    rec = convert(make_pdf(tmp_path, paged(items, per_page=3)))
    assert rec.meta["section_scheme"] != "number_alone"


def test_sections_can_be_inferred_from_their_subsections(tmp_path):
    items = [("box", f"{i}.1 Unterabschnitt\n{BODY}") for i in range(1, 11)]
    rec = convert(make_pdf(tmp_path, paged(items, per_page=4)))
    assert sections_of(rec) == list(range(1, 11))
    assert rec.meta["section_scheme"] == "subsection"


def test_a_dosage_is_not_a_subsection(tmp_path):
    from pipeline.config import DEFAULTS as D
    import re

    rx = re.compile(D["sds"]["section_patterns_subsection"][0])
    assert rx.match("2.1 Einstufung")
    assert rx.match("2.1")
    assert not rx.match("2.5 mg/kg Koerpergewicht")


def test_named_headings_still_win_over_the_extended_tiers(sds):
    """The new tiers only run when everything before them failed."""
    rec = convert(sds / "sds_german.pdf")
    assert rec.meta["section_scheme"] == "named"


def test_bundled_sheets_each_get_their_own_sections(tmp_path):
    """Some files bundle several sheets. A section 1 after section 8 starts a
    new sheet, so the first sheet's section 16 does not swallow the rest of
    the file."""
    sheet = []
    for i, title in enumerate(TITLES[:9], start=1):
        sheet += [("line", f"ABSCHNITT {i}: {title}"), ("box", BODY)]
    rec = convert(make_pdf(tmp_path, paged(sheet + sheet), name="bundle9.pdf"))
    assert sections_of(rec) == list(range(1, 10)) * 2
    assert rec.meta["sheets_in_file"] == 2
    assert rec.meta["section_gaps"] == 0
    sheets = [b.locator["sheet"] for b in rec.blocks if b.type == "sds_section"]
    assert sheets == [0] * 9 + [1] * 9


def test_an_early_section_one_does_not_start_a_new_sheet(tmp_path):
    """Below section 8 a repeated section 1 is a cross-reference, not a sheet."""
    sheet = [("line", "ABSCHNITT 1: Bezeichnung"), ("box", BODY),
             ("line", "ABSCHNITT 2: Gefahren"), ("box", BODY)]
    rec = convert(make_pdf(tmp_path, [sheet, sheet], name="two.pdf"))
    assert sections_of(rec) == [1, 2]
    assert rec.meta["sheets_in_file"] == 1
    assert all("sheet" not in b.locator for b in rec.blocks)


def test_split_sheets():
    from pipeline.converters.sds_pdf import split_sheets

    assert split_sheets([1, 2, 3, 1, 2]) == [[1, 2, 3], [1, 2]]
    assert split_sheets([1, 4, 16]) == [[1, 4, 16]]
    assert split_sheets([]) == []


def test_a_broken_extended_pattern_is_a_config_error(tmp_path, corpus):
    p = tmp_path / "c.yaml"
    p.write_text(
        f"data_root: {corpus.as_posix()}\n"
        f"work_root: {(tmp_path / 'w').as_posix()}\n"
        "sds:\n  section_patterns_number_alone: ['^(\\d+']\n",
        encoding="utf-8")
    problems = load_config(p).validate()
    assert any("section_patterns_number_alone[0]" in x for x in problems)
