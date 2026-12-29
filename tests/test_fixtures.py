"""The fixtures are the only corpus this code will ever be tested against.

So they get tested too. A fixture that quietly stops containing the edge case
it was built for turns its converter's test suite into a suite that proves
nothing -- and there is no way to notice that from a report.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from tests.make_fixtures import PRESERVE, build


def digest_tree(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


# --- determinism -----------------------------------------------------------


def test_fixture_generation_is_byte_reproducible(corpus, tmp_path):
    """Invariant 4 applied to the fixtures themselves.

    Office files are ZIPs with embedded timestamps and PDFs carry creation
    dates and a random trailer id; all of those are pinned. Without this, every
    regeneration is a binary diff and nobody can tell a real change from a
    clock reading.
    """
    a = build(tmp_path / "a")
    b = build(tmp_path / "b")
    da, db = digest_tree(a), digest_tree(b)
    differing = {k for k in da if da[k] != db.get(k)}
    assert differing <= set(PRESERVE), f"non-reproducible fixtures: {sorted(differing)}"


def test_the_only_irreproducible_fixture_is_the_encrypted_one():
    """AES-256 draws a fresh salt on every save. There is no flag for it and
    there should not be, so that one file is preserved rather than rebuilt."""
    assert PRESERVE == ("Data Safety Sheets/sds_encrypted.pdf",)


def test_office_fixtures_have_frozen_zip_timestamps(corpus):
    for p in list(corpus.rglob("*.pptx")) + list(corpus.rglob("*.docx")) + \
             list(corpus.rglob("*.xlsx")):
        with zipfile.ZipFile(p) as z:
            stamps = {i.date_time for i in z.infolist()}
        assert stamps == {(1980, 1, 1, 0, 0, 0)}, p.name


# --- the folder tree -------------------------------------------------------


def test_all_nine_corpus_folders_exist(corpus):
    expected = {
        "IMM_Publication", "Lecture_Slides", "Data Safety Sheets", "SOP",
        "QM Handbuch", "Publkationen Handbuch MOL",
        "Packungsbeilagen Bakteriologie", "Packungsbeilagen Serologie",
        "Eintrittsdokumente",
    }
    assert {p.name for p in corpus.iterdir() if p.is_dir()} == expected


def test_the_mol_folder_keeps_its_misspelling(corpus):
    """Half the value of a fixture tree is catching the code that assumed the
    documented spelling. Fixing this typo would remove that."""
    assert (corpus / "Publkationen Handbuch MOL").is_dir()
    assert not (corpus / "Publikationen Handbuch MOL").exists()


def test_imm_has_in_scope_and_out_of_scope_subtrees(corpus):
    imm = corpus / "IMM_Publication"
    assert (imm / "pdf").is_dir() and (imm / "xml").is_dir()
    assert (imm / "abstracts.jsonl").is_file()
    assert (imm / "metadata" / "manifest.csv").is_file()   # join source
    assert (imm / "notes").is_dir()                        # out of scope


# --- the PDF cases ---------------------------------------------------------


def test_two_column_pdf_has_repeated_headers_and_a_references_heading(corpus):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open(corpus / "IMM_Publication" / "pdf" / "pub_two_column.pdf")
    pages = [p.get_text() for p in doc]
    assert len(pages) == 4
    header_pages = sum("Institute of Medical Microbiology" in t for t in pages)
    assert header_pages >= len(pages) / 2, "header must repeat on at least half"
    assert "References" in pages[-1]
    doc.close()


def test_hyphenation_pdf_contains_all_three_cases(corpus):
    """Join, refuse-before-conjunction, and a ligature, in one page."""
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open(corpus / "IMM_Publication" / "pdf" / "pub_hyphenation.pdf")
    text = doc[0].get_text()
    assert "Staphylo-" in text
    assert "Blut-" in text
    assert "ﬁ" in text or "fi" in text
    doc.close()


def test_image_only_pdf_has_an_image_and_no_text(corpus):
    pymupdf = pytest.importorskip("pymupdf")
    for rel in ("IMM_Publication/pdf/pub_image_only.pdf",
                "Data Safety Sheets/sds_scanned.pdf"):
        doc = pymupdf.open(corpus / rel)
        assert doc[0].get_text().strip() == ""
        assert len(doc[0].get_images(full=True)) == 1
        doc.close()


def test_corrupt_pdf_raises_on_open(corpus):
    """It must become status=error with an exception class, not stop the run."""
    pymupdf = pytest.importorskip("pymupdf")
    with pytest.raises(Exception):
        pymupdf.open(corpus / "IMM_Publication" / "pdf" / "pub_corrupt.pdf")


def test_encrypted_pdf_is_encrypted_but_reads_without_a_password(corpus):
    """The shape of the encrypted safety data sheets.

    Note which flag says so. ``is_encrypted`` is False here, because PyMuPDF
    clears it after authenticating with the empty user password -- a converter
    that used it would report 0 encrypted files. ``metadata["encryption"]`` is
    the one that survives, and it is what sds_pdf must use.
    """
    pymupdf = pytest.importorskip("pymupdf")
    p = corpus / "Data Safety Sheets" / "sds_encrypted.pdf"
    assert b"/Encrypt" in p.read_bytes()
    doc = pymupdf.open(p)
    assert doc.needs_pass == 0
    assert doc.is_encrypted is False          # the misleading one
    assert doc.metadata.get("encryption")     # the useful one
    assert "AES" in doc.metadata["encryption"]
    assert len(doc[0].get_text().strip()) > 0
    doc.close()


@pytest.mark.parametrize("name,marker", [
    ("sds_german.pdf", "ABSCHNITT 1"),
    ("sds_english.pdf", "SECTION 1"),
])
def test_sds_fixtures_carry_their_section_headings(corpus, name, marker):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open(corpus / "Data Safety Sheets" / name)
    assert marker in doc[0].get_text()
    doc.close()


def test_sds_no_sections_fixture_has_no_section_headings(corpus):
    """The fallback case: sections_detected must come out 0 rather than the
    converter inventing structure."""
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open(corpus / "Data Safety Sheets" / "sds_no_sections.pdf")
    text = doc[0].get_text()
    assert "ABSCHNITT" not in text and "SECTION" not in text
    doc.close()


# --- PPTX ------------------------------------------------------------------


def test_pptx_covers_groups_tables_notes_image_only_and_empty(corpus):
    pptx = pytest.importorskip("pptx")
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    prs = pptx.Presentation(str(corpus / "Lecture_Slides" / "deck_mixed.pptx"))
    slides = list(prs.slides)
    assert len(slides) == 5

    groups = [s for s in slides
              if any(sh.shape_type == MSO_SHAPE_TYPE.GROUP for sh in s.shapes)]
    assert groups, "a deck with no group shape cannot test group recursion"
    group = next(sh for sh in groups[0].shapes
                 if sh.shape_type == MSO_SHAPE_TYPE.GROUP)
    assert len(list(group.shapes)) == 2

    assert any(sh.has_table for s in slides for sh in s.shapes)
    assert any(s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip()
               for s in slides)
    assert any(all(sh.shape_type == MSO_SHAPE_TYPE.PICTURE for sh in s.shapes)
               and len(s.shapes) > 0 for s in slides)
    assert any(len(s.shapes) == 0 for s in slides), "need an empty slide"


def test_slide_one_shapes_are_out_of_reading_order(corpus):
    """Added deliberately out of order, so the top-to-bottom, left-to-right
    sort has something to do. A converter that just iterates shape order would
    pass on a deck that was authored tidily."""
    pptx = pytest.importorskip("pptx")
    prs = pptx.Presentation(str(corpus / "Lecture_Slides" / "deck_mixed.pptx"))
    tops = [sh.top for sh in list(prs.slides)[0].shapes]
    assert tops != sorted(tops)


# --- XML / JSONL / Office --------------------------------------------------


def test_jats_fixture_has_every_element_the_converter_maps(corpus):
    lxml = pytest.importorskip("lxml.etree")
    tree = lxml.parse(str(corpus / "IMM_Publication" / "xml" / "pub_jats.xml"))
    for xpath in ("//article-title", "//abstract", "//sec/title", "//sec/p",
                  "//table-wrap", "//fig/caption", "//ref-list"):
        assert tree.xpath(xpath), f"fixture is missing {xpath}"


def test_broken_xml_fixture_is_not_well_formed(corpus):
    lxml = pytest.importorskip("lxml.etree")
    with pytest.raises(lxml.XMLSyntaxError):
        lxml.parse(str(corpus / "IMM_Publication" / "xml" / "pub_broken.xml"))


def test_jsonl_fixture_has_an_empty_abstract_a_missing_one_and_a_bad_line(corpus):
    lines = (corpus / "IMM_Publication" / "abstracts.jsonl").read_text(
        encoding="utf-8").splitlines()
    parsed, bad = [], 0
    for line in lines:
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    assert bad == 1, "need exactly one malformed line"
    assert any(r.get("abstract") == "" for r in parsed), "need an empty abstract"
    assert any("abstract" not in r for r in parsed), "need a missing abstract field"
    assert len(parsed) == 4


def test_imm_manifest_fixture_carries_a_column_that_must_never_be_reported(corpus):
    """The allow-list is status, fulltext_kind, fulltext_source, license,
    oa_status, year, doctype. The fixture has a title column precisely so a
    test can prove the reporting code never touches it."""
    header = (corpus / "IMM_Publication" / "metadata" / "manifest.csv").read_text(
        encoding="utf-8").splitlines()[0].split(",")
    assert "title" in header
    assert {"status", "fulltext_kind", "oa_status", "year", "doctype"} <= set(header)


def test_docx_fixture_has_a_table(corpus):
    docx = pytest.importorskip("docx")
    doc = docx.Document(str(corpus / "Data Safety Sheets" / "phrases.docx"))
    assert len(doc.tables) == 1
    assert len(doc.paragraphs) >= 3


def test_xlsx_fixture_has_two_sheets_and_a_gap(corpus):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.load_workbook(corpus / "Data Safety Sheets" / "inventory.xlsx")
    assert wb.sheetnames == ["Bestand", "Messwerte"]
    values = [c.value for row in wb["Bestand"].iter_rows() for c in row]
    assert None in values, "need an empty cell; a gap in an SDS table is information"


def test_legacy_binaries_are_present_and_unopenable(corpus):
    legacy = list(corpus.rglob("*.doc")) + list(corpus.rglob("*.ppt"))
    assert legacy, "need legacy files"
    assert all(p.read_bytes()[:4] == b"\xd0\xcf\x11\xe0" for p in legacy)


# --- the fixtures are synthetic --------------------------------------------


def test_no_fixture_is_large_enough_to_be_a_real_document(corpus):
    """A crude tripwire against a real file ever being dropped in here."""
    for p in corpus.rglob("*"):
        if p.is_file():
            assert p.stat().st_size < 400_000, f"{p.name} is suspiciously large"
