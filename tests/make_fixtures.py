"""Build the synthetic fixture corpus. Every byte of it is invented.

Why this exists
---------------

The institute corpus is classified and the pipeline is written by someone who
will never see it. That is workable only if the awkward cases are reproduced
here, in files small enough to read and public enough to commit: a PDF with a
running header, a German safety data sheet with numbered sections, a PPTX whose
text is inside a group shape, a JATS article with a reference list that must be
dropped.

The folder names match the real corpus exactly, including the missing "i" in
``Publkationen Handbuch MOL``, because half the value of a fixture tree is
catching the code that assumed the documented spelling.

Determinism
-----------

Invariant 4 is that two runs produce identical output. That has to hold for the
fixtures too, or every regeneration shows up as a binary diff and nobody can
tell a real change from a timestamp. Office formats are ZIP archives and PDFs
carry creation dates, so both are frozen: :func:`freeze_zip` rewrites every
archive member with a fixed timestamp, and the PDFs get fixed metadata.

Vocabulary
----------

Microbiology-flavoured but invented: organism and drug names are real public
terms (*Escherichia coli*, ampicillin) because the recogniser has to have
something to find, but no sentence here is copied from anywhere.

Usage:  python tests/make_fixtures.py [dest]
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

#: Fixed DOS timestamp for every ZIP member: 1 Jan 1980, the epoch of the
#: format. Any constant would do; this one is unmistakably synthetic.
FIXED_ZIP_DATE = (1980, 1, 1, 0, 0, 0)

#: Fixed PDF metadata. PyMuPDF writes the creation date into the trailer, and
#: a run-dependent date there is a run-dependent file hash.
FIXED_PDF_DATE = "D:19800101000000Z"

DEST_DEFAULT = Path(__file__).resolve().parent / "fixtures" / "corpus"

#: Fixtures that survive a clean rebuild because they cannot be reproduced
#: byte-for-byte. Delete one by hand to force it to be regenerated.
PRESERVE = ("Data Safety Sheets/sds_encrypted.pdf",)

# --------------------------------------------------------------------------
# invented text
# --------------------------------------------------------------------------

EN_PARAS = [
    "Susceptibility of the recovered isolates was determined by broth "
    "microdilution according to the laboratory standard operating procedure.",
    "Escherichia coli reference strains were included on every plate as an "
    "internal control, and ampicillin served as the comparator agent.",
    "Growth was recorded after eighteen hours of incubation at thirty-seven "
    "degrees, and the plates were read independently by two technicians.",
]

DE_PARAS = [
    "Die Empfindlichkeit der isolierten Staemme wurde mittels "
    "Bouillon-Mikrodilution nach der Standardarbeitsanweisung bestimmt.",
    "Als interne Kontrolle diente auf jeder Platte ein Referenzstamm von "
    "Escherichia coli; Ampicillin wurde als Vergleichssubstanz gefuehrt.",
    "Blut- und Urinproben wurden getrennt aufgearbeitet und die Ergebnisse "
    "nach achtzehn Stunden Bebruetung abgelesen.",
]

#: The three cases the de-hyphenation rule has to tell apart, as a single
#: paragraph so one PDF exercises all of them.
HYPHENATION_PARA = (
    "Die Untersuchung der Staphylo-\ncoccus-Isolate ergab eine deutliche "
    "Resis-\ntenz. Blut-\nund Urinproben wurden getrennt bewertet. "
    "Die Identiﬁkation erfolgte massenspektrometrisch."
)

RUNNING_HEADER = "Institute of Medical Microbiology - internal report"
RUNNING_FOOTER = "Confidential draft - not for circulation"


# --------------------------------------------------------------------------
# determinism helpers
# --------------------------------------------------------------------------


#: ISO form of FIXED_ZIP_DATE, as OOXML core properties write it.
FIXED_ISO_DATE = "1980-01-01T00:00:00Z"

#: dcterms timestamps inside docProps/core.xml. openpyxl overwrites
#: <dcterms:modified> at save time whatever the Workbook properties say, so
#: pinning it has to happen after the library is finished.
_DCTERMS_DATE = re.compile(
    r"(<dcterms:(?:created|modified)[^>]*>)[^<]*(</dcterms:(?:created|modified)>)"
)


def freeze_zip(path: Path) -> None:
    """Rewrite a ZIP so it is byte-identical between runs.

    Two separate sources of non-determinism, and both have to go:

    * **ZIP member timestamps.** python-pptx, python-docx and openpyxl all
      stamp the current time into the archive directory. Rewriting the archive
      afterwards is cruder than asking them not to, and it is the only approach
      that works across all three.
    * **docProps/core.xml.** That is file *content*, so it survives the rewrite.
      openpyxl in particular sets ``<dcterms:modified>`` to now() on save and
      ignores the value set on ``wb.properties``, which makes every fixture
      rebuild a binary diff for no reason at all.
    """
    path = Path(path)
    with zipfile.ZipFile(path) as src:
        members = [(i, src.read(i.filename)) for i in src.infolist()]

    tmp = path.with_suffix(path.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
        for info, data in sorted(members, key=lambda m: m[0].filename):
            if info.filename == "docProps/core.xml":
                data = _DCTERMS_DATE.sub(
                    lambda m: m.group(1) + FIXED_ISO_DATE + m.group(2),
                    data.decode("utf-8"),
                ).encode("utf-8")
            new = zipfile.ZipInfo(info.filename, date_time=FIXED_ZIP_DATE)
            new.compress_type = zipfile.ZIP_DEFLATED
            new.external_attr = info.external_attr
            out.writestr(new, data)
    tmp.replace(path)


def freeze_pdf(doc) -> None:
    """Pin a PyMuPDF document's metadata before saving."""
    doc.set_metadata({
        "producer": "corpus_pipeline fixtures",
        "creator": "corpus_pipeline fixtures",
        "creationDate": FIXED_PDF_DATE,
        "modDate": FIXED_PDF_DATE,
        "title": "", "author": "", "subject": "", "keywords": "",
    })


# --------------------------------------------------------------------------
# PDF fixtures
# --------------------------------------------------------------------------


def _new_pdf():
    import pymupdf
    return pymupdf.open()


def _save_pdf(doc, path: Path, **kwargs) -> None:
    """Save with a fixed trailer id.

    PyMuPDF writes a random /ID array into the trailer on every save, so
    otherwise-identical documents differ in two bytes out of a few thousand.
    ``no_new_id=True`` keeps the existing one, which for a document built in
    memory is none at all.
    """
    freeze_pdf(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs.setdefault("no_new_id", True)
    doc.save(str(path), garbage=4, deflate=True, **kwargs)
    doc.close()


def write_two_column_pdf(path: Path) -> None:
    """Two text columns, a running header and footer on every page, and a
    references heading on the last page. The header/footer repetition is what
    the imm_pdf converter has to detect and strip."""
    import pymupdf

    doc = _new_pdf()
    for page_no in range(3):
        page = doc.new_page(width=595, height=842)
        page.insert_text((60, 40), RUNNING_HEADER, fontsize=8)
        page.insert_text((60, 800), RUNNING_FOOTER, fontsize=8)
        page.insert_text((520, 800), str(page_no + 1), fontsize=8)
        left = pymupdf.Rect(60, 70, 290, 760)
        right = pymupdf.Rect(305, 70, 535, 760)
        page.insert_textbox(left, "\n\n".join(EN_PARAS), fontsize=10)
        page.insert_textbox(right, "\n\n".join(DE_PARAS), fontsize=10)
    last = doc.new_page(width=595, height=842)
    last.insert_text((60, 40), RUNNING_HEADER, fontsize=8)
    last.insert_text((60, 80), "References", fontsize=13)
    last.insert_text((60, 110), "1. Musterfrau A. Invented Journal. 2019.", fontsize=9)
    last.insert_text((60, 125), "2. Beispiel B. Another Invented Source. 2021.", fontsize=9)
    _save_pdf(doc, path)


def write_hyphenation_pdf(path: Path) -> None:
    """One page whose text exercises join, do-not-join and a ligature.

    Written with ``TextWriter`` rather than ``insert_textbox``, and that is not
    a stylistic choice. ``insert_textbox`` writes the base-14 Helvetica with
    WinAnsi encoding, which has no code point for U+FB01 and silently emits a
    "?" -- so the fixture would look right in the source and carry no ligature
    at all. ``TextWriter`` embeds a font subset and keeps the glyph.

    Line breaks are explicit here for the same reason: the de-hyphenation rule
    matches on a newline, so where the lines break IS the test.
    """
    import pymupdf

    doc = _new_pdf()
    page = doc.new_page(width=595, height=842)
    writer = pymupdf.TextWriter(page.rect)
    font = pymupdf.Font("helv")
    y = 80
    for line in HYPHENATION_PARA.split("\n"):
        writer.append((60, y), line, font=font, fontsize=11)
        y += 16
    writer.write_text(page)
    _save_pdf(doc, path)


def write_image_only_pdf(path: Path) -> None:
    """A page with an image and no text layer: the scanned-page case.

    ``meta.likely_scanned`` is derived from exactly this shape, and OCR is out
    of scope, so the correct outcome is status=empty with the flag set.
    """
    import pymupdf

    doc = _new_pdf()
    page = doc.new_page(width=595, height=842)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 120))
    pix.set_rect(pix.irect, (200, 200, 200))
    page.insert_image(pymupdf.Rect(100, 100, 300, 220), pixmap=pix)
    _save_pdf(doc, path)


def write_encrypted_pdf(path: Path) -> None:
    """Encrypted with an owner password but an empty user password.

    This is the shape of the encrypted safety data sheets: they open without
    a password and text extracts normally, but the encryption flag is set. A
    converter that treats "encrypted" as "unreadable" loses them all.

    The one fixture that is NOT byte-reproducible. AES-256 draws a fresh random
    salt and IV on every save, so two runs necessarily differ -- there is no
    flag for it and there should not be. Regenerating it would therefore show
    up as a binary diff on every fixture rebuild, so an existing file is left
    alone. Delete it by hand if the content ever needs to change.
    """
    import pymupdf

    if path.exists():
        return

    doc = _new_pdf()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(pymupdf.Rect(60, 70, 535, 400),
                        "ABSCHNITT 1: Bezeichnung des Stoffs\n\n" + DE_PARAS[0],
                        fontsize=11)
    freeze_pdf(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path), encryption=pymupdf.PDF_ENCRYPT_AES_256,
             owner_pw="owner-only", user_pw="", no_new_id=True,
             permissions=pymupdf.PDF_PERM_ACCESSIBILITY)
    doc.close()


def write_corrupt_pdf(path: Path) -> None:
    """A file with a PDF header and nothing valid after it.

    The corpus has one of these. It must produce status=error with an exception
    class, not stop the run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n" + b"\x00\x01\x02not a pdf" * 40)


def write_sds_pdf(path: Path, language: str) -> None:
    """A safety data sheet with numbered sections in German, English, or none.

    ``language="none"`` is the fallback case: prose with no detectable section
    structure, where the converter must record ``sections_detected = 0`` and
    fall back to paragraph blocks rather than inventing sections.
    """
    import pymupdf

    if language == "de":
        heads = ["ABSCHNITT 1: Bezeichnung des Stoffs",
                 "ABSCHNITT 2: Moegliche Gefahren",
                 "ABSCHNITT 3: Zusammensetzung",
                 "ABSCHNITT 4: Erste-Hilfe-Massnahmen"]
        body = DE_PARAS
    elif language == "en":
        heads = ["SECTION 1: Identification of the substance",
                 "SECTION 2: Hazards identification",
                 "SECTION 3: Composition",
                 "SECTION 4: First aid measures"]
        body = EN_PARAS
    else:
        heads = []
        body = DE_PARAS + EN_PARAS

    doc = _new_pdf()
    page = doc.new_page(width=595, height=842)
    y = 70
    if heads:
        for i, head in enumerate(heads):
            page.insert_text((60, y), head, fontsize=11)
            y += 18
            page.insert_textbox(pymupdf.Rect(60, y, 535, y + 46),
                                body[i % len(body)], fontsize=9)
            y += 56
    else:
        page.insert_textbox(pymupdf.Rect(60, y, 535, 700),
                            "\n\n".join(body), fontsize=10)
    _save_pdf(doc, path)


# --------------------------------------------------------------------------
# PPTX fixtures
# --------------------------------------------------------------------------


def write_pptx(path: Path) -> None:
    """A deck with the four cases the slides converter has to survive.

    Slide 1  title plus two body boxes, placed out of reading order on purpose
             so the top-to-bottom, left-to-right sort has something to do.
    Slide 2  a group shape with text inside it, plus speaker notes.
    Slide 3  a table.
    Slide 4  an image and nothing else.
    Slide 5  entirely empty.
    """
    from pptx import Presentation
    from pptx.util import Emu, Inches, Pt

    prs = Presentation()
    blank = prs.slide_layouts[6]

    def textbox(slide, left, top, text, size=18):
        box = slide.shapes.add_textbox(Inches(left), Inches(top),
                                       Inches(4), Inches(1.2))
        frame = box.text_frame
        frame.text = text
        frame.paragraphs[0].runs[0].font.size = Pt(size)
        return box

    # --- slide 1: reading order ---
    s1 = prs.slides.add_slide(blank)
    textbox(s1, 5.0, 3.0, "Vierter Kasten unten rechts")   # added first, last in order
    textbox(s1, 0.5, 3.0, "Dritter Kasten unten links")
    textbox(s1, 0.5, 0.4, "Antibiotikaresistenz im Ueberblick", size=28)
    textbox(s1, 0.5, 1.6, EN_PARAS[0])

    # --- slide 2: group shape + notes ---
    s2 = prs.slides.add_slide(blank)
    textbox(s2, 0.5, 0.4, "Resistenzmechanismen", size=28)
    a = textbox(s2, 0.5, 1.6, "Beta-Laktamasen hydrolysieren den Ring.")
    b = textbox(s2, 0.5, 2.6, "Effluxpumpen senken die Konzentration.")
    # python-pptx has no public group API; the shape tree accepts a grouped
    # element built by hand, which is exactly what a real deck contains.
    _group_shapes(s2, [a, b])
    s2.notes_slide.notes_text_frame.text = (
        "Sprechernotiz: Ampicillin hier als Beispiel nennen und auf die "
        "Bouillon-Mikrodilution verweisen."
    )

    # --- slide 3: table ---
    s3 = prs.slides.add_slide(blank)
    textbox(s3, 0.5, 0.4, "Messwerte", size=28)
    rows, cols = 3, 3
    table = s3.shapes.add_table(rows, cols, Inches(0.5), Inches(1.6),
                                Inches(8), Inches(2)).table
    data = [["Stamm", "Substanz", "MHK"],
            ["E. coli", "Ampicillin", "8"],
            ["S. aureus", "Ampicillin", "0.5"]]
    for r in range(rows):
        for c in range(cols):
            table.cell(r, c).text = data[r][c]

    # --- slide 4: image only ---
    s4 = prs.slides.add_slide(blank)
    s4.shapes.add_picture(str(_png_bytes_path(path.parent)),
                          Inches(1), Inches(1), Inches(3), Inches(2))

    # --- slide 5: empty ---
    prs.slides.add_slide(blank)

    path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(path))
    freeze_zip(path)


def _group_shapes(slide, shapes) -> None:
    """Wrap existing shapes in a ``<p:grpSp>``.

    python-pptx cannot create groups, and a deck without one would let a
    converter that never recurses into groups pass its tests and then lose
    text on the real lecture slides.
    """
    from pptx.oxml.ns import qn

    tree = slide.shapes._spTree
    grp = tree.makeelement(qn("p:grpSp"), {})

    nv = tree.makeelement(qn("p:nvGrpSpPr"), {})
    cnv = tree.makeelement(qn("p:cNvPr"), {"id": "900", "name": "Gruppe 900"})
    nv.append(cnv)
    nv.append(tree.makeelement(qn("p:cNvGrpSpPr"), {}))
    nv.append(tree.makeelement(qn("p:nvPr"), {}))
    grp.append(nv)

    # A group needs a transform, and its child offset must match its own or
    # PowerPoint renders the children somewhere unexpected.
    grp_spPr = tree.makeelement(qn("p:grpSpPr"), {})
    xfrm = tree.makeelement(qn("a:xfrm"), {})
    for tag, attrs in (("a:off", {"x": "457200", "y": "1463040"}),
                       ("a:ext", {"cx": "3657600", "cy": "1828800"}),
                       ("a:chOff", {"x": "457200", "y": "1463040"}),
                       ("a:chExt", {"cx": "3657600", "cy": "1828800"})):
        xfrm.append(tree.makeelement(qn(tag), attrs))
    grp_spPr.append(xfrm)
    grp.append(grp_spPr)

    for shape in shapes:
        tree.remove(shape._element)
        grp.append(shape._element)
    tree.append(grp)


def _png_bytes_path(tmp_dir: Path) -> Path:
    """A tiny valid PNG on disk, for the image-only slide."""
    png = tmp_dir / "_fixture_pixel.png"
    if not png.exists():
        png.parent.mkdir(parents=True, exist_ok=True)
        import pymupdf
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 40))
        pix.set_rect(pix.irect, (180, 180, 220))
        pix.save(str(png))
    return png


# --------------------------------------------------------------------------
# XML / JSONL / DOCX / XLSX fixtures
# --------------------------------------------------------------------------

JATS = """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink" article-type="research-article">
  <front>
    <article-meta>
      <title-group>
        <article-title>Invented susceptibility patterns in clinical isolates</article-title>
      </title-group>
      <abstract>
        <p>{abstract}</p>
      </abstract>
    </article-meta>
  </front>
  <body>
    <sec id="s1">
      <title>Introduction</title>
      <p>{p1}</p>
      <p>{p2}</p>
    </sec>
    <sec id="s2">
      <title>Materials and methods</title>
      <p>{p3}</p>
      <table-wrap id="t1">
        <label>Table 1</label>
        <caption><p>Minimum inhibitory concentrations of the tested agents.</p></caption>
        <table>
          <thead><tr><th>Strain</th><th>Agent</th><th>MIC</th></tr></thead>
          <tbody>
            <tr><td>E. coli</td><td>Ampicillin</td><td>8</td></tr>
            <tr><td>S. aureus</td><td>Ampicillin</td><td>0.5</td></tr>
          </tbody>
        </table>
      </table-wrap>
      <fig id="f1">
        <label>Figure 1</label>
        <caption><p>Distribution of recorded inhibition diameters.</p></caption>
      </fig>
    </sec>
  </body>
  <back>
    <ref-list>
      <title>References</title>
      <ref id="r1"><mixed-citation>Musterfrau A. Invented Journal. 2019;4:11-18.</mixed-citation></ref>
      <ref id="r2"><mixed-citation>Beispiel B. Another Invented Source. 2021;7:3-9.</mixed-citation></ref>
    </ref-list>
  </back>
</article>
"""

JATS_MINIMAL = """<?xml version="1.0" encoding="UTF-8"?>
<article>
  <front><article-meta><title-group>
    <article-title>A record with a title and nothing else</article-title>
  </title-group></article-meta></front>
</article>
"""


def write_xml(dest: Path) -> None:
    (dest / "pub_jats.xml").write_text(
        JATS.format(abstract=EN_PARAS[0], p1=EN_PARAS[1], p2=DE_PARAS[0], p3=EN_PARAS[2]),
        encoding="utf-8", newline="\n")
    (dest / "pub_jats_minimal.xml").write_text(
        JATS_MINIMAL, encoding="utf-8", newline="\n")
    # Not well-formed: an unclosed tag. Must give status=error, not a crash.
    (dest / "pub_broken.xml").write_text(
        '<?xml version="1.0"?>\n<article><front><title>unclosed\n',
        encoding="utf-8", newline="\n")


def write_jsonl(path: Path) -> None:
    """abstracts.jsonl, matching the real field names plus the awkward records.

    The field names of the real file: rec_id, doi, pmid, title, year,
    journal, abstract.
    """
    records = [
        {"rec_id": "R0001", "doi": "10.9999/invented.2019.001", "pmid": "30000001",
         "title": "Invented susceptibility patterns in clinical isolates",
         "year": 2019, "journal": "Invented Journal", "abstract": EN_PARAS[0]},
        {"rec_id": "R0002", "doi": "10.9999/invented.2020.002", "pmid": "30000002",
         "title": "Ein erfundener Beitrag zur Resistenzlage",
         "year": 2020, "journal": "Erfundene Zeitschrift", "abstract": DE_PARAS[1]},
        # Empty abstract: status=empty, not an error and not a dropped line.
        {"rec_id": "R0003", "doi": "10.9999/invented.2021.003", "pmid": "30000003",
         "title": "A record with no abstract", "year": 2021,
         "journal": "Invented Journal", "abstract": ""},
        # Abstract missing entirely, which is not the same as empty.
        {"rec_id": "R0004", "title": "A record with no abstract field",
         "year": 2021, "journal": "Invented Journal"},
    ]
    lines = [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in records]
    # A malformed line in the middle. Must be counted and skipped, and must not
    # shift the line numbers of everything after it.
    lines.insert(2, '{"rec_id": "R9999", "abstract": "truncated'
                    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_imm_manifest(path: Path) -> None:
    """metadata/manifest.csv: the join source, with its allow-listed columns.

    Only status, fulltext_kind, fulltext_source, license, oa_status, year and
    doctype may be reported from this file. It carries more than that in
    reality; the fixture carries a title column precisely so a test can prove
    the reporting code never touches it.
    """
    rows = [
        "rec_id,title,status,fulltext_kind,fulltext_source,license,oa_status,year,doctype",
        "R0001,Invented susceptibility patterns,retrieved,xml,europepmc,cc-by,gold,2019,research-article",
        "R0002,Ein erfundener Beitrag,retrieved,pdf,publisher,none,closed,2020,research-article",
        "R0003,A record with no abstract,abstract_only,,,,green,2021,research-article",
        "R0004,A record with no abstract field,not_retrieved,,,,closed,2021,review",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")


def write_docx(path: Path) -> None:
    """Paragraphs and a table in document order. The SDS phrase lists are this
    shape: mostly table, and the table is the content rather than a decoration."""
    from docx import Document

    doc = Document()
    doc.add_heading("R- und S-Saetze", level=1)
    doc.add_paragraph(DE_PARAS[0])
    table = doc.add_table(rows=3, cols=2)
    data = [["Code", "Bedeutung"],
            ["H225", "Fluessigkeit und Dampf leicht entzuendbar"],
            ["H319", "Verursacht schwere Augenreizung"]]
    for r, row in enumerate(data):
        for c, val in enumerate(row):
            table.cell(r, c).text = val
    doc.add_paragraph(EN_PARAS[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    freeze_zip(path)


def write_xlsx(path: Path) -> None:
    """Two sheets, so the one-table-block-per-sheet rule has something to do.

    The second sheet is mostly numeric, like the real chemical stock lists, and
    includes an empty cell: a gap in a safety data sheet table is information,
    and linearization must not close it up.
    """
    from datetime import datetime

    from openpyxl import Workbook

    wb = Workbook()
    # openpyxl writes the current time into docProps/core.xml, which is file
    # CONTENT and so survives freeze_zip. Pin it, or every regeneration is a
    # binary diff.
    stamp = datetime(*FIXED_ZIP_DATE)
    wb.properties.created = stamp
    wb.properties.modified = stamp
    wb.properties.creator = "corpus_pipeline fixtures"
    wb.properties.lastModifiedBy = "corpus_pipeline fixtures"
    ws1 = wb.active
    ws1.title = "Bestand"
    for row in [["Stoff", "CAS", "Menge"],
                ["Ethanol", "64-17-5", 12],
                ["Ampicillin", "69-53-4", None],
                ["Natriumchlorid", "7647-14-5", 40]]:
        ws1.append(row)
    ws2 = wb.create_sheet("Messwerte")
    for row in [["Stamm", "MHK", "Datum"],
                ["E. coli", 8, "2019-04-01"],
                ["S. aureus", 0.5, "2019-04-02"]]:
        ws2.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(path))
    freeze_zip(path)


def write_legacy(path: Path) -> None:
    """A .doc that is not a .doc. Counted as legacy, never opened, never an
    error -- none of these are in scope."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)


def write_text(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------
# the tree
# --------------------------------------------------------------------------


def build(dest: Path = DEST_DEFAULT, clean: bool = True) -> Path:
    """Build the whole fixture corpus. Returns the destination."""
    dest = Path(dest)
    if clean and dest.exists():
        # Everything except PRESERVE, which holds the one fixture that cannot
        # be regenerated byte-for-byte (see write_encrypted_pdf).
        keep = {dest / rel: (dest / rel).read_bytes()
                for rel in PRESERVE if (dest / rel).exists()}
        shutil.rmtree(dest)
        for path, data in keep.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    dest.mkdir(parents=True, exist_ok=True)

    # --- IMM_Publication: pdf/ + xml/ + abstracts.jsonl in scope ----------
    imm = dest / "IMM_Publication"
    write_two_column_pdf(imm / "pdf" / "pub_two_column.pdf")
    write_hyphenation_pdf(imm / "pdf" / "pub_hyphenation.pdf")
    write_image_only_pdf(imm / "pdf" / "pub_image_only.pdf")
    write_corrupt_pdf(imm / "pdf" / "pub_corrupt.pdf")
    write_xml(_mk(imm / "xml"))
    write_jsonl(imm / "abstracts.jsonl")
    write_imm_manifest(imm / "metadata" / "manifest.csv")
    # Out of scope by folder policy: neither pdf/, xml/ nor abstracts.jsonl.
    write_text(imm / "notes" / "scratch.txt", "Out of scope by subtree policy.\n")

    # --- Lecture_Slides ----------------------------------------------------
    slides = dest / "Lecture_Slides"
    write_pptx(slides / "deck_mixed.pptx")
    write_legacy(slides / "deck_legacy.ppt")

    # --- Data Safety Sheets ------------------------------------------------
    sds = dest / "Data Safety Sheets"
    write_sds_pdf(sds / "sds_german.pdf", "de")
    write_sds_pdf(sds / "sds_english.pdf", "en")
    write_sds_pdf(sds / "sds_no_sections.pdf", "none")
    write_encrypted_pdf(sds / "sds_encrypted.pdf")
    write_image_only_pdf(sds / "sds_scanned.pdf")
    write_docx(sds / "phrases.docx")          # auxiliary
    write_xlsx(sds / "inventory.xlsx")        # auxiliary

    # --- the six inventory-only folders ------------------------------------
    # Small but not empty: the inventory has to count them, and the six-folder
    # row in the Data chapter is produced from exactly this walk.
    write_docx(dest / "SOP" / "sop_01.docx")
    write_xlsx(dest / "SOP" / "sop_values.xlsx")
    write_legacy(dest / "SOP" / "sop_legacy.doc")
    write_docx(dest / "QM Handbuch" / "qm_01.docx")
    # Missing the second "i", exactly as on disk.
    write_docx(dest / "Publkationen Handbuch MOL" / "mol_01.docx")
    write_sds_pdf(dest / "Packungsbeilagen Bakteriologie" / "pb_01.pdf", "de")
    write_sds_pdf(dest / "Packungsbeilagen Serologie" / "ps_01.pdf", "de")
    write_docx(dest / "Eintrittsdokumente" / "onboarding.docx")

    # The scratch PNG the image-only slide needed; not part of the corpus.
    for stray in dest.rglob("_fixture_pixel.png"):
        stray.unlink()

    return dest


def _mk(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


if __name__ == "__main__":
    out = build(Path(sys.argv[1]) if len(sys.argv) > 1 else DEST_DEFAULT)
    n = sum(1 for _ in out.rglob("*") if _.is_file())
    print(f"fixture corpus: {n} files under {out}")
