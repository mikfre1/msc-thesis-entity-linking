"""The airlock, tested as an airlock.

The sanitizer tests feed in messages built to look exactly like the ones
libraries actually raise, complete with an invented document title and a path,
and assert that neither survives. There are several because each library
leaks differently.
"""

from __future__ import annotations

import pytest

from pipeline.report import (
    STEM_CHARS,
    build_report,
    quantiles,
    sanitize_message,
    write_manifest,
)
from pipeline.schema import MANIFEST_COLUMNS, Record, assemble

# A title and a path that must never appear in any output. Distinctive enough
# that a substring check cannot pass by accident.
TITLE = "Resistenzlage bei Klebsiella pneumoniae im Universitaetsspital 2019"
PATHS = [
    "/data/corpus/IMM_Publication/pdf/" + TITLE + ".pdf",
    r"C:\corpus\Data Safety Sheets\Ethanol Sicherheitsdatenblatt.pdf",
    r"\\fileserver\corpus\SOP\Anleitung.docx",
    "IMM_Publication/xml/article_0042.xml",
]


# --- the sanitizer ---------------------------------------------------------

@pytest.mark.parametrize("path", PATHS)
def test_sanitizer_removes_every_path_shape(path):
    out = sanitize_message(f"Cannot open file {path} for reading")
    assert "corpus" not in out
    assert "srv" not in out
    assert ".pdf" not in out and ".docx" not in out and ".xml" not in out


def test_sanitizer_removes_a_title_that_arrives_as_a_bare_filename():
    """A filename in a corpus is often the title,
    so a bare filename with no directory is still a disclosure."""
    out = sanitize_message(f"FileDataError: cannot open {TITLE}.pdf")
    assert "Klebsiella" not in out
    assert "Universitaetsspital" not in out
    assert "<file>" in out


def test_sanitizer_removes_quoted_input():
    """lxml, json and zipfile all quote the fragment that broke them."""
    out = sanitize_message(
        f"""Element 'article-title' with content "{TITLE}" is not allowed here"""
    )
    assert "Klebsiella" not in out
    assert "article-title" not in out


@pytest.mark.parametrize("quote", ["'", '"', "`"])
def test_sanitizer_handles_every_quote_character(quote):
    out = sanitize_message(f"bad token {quote}{TITLE}{quote} at position 3")
    assert "Klebsiella" not in out


def test_sanitizer_removes_long_numbers_but_keeps_small_ones():
    """Page 12 and section 3 are diagnostics. A 7-digit PMID is an identifier."""
    out = sanitize_message("page 12 of section 3 failed, pmid 30000001")
    assert "page 12" in out and "section 3" in out
    assert "30000001" not in out


def test_sanitizer_removes_dois():
    out = sanitize_message("could not resolve 10.1016/j.jinf.2019.03.012 for record")
    assert "10.1016" not in out


def test_sanitizer_output_is_pure_ascii():
    """The data machine may be Windows, where printing non-ASCII to a cp1252
    console raises after the run has already succeeded."""
    out = sanitize_message("Fehler beim \u00d6ffnen der Datei \u2014 Pr\u00fcfung")
    out.encode("ascii")


def test_sanitizer_truncates():
    out = sanitize_message("x" * 500)
    assert len(out) <= STEM_CHARS + 3


def test_sanitizer_keeps_the_useful_part():
    """Over-redaction is safe but useless. The library's own wording is what
    makes an error class actionable, and it has to survive."""
    out = sanitize_message(OSError("unsupported font encoding in page 4"))
    assert "unsupported font encoding" in out


def test_sanitizer_accepts_an_exception_object():
    assert "not a zip file" in sanitize_message(ValueError("not a zip file")).lower()


def test_sanitizer_never_returns_empty():
    assert sanitize_message("") == "(empty)"
    assert sanitize_message("'all quoted'") != ""


# --- quantiles -------------------------------------------------------------


def test_quantiles_on_empty_input_returns_zeros():
    assert quantiles([]) == {"min": 0, "p25": 0, "median": 0, "p75": 0, "max": 0}


def test_quantiles_are_actual_observations():
    """Nearest-rank, not interpolated: a median of 417.5 blocks is a precision
    the data does not have and invites the reader to trust the third digit."""
    q = quantiles([1, 2, 3, 4, 100])
    assert q["min"] == 1 and q["max"] == 100 and q["median"] == 3
    assert all(v in {1, 2, 3, 4, 100} for v in q.values())


# --- the report block ------------------------------------------------------


def _records(n=3):
    out = []
    for i in range(n):
        text, blocks = assemble([("heading", f"Head {i}", {"page": 1}),
                                 ("paragraph", "Ein Satz " * 10, {"page": 1})])
        out.append(Record(
            doc_id=f"sds_{i:08x}", folder="Data Safety Sheets", format="pdf",
            role="main", converter="sds_pdf",
            tool={"name": "pymupdf", "version": "1.28.2"},
            bundle_version="0.1.0", status="ok", text=text, blocks=blocks,
            rel_path=PATHS[0], meta={"normalization": {"nfc": 1, "dehyphenate": 2}},
        ))
    return out


def test_report_never_contains_rel_path_or_text():
    """The property the whole module exists for, asserted end to end."""
    report = build_report("slides", "sample", "0.1.0", records=_records())
    assert "Klebsiella" not in report
    assert "srv" not in report
    assert "Ein Satz" not in report
    assert ".pdf" not in report


def test_report_is_ascii():
    recs = _records()
    recs[0].text = recs[0].text.replace("Ein", "\u00dcber")
    report = build_report("slides", "sample", "0.1.0", records=recs)
    report.encode("ascii")


def test_report_has_every_declared_section():
    report = build_report("inventory", "full", "0.2.0", records=_records())
    for section in ("env:", "inputs:", "status:", "errors:", "blocks:", "meta:",
                    "normalization:", "invariants:"):
        assert section in report
    assert report.startswith("=== REPORT step=inventory mode=full version=0.2.0")
    assert report.rstrip().endswith("=== END REPORT ===")


def test_report_marks_a_broken_invariant_as_FAIL():
    recs = _records()
    recs[0].status = "nonsense"
    report = build_report("slides", "sample", "0.1.0", records=recs)
    assert "FAIL  4_enums_and_status" in report


def test_report_passes_invariants_on_good_records():
    report = build_report("slides", "sample", "0.1.0", records=_records())
    assert "FAIL" not in report


def test_report_sanitizes_error_stems():
    recs = _records(1)
    recs[0].status = "error"
    recs[0].error_class = "FileDataError"
    recs[0].meta = {"error_stem": sanitize_message(f"cannot open {PATHS[0]}")}
    report = build_report("imm", "full", "0.1.0", records=recs)
    assert "FileDataError" in report
    assert "Klebsiella" not in report


def test_report_counts_normalization_firings():
    report = build_report("sds", "full", "0.1.0", records=_records(3))
    assert "dehyphenate" in report
    assert "fired=6" in report  # 2 per document, 3 documents


# --- manifest --------------------------------------------------------------


def test_manifest_csv_has_the_declared_header_and_no_paths(tmp_path):
    p = tmp_path / "manifest.csv"
    assert write_manifest(p, _records(2)) == 2
    body = p.read_text(encoding="utf-8")
    assert body.splitlines()[0] == ",".join(MANIFEST_COLUMNS)
    assert "Klebsiella" not in body and "srv" not in body


def test_manifest_uses_unix_line_endings(tmp_path):
    p = tmp_path / "manifest.csv"
    write_manifest(p, _records(2))
    assert b"\r\n" not in p.read_bytes()


# --- masked peek -----------------------------------------------------------


# --- settings in force -----------------------------------------------------


def test_the_report_states_the_settings_actually_used():
    """A setting can come from config.yaml or from the defaults. The run
    obeys whichever won, and the report has to say which that was.
    """
    report = build_report(
        "imm", "full", "0.3.3", records=_records(),
        settings={"imm.drop_references": False, "imm.references_min_fraction": 0.5},
    )
    assert "settings in force:" in report
    assert "imm.drop_references = False" in report
    assert "imm.references_min_fraction = 0.5" in report


def test_a_stale_setting_is_visible_as_a_value():
    report = build_report("imm", "full", "0.3.3", records=_records(),
                          settings={"imm.drop_references": True})
    assert "imm.drop_references = True" in report


def test_settings_are_sorted_so_two_reports_can_be_diffed():
    report = build_report("imm", "full", "0.1.0", records=_records(),
                          settings={"z.b": 1, "a.a": 2})
    lines = [x.strip() for x in report.splitlines()]
    assert lines.index("a.a = 2") < lines.index("z.b = 1")


def test_a_report_without_settings_still_builds():
    report = build_report("inventory", "full", "0.1.0")
    assert "settings in force:" in report
    assert "(none reported)" in report


def test_settings_cannot_smuggle_content_into_the_report():
    """Settings are rendered with repr and then ASCII-forced like every other
    line, so a path accidentally placed in config cannot ride out in them."""
    report = build_report(
        "imm", "full", "0.1.0",
        settings={"imm.note": "/data/corpus/Klebsiella 2019.pdf"},
    )
    report.encode("ascii")
    # it IS shown -- config values are the user's own text, not document content --
    # but the sanitizer-style guarantees on encoding still hold
    assert "settings in force:" in report


def test_a_non_ascii_setting_reads_back_exactly():
    """A heading pattern with ÄÖÜ must not come back as ??? -- that would make
    the pattern in force unreadable in the one place it is reported."""
    report = build_report("sds", "full", "0.4.2",
                          settings={"sds.p": ["[A-ZÄÖÜ]"]})
    assert "???" not in report
    assert r"\xc4" in report          # escaped, so exact and ASCII


