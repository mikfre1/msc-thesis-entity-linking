"""The three IMM_Publication converters.

The PDF tests carry the most weight. Column order and furniture removal are
both heuristics on geometry, and both fail silently: a mis-ordered two-column
page is still fluent-looking text, and over-eager header stripping removes
prose that nobody counts.
"""

from __future__ import annotations

import pytest

from pipeline.config import DEFAULTS
from pipeline.converters import route
from pipeline.schema import validate_record


class Cfg:
    normalize_rules = DEFAULTS["normalize"]

    def __init__(self, **imm):
        self.imm = imm

    def get(self, *keys, default=None):
        if keys[:1] == ("imm",) and keys[1] in self.imm:
            return self.imm[keys[1]]
        node = DEFAULTS
        for k in keys:
            if isinstance(node, dict) and k in node:
                node = node[k]
            else:
                return default
        return node


def convert(path, rel_path, ext, **imm):
    out = route("IMM_Publication", ext).convert(
        path=path, folder="IMM_Publication", rel_path=rel_path,
        cfg=Cfg(**imm), bundle_version="test", source_hash="h")
    return out


@pytest.fixture
def imm(corpus):
    return corpus / "IMM_Publication"


def blocks_of(rec, btype):
    return [b for b in rec.blocks if b.type == btype]


def text_of(rec, btype):
    return " ".join(b.text_of(rec.text) for b in blocks_of(rec, btype))


# ===========================================================================
# imm_xml
# ===========================================================================


@pytest.fixture
def jats(imm):
    return convert(imm / "xml" / "pub_jats.xml", "xml/pub_jats.xml", ".xml")


def test_xml_record_is_valid(jats):
    assert jats.status == "ok"
    assert validate_record(jats) == []


def test_jats_maps_each_element_to_its_block_type(jats):
    types = {b.type for b in jats.blocks}
    assert {"heading", "abstract", "paragraph", "table", "caption"} <= types


def test_article_title_is_the_first_heading(jats):
    first = jats.blocks[0]
    assert first.type == "heading"
    assert first.locator["role"] == "article-title"
    assert "Invented susceptibility" in first.text_of(jats.text)


def test_every_block_carries_an_xpath(jats):
    """The locator that makes an offset traceable back into the source. It is
    why lxml is a dependency at all -- xml.etree has only a subset of XPath."""
    for b in jats.blocks:
        assert b.locator.get("xpath", "").startswith("/article")


def test_xpaths_actually_resolve(jats, imm):
    """A locator nobody can follow is decoration."""
    from lxml import etree

    tree = etree.parse(str(imm / "xml" / "pub_jats.xml"))
    for b in jats.blocks:
        assert tree.xpath(b.locator["xpath"]), b.locator["xpath"]


def test_reference_list_is_kept_by_default_and_labelled(jats):
    """Extraction stays faithful, filtering moves downstream. Keeping the text is only useful if the text stays
    distinguishable, so every reference carries its own locator."""
    assert "Musterfrau" in jats.text
    assert jats.meta["references_in_file"] == 2
    assert jats.meta["references_dropped"] == 0

    refs = [b for b in jats.blocks
            if b.locator.get("section") == "references"]
    assert len(refs) == 2
    assert all(b.type == "list_item" for b in refs)
    assert "Musterfrau" in refs[0].text_of(jats.text)


def test_references_can_still_be_dropped(imm):
    rec = convert(imm / "xml" / "pub_jats.xml", "xml/pub_jats.xml", ".xml",
                  drop_references=True)
    assert "Musterfrau" not in rec.text
    assert rec.meta["references_dropped"] == 2
    assert not [b for b in rec.blocks
                if b.locator.get("section") == "references"]


def test_table_becomes_a_table_block_with_row_structure(jats):
    table = blocks_of(jats, "table")[0].text_of(jats.text)
    assert table.splitlines()[0] == "Strain | Agent | MIC"
    assert "E. coli | Ampicillin | 8" in table


def test_table_caption_is_separate_from_the_table(jats):
    """The caption is prose describing the grid; merging them would put a
    sentence and a column header in the same linearized row."""
    captions = [b.text_of(jats.text) for b in blocks_of(jats, "caption")]
    assert any("Minimum inhibitory concentrations" in c for c in captions)
    assert not any("Strain | Agent" in c for c in captions)


def test_figure_caption_is_captured(jats):
    captions = [b.text_of(jats.text) for b in blocks_of(jats, "caption")]
    assert any("inhibition diameters" in c for c in captions)


def test_inline_markup_does_not_truncate_a_paragraph(imm, tmp_path):
    """<p>Growth of <italic>E. coli</italic> was measured</p>: reading .text
    rather than itertext would return "Growth of " and silently lose the
    organism name, which is the one thing in the sentence that matters."""
    p = tmp_path / "inline.xml"
    p.write_text(
        '<?xml version="1.0"?><article><body><sec><title>S</title>'
        '<p>Growth of <italic>Escherichia coli</italic> was measured here.</p>'
        "</sec></body></article>", encoding="utf-8")
    rec = convert(p, "xml/inline.xml", ".xml")
    body = text_of(rec, "paragraph")
    assert "Escherichia coli" in body
    assert "was measured here" in body


def test_a_title_only_article_still_produces_a_record(imm):
    rec = convert(imm / "xml" / "pub_jats_minimal.xml",
                  "xml/pub_jats_minimal.xml", ".xml")
    assert rec.status == "ok"
    assert rec.n_blocks == 1


def test_malformed_xml_is_an_error_record_not_an_exception(imm):
    rec = convert(imm / "xml" / "pub_broken.xml", "xml/pub_broken.xml", ".xml")
    assert rec.status == "error"
    assert rec.error_class == "XMLSyntaxError"
    assert "pub_broken" not in rec.meta["error_stem"]


def test_non_jats_xml_falls_back_rather_than_producing_nothing(tmp_path):
    """An empty document looks like a broken converter. A flavour label and
    some text is an honest "this was not what we expected"."""
    p = tmp_path / "other.xml"
    p.write_text(
        '<?xml version="1.0"?><report><section>Ein Befund zu Escherichia coli.'
        "</section></report>", encoding="utf-8")
    rec = convert(p, "xml/other.xml", ".xml")
    assert rec.status == "ok"
    assert rec.meta["flavour"] == "generic"
    assert "Escherichia coli" in rec.text


def test_xml_parser_does_not_resolve_entities(tmp_path):
    """Entity expansion on publisher XML is a denial-of-service and a
    file-disclosure vector. defusedxml exists for this reason; these two parser
    flags are what buy XPath without giving that protection up."""
    p = tmp_path / "bomb.xml"
    p.write_text(
        '<?xml version="1.0"?>'
        '<!DOCTYPE article [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        "<article><body><sec><p>&xxe;</p></sec></body></article>",
        encoding="utf-8")
    rec = convert(p, "xml/bomb.xml", ".xml")
    assert "root:" not in rec.text
    assert "/etc/passwd" not in rec.text


# ===========================================================================
# imm_pdf
# ===========================================================================


@pytest.fixture
def two_col(imm):
    return convert(imm / "pdf" / "pub_two_column.pdf",
                   "pdf/pub_two_column.pdf", ".pdf")


def test_pdf_record_is_valid(two_col):
    assert two_col.status == "ok"
    assert validate_record(two_col) == []


def test_two_column_pages_are_detected(two_col):
    assert two_col.meta["pages_two_column"] == 3
    assert two_col.meta["n_pages"] == 4


def test_columns_are_read_down_not_across(two_col):
    """The failure this exists to prevent: get_text(sort=True) orders by
    (y, x), so a two-column page interleaves band by band and the output
    alternates between two unrelated sentences for the length of the page."""
    page1 = [b.text_of(two_col.text) for b in two_col.blocks
             if b.locator["page"] == 1]
    assert len(page1) == 6
    # left column is English, right column is German; all of one then all of
    # the other, never alternating
    languages = ["en" if "the" in t or "was" in t else "de" for t in page1]
    assert languages == ["en", "en", "en", "de", "de", "de"], languages


def test_running_header_and_footer_are_removed(two_col):
    assert "Institute of Medical Microbiology" not in two_col.text
    assert "Confidential draft" not in two_col.text
    assert two_col.meta["furniture_lines_removed"] > 0


def test_furniture_removal_does_not_eat_body_text(two_col):
    """The regression this test exists for.

    The fixture's body text starts at y=70 on an 842pt page, inside the 12%
    top margin, and repeats on every page. Before block-size bounding, the
    first paragraph of BOTH columns was classified as a running header and
    removed -- 3 pages x 2 columns of real prose, silently.
    """
    assert "Susceptibility of the recovered isolates" in two_col.text
    assert "Die Empfindlichkeit der isolierten" in two_col.text
    body = [b for b in two_col.blocks
            if not b.locator.get("after_references")]
    assert len(body) == 18                 # 3 pages x 2 columns x 3 paragraphs


def test_a_short_document_has_nothing_stripped(imm):
    """Below four pages, frequency means nothing and stripping is guesswork."""
    rec = convert(imm / "pdf" / "pub_hyphenation.pdf",
                  "pdf/pub_hyphenation.pdf", ".pdf")
    assert rec.meta["furniture_patterns"] == 0
    assert rec.meta["furniture_lines_removed"] == 0


def test_pdf_references_are_kept_and_marked(two_col):
    """Kept in the text, and every block from the heading onwards carries
    ``after_references`` so the recogniser can exclude them by locator instead
    of the corpus being extracted twice."""
    assert two_col.meta["references_heading_page"] == 4
    assert two_col.meta["references_dropped"] is False
    assert "Musterfrau" in two_col.text

    marked = [b for b in two_col.blocks if b.locator.get("after_references")]
    assert marked
    assert any("Musterfrau" in b.text_of(two_col.text) for b in marked)


def test_the_heading_is_located_even_when_references_are_kept(two_col):
    """The cut position is still computed; it is used as a label rather than a
    knife. Without it there would be nothing to mark."""
    assert two_col.meta["references_page_fraction"] == 1.0
    assert two_col.meta["chars_after_references"] > 0


def test_pdf_references_can_still_be_dropped(imm):
    rec = convert(imm / "pdf" / "pub_two_column.pdf",
                  "pdf/pub_two_column.pdf", ".pdf", drop_references=True)
    assert "Musterfrau" not in rec.text
    assert rec.meta["references_dropped"] is True
    assert not [b for b in rec.blocks if b.locator.get("after_references")]


@pytest.mark.parametrize("heading", [
    "References", "REFERENCES", "Bibliography", "Literatur",
    "Literaturverzeichnis", "Quellen", "6. References", "References:",
])
def test_reference_headings_in_both_languages(heading):
    from pipeline.converters.imm_pdf import _is_references_heading
    assert _is_references_heading(heading)


@pytest.mark.parametrize("not_heading", [
    "As discussed in the references section, the method was adapted from",
    "Referenzwerte fuer die Bestimmung",
    "The reference strain was included on every plate as a control",
])
def test_a_sentence_mentioning_references_does_not_truncate_the_paper(not_heading):
    """Truncating a paper at the word "references" in running prose would
    silently discard its entire results section."""
    from pipeline.converters.imm_pdf import _is_references_heading
    assert not _is_references_heading(not_heading)


def test_dehyphenation_works_through_the_pdf_path(imm):
    rec = convert(imm / "pdf" / "pub_hyphenation.pdf",
                  "pdf/pub_hyphenation.pdf", ".pdf")
    assert "Staphylococcus" in rec.text
    assert "Resistenz" in rec.text
    assert "Blut- und" in rec.text          # German ellipsis survives
    assert "Identifikation" in rec.text     # ligature expanded


def test_an_image_only_pdf_is_empty_and_flagged_scanned(imm):
    rec = convert(imm / "pdf" / "pub_image_only.pdf",
                  "pdf/pub_image_only.pdf", ".pdf")
    assert rec.status == "empty"
    assert rec.meta["likely_scanned"] is True
    assert rec.meta["images"] == 1
    assert rec.error_class is None


def test_a_corrupt_pdf_is_an_error_record(imm):
    rec = convert(imm / "pdf" / "pub_corrupt.pdf", "pdf/pub_corrupt.pdf", ".pdf")
    assert rec.status == "error"
    assert rec.error_class
    assert "pub_corrupt" not in rec.meta["error_stem"]


def test_encryption_is_detected_by_the_flag_that_survives(corpus):
    """PyMuPDF clears is_encrypted after authenticating with the empty user
    password, so it reports False for every encrypted safety sheet.
    metadata["encryption"] is the one that survives."""
    rec = route("IMM_Publication", ".pdf").convert(
        path=corpus / "Data Safety Sheets" / "sds_encrypted.pdf",
        folder="IMM_Publication", rel_path="pdf/enc.pdf",
        cfg=Cfg(), bundle_version="t", source_hash="h")
    assert rec.meta["encrypted"] is True
    assert rec.status == "ok"


def test_pdf_is_deterministic(imm):
    a = convert(imm / "pdf" / "pub_two_column.pdf", "pdf/pub_two_column.pdf", ".pdf")
    b = convert(imm / "pdf" / "pub_two_column.pdf", "pdf/pub_two_column.pdf", ".pdf")
    assert a.to_json() == b.to_json()


# ===========================================================================
# imm_jsonl
# ===========================================================================


@pytest.fixture
def abstracts(imm):
    return convert(imm / "abstracts.jsonl", "abstracts.jsonl", ".jsonl")


def test_jsonl_returns_one_record_per_line(abstracts):
    """The only converter that returns a list: many records from one file."""
    assert isinstance(abstracts, list)
    assert len(abstracts) == 4          # 5 lines, 1 malformed


def test_every_jsonl_record_is_valid(abstracts):
    for rec in abstracts:
        assert validate_record(rec) == []


def test_records_share_a_file_id_but_differ_in_doc_id(abstracts):
    """Invariant 5 joins on file_id, so a container expanding must not look
    like missing files."""
    assert len({r.meta["file_id"] for r in abstracts}) == 1
    assert len({r.doc_id for r in abstracts}) == len(abstracts)


def test_each_record_has_one_abstract_block(abstracts):
    with_text = [r for r in abstracts if r.status == "ok"]
    for rec in with_text:
        assert [b.type for b in rec.blocks] == ["abstract"]


def test_a_malformed_line_is_counted_and_skipped(abstracts):
    assert abstracts[0].meta["malformed_lines"] == 1


def test_a_malformed_line_does_not_renumber_the_records_after_it(abstracts):
    """record_index is the line number and feeds doc_id, so a shift would
    silently change hundreds of ids between runs."""
    lines = [r.meta["line"] for r in abstracts]
    assert lines == [1, 2, 4, 5]        # line 3 is the malformed one


def test_an_empty_abstract_is_empty_not_an_error(abstracts):
    empty = [r for r in abstracts if r.status == "empty"]
    assert len(empty) == 2              # "" and the missing field
    assert all(r.error_class is None for r in empty)
    assert all(r.text == "" for r in empty)


def test_the_text_field_that_was_used_is_reported(abstracts):
    """A JSON key is schema, not content, and "did we read the right field?"
    is unanswerable without it."""
    assert abstracts[0].meta["text_field"] == "abstract"
    assert abstracts[0].meta["text_field_usage"] == {"abstract": 2}


def test_an_unexpected_field_name_is_probed_not_assumed(tmp_path):
    """A schema change under a hard-coded key gives only empty documents and no
    error, which is the failure mode that costs a day."""
    p = tmp_path / "a.jsonl"
    p.write_text('{"rec_id":"X1","abstractText":"Ein Befund zu E. coli."}\n',
                 encoding="utf-8")
    recs = convert(p, "abstracts.jsonl", ".jsonl")
    assert recs[0].status == "ok"
    assert recs[0].meta["text_field"] == "abstractText"


def test_the_join_key_is_captured_but_never_reportable(abstracts):
    """A deduplication needs it to match an abstract to the full text of the same
    article. A DOI identifies a specific paper, so it is handled like
    rel_path: data machine only."""
    assert abstracts[0].join_key == "R0001"
    row = abstracts[0].manifest_row()
    assert not any("R0001" in str(v) for v in row.values())


def test_a_record_with_no_identity_is_still_converted(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"abstract":"Text ohne Kennung."}\n', encoding="utf-8")
    recs = convert(p, "abstracts.jsonl", ".jsonl")
    assert recs[0].status == "ok"
    assert recs[0].join_key == ""
    assert recs[0].meta["has_join_key"] is False


def test_jsonl_line_numbers_are_the_locator(abstracts):
    ok = [r for r in abstracts if r.status == "ok"]
    for rec in ok:
        assert rec.blocks[0].locator == {"line": rec.meta["line"]}


def test_an_unreadable_file_is_one_error_record(tmp_path):
    recs = convert(tmp_path / "missing.jsonl", "abstracts.jsonl", ".jsonl")
    assert len(recs) == 1
    assert recs[0].status == "error"


# ===========================================================================
# metadata/manifest.csv -- the join source
# ===========================================================================


@pytest.fixture
def manifest_rows(imm):
    from pipeline.imm_manifest import read_manifest
    return read_manifest(imm / "metadata" / "manifest.csv")


def test_only_allow_listed_columns_are_loaded(manifest_rows):
    """The fixture carries a `title` column on purpose. It must not be read --
    dropped at read time, so a column never in memory cannot be reported by
    accident."""
    from pipeline.imm_manifest import REPORTABLE_COLUMNS

    assert manifest_rows
    for row in manifest_rows:
        assert set(row) == set(REPORTABLE_COLUMNS)
        assert "title" not in row


def test_the_refused_columns_are_named_so_the_choice_is_visible(imm):
    from pipeline.imm_manifest import assert_no_extra_columns

    extra = assert_no_extra_columns(imm / "metadata" / "manifest.csv")
    assert "title" in extra
    assert "rec_id" in extra


def test_no_title_reaches_the_summary(manifest_rows, imm):
    from pipeline.imm_manifest import summary_lines

    rendered = "\n".join(summary_lines(manifest_rows))
    assert "Invented susceptibility" not in rendered
    assert "erfundener Beitrag" not in rendered


def test_outcome_counts_count_every_retrieval_outcome(manifest_rows):
    from pipeline.imm_manifest import outcome_counts

    counts = outcome_counts(manifest_rows)
    assert counts["manifest.records"] == 4
    assert counts["manifest.full_text"] == 2       # one xml, one pdf
    assert counts["manifest.abstract_only"] == 1
    assert counts["manifest.nothing_retrieved"] == 1


def test_cross_check_matches_when_the_counts_agree(manifest_rows):
    """The folder's one arithmetic identity: every publication with a full text
    should be exactly one PDF or one XML on disk."""
    from pipeline.imm_manifest import cross_check

    ok, message = cross_check(manifest_rows, n_pdf=1, n_xml=1)
    assert ok and "match" in message


def test_cross_check_reports_a_mismatch_with_its_direction(manifest_rows):
    from pipeline.imm_manifest import cross_check

    ok, message = cross_check(manifest_rows, n_pdf=5, n_xml=5)
    assert not ok
    assert "DIFFER by +8" in message


def test_a_missing_manifest_is_not_an_error(tmp_path):
    from pipeline.imm_manifest import cross_check, read_manifest, summary_lines

    rows = read_manifest(tmp_path / "nope.csv")
    assert rows == []
    assert "not found" in summary_lines(rows)[0]
    assert cross_check(rows, 1, 1)[0] is True


# ===========================================================================
# regressions
# ===========================================================================


@pytest.mark.parametrize("xml,where", [
    ('<article><body><?page 3?><sec><title>S</title><p>Text hier.</p></sec>'
     "</body></article>", "processing instruction in body"),
    ('<article><body><!-- editorial note --><sec><title>S</title>'
     "<p>Text hier.</p></sec></body></article>", "comment in body"),
    ('<article><body><sec><?pi?><title>S</title><p>Text hier.</p></sec>'
     "</body></article>", "processing instruction in sec"),
    ('<article><?properties open_access?><body><sec><title>S</title>'
     "<p>Text hier.</p></sec></body></article>", "PMC properties instruction"),
])
def test_comments_and_processing_instructions_do_not_lose_the_article(
        tmp_path, xml, where):
    """One comment could cost the whole publication.

    lxml yields comments and processing instructions from iterchildren() just
    like elements, and calling itertext() on either raises ValueError. Europe
    PMC carries <?properties open_access?> as standard and publishers add
    comments freely, so one of them anywhere inside <body> killed the whole
    document -- and it surfaced only as an error count in the report.
    """
    p = tmp_path / "t.xml"
    p.write_text('<?xml version="1.0"?>' + xml, encoding="utf-8")
    rec = convert(p, "xml/t.xml", ".xml")
    assert rec.status == "ok", f"{where}: {rec.error_class}"
    assert "Text hier." in rec.text
    assert rec.meta["non_element_nodes"] >= 1


def test_is_element_distinguishes_nodes_from_markup(tmp_path):
    from lxml import etree

    from pipeline.converters.imm_xml import is_element

    root = etree.fromstring(
        "<article><body><!-- c --><?pi?><sec/></body></article>")
    body = root.find("body")
    kinds = [is_element(n) for n in body.iterchildren()]
    assert kinds == [False, False, True]


def test_manifest_outcomes_do_not_depend_on_a_guessed_status_word(tmp_path):
    """The first version looked for status == "not_retrieved" and reported 0
    against an expected 132, because the real log says "failed"."""
    from pipeline.imm_manifest import outcome_counts, read_manifest

    p = tmp_path / "m.csv"
    p.write_text(
        "status,fulltext_kind,fulltext_source,license,oa_status,year,doctype\n"
        "ok,pdf,unpaywall,cc-by,gold,2019,article\n"
        "ok,xml,europepmc,cc-by,gold,2020,article\n"
        "abstract_only,,,,green,2021,article\n"
        "failed,,,,closed,2021,dissertation\n"
        "some_future_word,,,,closed,2022,article\n",
        encoding="utf-8")
    counts = outcome_counts(read_manifest(p))
    assert counts["manifest.records"] == 5
    assert counts["manifest.full_text"] == 2
    assert counts["manifest.abstract_only"] == 1
    assert counts["manifest.nothing_retrieved"] == 2    # failed + unknown word


def test_the_reference_cut_position_is_recorded(imm):
    """The position tells references at the end of a paper apart from a
    dissertation truncated at chapter one's bibliography."""
    rec = convert(imm / "pdf" / "pub_two_column.pdf",
                  "pdf/pub_two_column.pdf", ".pdf")
    assert rec.meta["references_page_fraction"] == 1.0    # page 4 of 4


def test_no_cut_means_no_fraction(imm):
    rec = convert(imm / "pdf" / "pub_hyphenation.pdf",
                  "pdf/pub_hyphenation.pdf", ".pdf")
    assert rec.meta["references_page_fraction"] is None


# ===========================================================================
# the references floor
# ===========================================================================


def test_a_normal_paper_is_cut_where_its_references_start():
    from pipeline.converters.imm_pdf import _choose_reference_cut

    chosen, first = _choose_reference_cut([7], n_pages=8, min_fraction=0.5)
    assert chosen == 7 and first == 7


def test_a_dissertation_is_not_truncated_at_chapter_ones_bibliography():
    """The bug this floor exists for.

    A per-chapter bibliography looks exactly like a reference list, so a
    dissertation could lose nearly all of its text.
    """
    from pipeline.converters.imm_pdf import _choose_reference_cut

    chosen, first = _choose_reference_cut([10, 30, 60], n_pages=100,
                                          min_fraction=0.5)
    assert first == 10, "the early heading is still seen"
    assert chosen == 60, "but the cut is the first one past the floor"


def test_nothing_is_cut_when_every_candidate_is_too_early():
    """Keeping a reference list costs some author surnames a recogniser may
    read as organisms. Cutting at 4% of a document costs the document."""
    from pipeline.converters.imm_pdf import _choose_reference_cut

    chosen, first = _choose_reference_cut([4, 20], n_pages=100, min_fraction=0.5)
    assert chosen is None
    assert first == 4


def test_the_floor_is_not_applied_when_references_are_kept():
    from pipeline.converters.imm_pdf import _choose_reference_cut

    assert _choose_reference_cut([7], n_pages=8, min_fraction=None) == (None, 7)


def test_no_candidates_means_no_cut():
    from pipeline.converters.imm_pdf import _choose_reference_cut

    assert _choose_reference_cut([], n_pages=10, min_fraction=0.5) == (None, None)


def test_a_rejected_cut_is_reported(imm, tmp_path):
    """A document whose only references heading was too early must say so --
    it now keeps its reference list, and that is a fact about the output."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 80), "References", fontsize=13)
    page.insert_text((60, 120), "1. Musterfrau A. Invented Journal. 2019.", fontsize=9)
    for _ in range(19):
        p2 = doc.new_page(width=595, height=842)
        p2.insert_textbox(pymupdf.Rect(60, 70, 535, 700),
                          "Weiterer Inhalt zu Escherichia coli. " * 20, fontsize=10)
    out = tmp_path / "early.pdf"
    doc.save(str(out)); doc.close()

    rec = convert(out, "pdf/early.pdf", ".pdf", drop_references=True)
    assert rec.meta["references_heading_page"] is None
    assert rec.meta["references_floor_rejected_a_cut"] is True
    assert rec.meta["references_first_candidate_fraction"] == 0.05
    assert "Weiterer Inhalt" in rec.text, "the other 19 pages survived"


def test_the_floor_is_configurable(imm):
    """0.5 is a judgement against a measured distribution, not a law."""
    rec = convert(imm / "pdf" / "pub_two_column.pdf", "pdf/pub_two_column.pdf",
                  ".pdf", drop_references=True, references_min_fraction=0.99)
    assert rec.meta["references_min_fraction"] == 0.99


def test_the_floor_does_not_disturb_an_ordinary_document(imm):
    """A cut near the end of an ordinary paper is sound. The floor must leave
    it alone."""
    rec = convert(imm / "pdf" / "pub_two_column.pdf",
                  "pdf/pub_two_column.pdf", ".pdf", drop_references=True)
    assert rec.meta["references_heading_page"] == 4
    assert rec.meta["references_page_fraction"] == 1.0
    assert rec.meta["references_floor_rejected_a_cut"] is False
    assert "Musterfrau" not in rec.text
