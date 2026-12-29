"""The census, run over the synthetic corpus.

The fixture tree reproduces the real one's shape: nine folders, the misspelled
``Publkationen Handbuch MOL``, legacy binaries, and an IMM_Publication with
subtrees that are in scope and subtrees that are not.
"""

from __future__ import annotations

from pipeline.inventory import (
    CONVERTIBLE,
    INVENTORY_COLUMNS,
    LEGACY,
    census,
    disposition_summary,
    read_inventory,
    scope_counts,
    take_inventory,
    write_inventory,
)

IN_SCOPE = ["IMM_Publication", "Lecture_Slides", "Data Safety Sheets"]


def test_walks_every_folder_not_only_the_ones_in_scope(corpus):
    """The Data chapter has to describe all nine folders. One that describes
    only the parts that were used invites the question it failed to answer."""
    rows, _ = take_inventory(corpus, IN_SCOPE)
    folders = {r.folder for r in rows}
    assert folders == {
        "IMM_Publication", "Lecture_Slides", "Data Safety Sheets", "SOP",
        "QM Handbuch", "Publkationen Handbuch MOL",
        "Packungsbeilagen Bakteriologie", "Packungsbeilagen Serologie",
        "Eintrittsdokumente",
    }


def test_opens_no_files(corpus, monkeypatch):
    """It reads directory entries and stats. If it ever starts opening files it
    stops being safe to run on a corpus of encrypted and corrupt members."""
    import builtins
    real_open = builtins.open

    def guard(file, *a, **kw):
        if str(file).startswith(str(corpus)):
            raise AssertionError(f"inventory opened a corpus file: {file}")
        return real_open(file, *a, **kw)

    monkeypatch.setattr(builtins, "open", guard)
    take_inventory(corpus, IN_SCOPE)


def test_reports_a_configured_folder_that_is_not_on_disk(corpus):
    """The misspelling check. Anything that trusts the documented spelling of
    ``Publkationen Handbuch MOL`` silently finds nothing."""
    _, missing = take_inventory(corpus, IN_SCOPE + ["Publikationen Handbuch MOL"])
    assert missing == ["Publikationen Handbuch MOL"]


def test_the_on_disk_spelling_is_found(corpus):
    _, missing = take_inventory(corpus, ["Publkationen Handbuch MOL"])
    assert missing == []


def test_folders_out_of_scope_are_counted_but_not_converted(corpus):
    rows, _ = take_inventory(corpus, IN_SCOPE)
    sop = [r for r in rows if r.folder == "SOP"]
    assert sop, "SOP should be in the census"
    assert all(not r.in_scope for r in sop)
    assert {r.disposition for r in sop} <= {"skip_folder_not_in_scope", "skip_legacy"}


def test_imm_subtree_policy(corpus):
    """Only pdf/, xml/ and abstracts.jsonl are in scope."""
    rows, _ = take_inventory(corpus, IN_SCOPE)
    imm = {r.subtree: r for r in rows if r.folder == "IMM_Publication" and r.in_scope}
    assert set(imm) == {"pdf", "xml", "."}
    out = [r for r in rows if r.folder == "IMM_Publication" and r.subtree == "notes"]
    assert out and all(r.disposition == "skip_out_of_scope" for r in out)


def test_imm_manifest_is_marked_as_a_join_source(corpus):
    """metadata/manifest.csv is readable by code for the dedup join, but it is
    not an input and only an allow-list of its columns may be reported."""
    rows, _ = take_inventory(corpus, IN_SCOPE)
    joins = [r for r in rows if r.disposition == "join_source"]
    assert len(joins) == 1
    assert joins[0].folder == "IMM_Publication"
    assert not joins[0].in_scope


def test_legacy_binaries_are_counted_separately_from_failures(corpus):
    """"Lost to file format" and "lost to
    extraction failure" are different findings and must not share a bucket."""
    rows, _ = take_inventory(corpus, IN_SCOPE)
    legacy = [r for r in rows if r.disposition == "skip_legacy"]
    assert legacy
    assert all(r.ext in LEGACY for r in legacy)
    assert all(not r.in_scope for r in legacy)


def test_in_scope_files_are_convertible_formats(corpus):
    rows, _ = take_inventory(corpus, IN_SCOPE)
    assert all(r.ext in CONVERTIBLE for r in rows if r.in_scope)


def test_every_in_scope_file_gets_a_unique_file_id(corpus):
    """Invariant 5 joins on this, so a collision would silently merge two
    documents into one."""
    rows, _ = take_inventory(corpus, IN_SCOPE)
    ids = [r.file_id for r in rows]
    assert len(ids) == len(set(ids))


def test_walk_is_deterministic(corpus):
    """Filesystem order is not stable, and the ledger and output files must not
    depend on it."""
    a, _ = take_inventory(corpus, IN_SCOPE)
    b, _ = take_inventory(corpus, IN_SCOPE)
    assert [r.file_id for r in a] == [r.file_id for r in b]


def test_sizes_are_recorded(corpus):
    rows, _ = take_inventory(corpus, IN_SCOPE)
    assert all(r.size_bytes > 0 for r in rows)


# --- output ----------------------------------------------------------------


def test_inventory_csv_carries_no_paths(corpus, tmp_path):
    rows, _ = take_inventory(corpus, IN_SCOPE)
    p = tmp_path / "inventory.csv"
    write_inventory(p, rows)
    body = p.read_text(encoding="utf-8")
    assert body.splitlines()[0] == ",".join(INVENTORY_COLUMNS)
    assert "rel_path" not in body
    assert ".pptx" not in body.replace("pptx", "")  # extension column only
    for row in rows:
        assert row.rel_path not in body or row.rel_path == ""


def test_inventory_csv_roundtrips(corpus, tmp_path):
    rows, _ = take_inventory(corpus, IN_SCOPE)
    p = tmp_path / "inventory.csv"
    write_inventory(p, rows)
    back = read_inventory(p)
    assert [r.file_id for r in back] == [r.file_id for r in rows]
    assert [r.in_scope for r in back] == [r.in_scope for r in rows]
    assert all(r.rel_path == "" for r in back)


def test_census_lines_are_folder_level_only(corpus):
    rows, _ = take_inventory(corpus, IN_SCOPE)
    lines = census(rows)
    assert any("Data Safety Sheets" in x for x in lines)
    assert not any("sds_german" in x for x in lines)


def test_disposition_summary_covers_every_folder(corpus):
    rows, _ = take_inventory(corpus, IN_SCOPE)
    assert len(disposition_summary(rows)) == len({r.folder for r in rows})


def test_scope_counts_are_keyed_by_folder_and_format(corpus):
    rows, _ = take_inventory(corpus, IN_SCOPE)
    counts = scope_counts(rows)
    assert counts["total_in_scope"] == sum(1 for r in rows if r.in_scope)
    assert counts["in_scope.data_safety_sheets.pdf"] == 5
    assert counts["in_scope.lecture_slides.pptx"] == 1
    assert counts["all_files.sop"] == 3


# --- excluded-but-convertible ----------------------------------------------


def test_a_convertible_file_excluded_by_policy_is_reported(corpus):
    """The gap the first real run exposed.

    IMM_Publication holds two .jsonl files and the scope policy names only
    abstracts.jsonl. The second was folded into skip_out_of_scope=4 alongside
    two csv and a log, so the only way to notice was to subtract extension
    counts by hand. A readable file we chose not to read is a decision, and
    decisions belong in the report.
    """
    from pipeline.inventory import excluded_convertible

    rows, _ = take_inventory(corpus, IN_SCOPE)
    # the fixture's out-of-scope subtree holds a .txt; add a .jsonl case by
    # checking the mechanism directly on a synthetic row
    from pipeline.inventory import FileRow

    rows = list(rows) + [FileRow(
        file_id="imm_test", folder="IMM_Publication", subtree=".",
        ext=".jsonl", size_bytes=10, in_scope=False,
        disposition="skip_out_of_scope",
    )]
    lines = excluded_convertible(rows)
    assert any(".jsonl" in x and "skip_out_of_scope" in x for x in lines)
    assert any("convertible format, excluded by policy" in x for x in lines)


def test_unreadable_formats_are_listed_separately(corpus):
    """A .lnk is a fact about the corpus; an excluded .jsonl is a choice we
    made. Putting them in one bucket hides the choice."""
    from pipeline.inventory import FileRow, excluded_convertible

    rows = [FileRow(file_id="sds_1", folder="Data Safety Sheets", subtree=".",
                    ext=".lnk", size_bytes=1, in_scope=False,
                    disposition="skip_format")]
    lines = excluded_convertible(rows)
    assert any("no converter for" in x for x in lines)
    assert not any("excluded by policy" in x for x in lines)


def test_out_of_scope_folders_are_not_listed_as_decisions(corpus):
    """The six inventory-only folders hold hundreds of readable files. Listing
    every one as an excluded decision would bury the two that matter."""
    from pipeline.inventory import excluded_convertible

    rows, _ = take_inventory(corpus, IN_SCOPE)
    lines = excluded_convertible(rows)
    assert not any("skip_folder_not_in_scope" in x for x in lines)
