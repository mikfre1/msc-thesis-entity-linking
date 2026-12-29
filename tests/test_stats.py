"""stats.py over the fixture corpus, run through every step first.

Every table of the data chapter is regenerated from the pipeline's outputs,
with its provenance; and nothing in outputs/stats/ may carry text, a path or
a doc_id.
"""

from __future__ import annotations

import re

import pytest

from pipeline import stats as S
from pipeline.config import load_config
from pipeline.schema import Record, assemble


@pytest.fixture(scope="module")
def built(tmp_path_factory, corpus):
    from pipeline.inventory import take_inventory, write_inventory
    from pipeline.langid import run_langid
    from pipeline.run import run_folder

    work = tmp_path_factory.mktemp("stats") / "pipeline_work"
    work.mkdir()
    (work / "config.yaml").write_text(
        f"data_root: {corpus.as_posix()}\nwork_root: {work.as_posix()}\n",
        encoding="utf-8")
    cfg = load_config(work / "config.yaml")
    cfg.ensure_dirs()
    rows, _ = take_inventory(cfg.data_root, cfg.folders_in_scope)
    write_inventory(cfg.inventory_path, rows)
    for folder in ("Lecture_Slides", "IMM_Publication", "Data Safety Sheets"):
        run_folder(cfg, folder, "test", progress=False)
    run_langid(cfg, progress=False)
    st = S.build(cfg)
    paths = S.write(cfg, st, "test")
    return cfg, st, paths


def test_every_check_passes_on_a_complete_run(built):
    _, st, _ = built
    failing = {k: d for k, (ok, d) in st.checks.items() if not ok}
    assert not failing, failing


def test_all_tables_are_written(built):
    cfg, st, paths = built
    names = {p.name for p in paths}
    assert "stats_summary.md" in names
    for table in st.tables:
        assert f"{table}.csv" in names


def test_the_census_covers_all_nine_folders(built):
    _, st, _ = built
    assert len(st.tables["census_folders"]) == 9


def test_auxiliary_records_are_their_own_row(built):
    _, st, _ = built
    roles = {(r["folder"], r["role"]) for r in st.tables["corpus"]}
    assert ("Data Safety Sheets", "auxiliary") in roles
    assert ("Data Safety Sheets", "main") in roles


def test_characters_without_references_rebuild_the_joined_length():
    text, blocks = assemble([
        ("paragraph", "a" * 10, {}),
        ("paragraph", "b" * 10, {"after_references": True}),
        ("list_item", "c" * 10, {"section": "references"}),
        ("paragraph", "d" * 10, {}),
    ])
    rec = Record(doc_id="x", folder="f", format="pdf", role="main", converter="c",
                 tool={}, bundle_version="t", status="ok", text=text, blocks=blocks)
    # two kept blocks of 10, one blank-line separator between them
    assert S.chars_without_references(rec) == 22
    assert rec.n_chars == 46


def test_a_record_from_an_old_converter_version_fails_the_check(built):
    """Resumed records keep the pipeline version that first produced them, so
    that is not the provenance test. The converter version is."""
    cfg, _, _ = built
    records = S.load_records(cfg)
    records[0].meta["converter_version"] = "0.0.1"
    from pipeline.inventory import read_inventory

    checks = S.run_checks(records, read_inventory(cfg.inventory_path), S.load_langid(cfg))
    ok, detail = checks["records_made_by_current_converters"]
    assert not ok and "stale records 1" in detail


def test_a_record_made_with_other_settings_fails_the_check(built):
    """A record converted with other settings (footer removal off, say) has
    the current converter version and is still not what the defaults make."""
    cfg, _, _ = built
    records = S.load_records(cfg)
    records[0].meta["settings_fingerprint"] = "000000000000"
    from pipeline.inventory import read_inventory

    checks = S.run_checks(records, read_inventory(cfg.inventory_path),
                          S.load_langid(cfg), cfg)
    ok, detail = checks["records_made_with_current_settings"]
    assert not ok and "other settings 1" in detail


def test_labels_computed_on_older_text_fail_the_check(built):
    cfg, _, _ = built
    records = S.load_records(cfg)
    langid_docs = S.load_langid(cfg)
    langid_docs[0]["record_key"] = "stale"
    from pipeline.inventory import read_inventory

    checks = S.run_checks(records, read_inventory(cfg.inventory_path), langid_docs, cfg)
    ok, detail = checks["language_labels_match_current_text"]
    assert not ok and "stale labels 1" in detail


def test_provenance_names_library_and_version_per_converter(built):
    _, st, _ = built
    conv = st.provenance["converters"]
    assert "pymupdf" in " ".join(conv["imm_pdf"]["tools"])
    assert conv["slides_pptx"]["current_version"]


def test_outputs_carry_no_text_no_paths_and_no_doc_ids(built):
    """The airlock, end to end: every CSV and the summary."""
    cfg, _, paths = built
    body = "\n".join(p.read_text(encoding="utf-8") for p in paths)
    for word in ("Escherichia coli reference", "Empfindlichkeit", "Antibiotikaresistenz",
                 "Musterfrau", "Sprechernotiz", "Invented susceptibility"):
        assert word not in body, word
    # File names, not extensions: ".pdf" is a legitimate value of the format
    # census's extension column.
    for fragment in ("deck_mixed", "pub_jats", "sds_german", "pub_two_column",
                     "phrases.docx", "abstracts.jsonl", str(cfg.data_root),
                     cfg.data_root.as_posix()):
        assert fragment not in body, fragment
    assert not re.search(r"\b(sld|imm|sds|pub)_[0-9a-f]{8}\b", body)


def test_the_retrieval_table_never_touches_the_title_column(built):
    """The fixture manifest has a title column; it must not appear anywhere."""
    _, st, paths = built
    body = "\n".join(p.read_text(encoding="utf-8") for p in paths)
    assert "Invented susceptibility patterns" not in body
    assert "erfundener Beitrag" not in body
    assert st.tables["retrieval_by_oa_status"]


def test_csvs_are_deterministic(built):
    cfg, st, _ = built
    before = {p.name: p.read_bytes() for p in cfg.stats_dir.glob("*.csv")}
    S.write(cfg, S.build(cfg), "test")
    after = {p.name: p.read_bytes() for p in cfg.stats_dir.glob("*.csv")}
    assert before == after


def test_the_summary_says_the_corpus_is_not_deduplicated(built):
    cfg, _, _ = built
    summary = (cfg.stats_dir / "stats_summary.md").read_text(encoding="utf-8")
    assert "not deduplicated" in summary
    assert "## Provenance" in summary


def test_agreement_is_never_reported_without_kappa_beside_it(built):
    _, st, _ = built
    for row in st.tables["language_agreement"]:
        assert "agreement_pct" in row and "kappa" in row
