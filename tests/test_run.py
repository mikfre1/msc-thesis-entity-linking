"""The conversion runner: selection, sampling, resuming, coverage.

Resuming is the part worth testing hardest. It decides which documents a code
update re-converts, and both failure directions are bad and silent: too eager
and a long run is repeated for nothing, too lazy and a fix to a converter
never reaches the output that is already on disk.
"""

from __future__ import annotations

import pytest

from pipeline.config import load_config
from pipeline.run import (
    Progress,
    check_coverage,
    check_invariants,
    load_existing,
    run_folder,
    select_files,
    write_combined_manifest,
)

FOLDER = "Lecture_Slides"


@pytest.fixture
def cfg(config_file):
    c = load_config(config_file)
    c.ensure_dirs()
    return c


# --- selection -------------------------------------------------------------


def test_selects_only_in_scope_files_of_the_named_folder(cfg):
    files, _ = select_files(cfg, FOLDER, "full")
    assert files
    assert all(f.folder == FOLDER for f in files)
    assert all(f.in_scope for f in files)
    assert all(f.ext == ".pptx" for f in files)      # the .ppt is legacy


def test_sampling_is_stratified_by_extension_and_seeded(cfg):
    """A sample that moved between runs would make two reports incomparable,
    which is the one thing a sample has to avoid."""
    a, total_a = select_files(cfg, "Data Safety Sheets", "sample")
    b, total_b = select_files(cfg, "Data Safety Sheets", "sample")
    assert [f.file_id for f in a] == [f.file_id for f in b]
    assert total_a == total_b > 0


def test_sample_reports_the_population_it_came_from(cfg):
    picked, total = select_files(cfg, "Data Safety Sheets", "sample")
    assert total >= len(picked)


def test_full_mode_does_not_sample(cfg):
    files, total = select_files(cfg, FOLDER, "full")
    assert total == 0            # 0 means "not sampled"
    assert len(files) >= 1


def test_sample_takes_every_file_when_the_folder_is_small(cfg):
    """per_format is 20 and the fixture folder has one deck; a sample must not
    fail or return nothing just because the population is smaller."""
    picked, _ = select_files(cfg, FOLDER, "sample")
    full, _ = select_files(cfg, FOLDER, "full")
    assert len(picked) == len(full)


# --- a run -----------------------------------------------------------------


def test_run_writes_records_and_they_validate(cfg):
    result = run_folder(cfg, FOLDER, "test", progress=False)
    assert result.converted == 1
    assert result.records
    checks = check_invariants(result.records)
    assert all(ok for ok, _ in checks.values()), checks


def test_records_land_in_the_folders_own_file(cfg):
    run_folder(cfg, FOLDER, "test", progress=False)
    assert (cfg.records_dir / "lecture_slides.jsonl").is_file()


def test_every_record_carries_the_bundle_version(cfg):
    """A pasted report must always say which code produced it."""
    result = run_folder(cfg, FOLDER, "0.2.0+abc", progress=False)
    assert {r.bundle_version for r in result.records} == {"0.2.0+abc"}


def test_coverage_check_accounts_for_every_in_scope_file(cfg):
    """Invariant 5, joined on file_id rather than doc_id -- a container expands
    to many records that all share one source file."""
    files, _ = select_files(cfg, FOLDER, "full")
    result = run_folder(cfg, FOLDER, "test", progress=False)
    ok, missing = check_coverage(result.records, files)
    assert ok and missing == 0


def test_coverage_check_notices_a_missing_file(cfg):
    from pipeline.inventory import FileRow

    result = run_folder(cfg, FOLDER, "test", progress=False)
    phantom = FileRow(file_id="sld_absent", folder=FOLDER, subtree=".",
                      ext=".pptx", size_bytes=1, in_scope=True,
                      disposition="convert")
    ok, missing = check_coverage(result.records, [phantom])
    assert not ok and missing == 1


# --- resuming --------------------------------------------------------------


def test_a_second_run_resumes_instead_of_reconverting(cfg):
    first = run_folder(cfg, FOLDER, "test", progress=False)
    second = run_folder(cfg, FOLDER, "test", progress=False)
    assert first.converted == 1 and first.resumed == 0
    assert second.converted == 0 and second.resumed == 1


def test_resumed_records_are_identical_to_converted_ones(cfg):
    first = run_folder(cfg, FOLDER, "test", progress=False)
    second = run_folder(cfg, FOLDER, "test", progress=False)
    assert [r.to_json() for r in first.records] == [r.to_json() for r in second.records]


def test_force_reconverts_everything(cfg):
    run_folder(cfg, FOLDER, "test", progress=False)
    forced = run_folder(cfg, FOLDER, "test", progress=False, force=True)
    assert forced.converted == 1 and forced.resumed == 0


def test_a_converter_version_bump_invalidates_exactly_its_own_records(cfg):
    """The point of the whole mechanism: after a code update a run converts
    the documents whose converter changed and reads the rest from disk."""
    from pipeline.converters import route

    run_folder(cfg, FOLDER, "test", progress=False)
    conv = route(FOLDER, ".pptx")
    original = conv.version
    try:
        conv.version = "9.9.9"
        after = run_folder(cfg, FOLDER, "test", progress=False)
        assert after.converted == 1 and after.resumed == 0
    finally:
        conv.version = original


def test_changed_input_bytes_invalidate_the_record(cfg, corpus):
    """The other half: the same converter over a changed file must re-run."""
    run_folder(cfg, FOLDER, "test", progress=False)
    deck = corpus / "Lecture_Slides" / "deck_mixed.pptx"
    original = deck.read_bytes()
    try:
        from pptx import Presentation
        prs = Presentation(str(deck))
        prs.slides.add_slide(prs.slide_layouts[6])
        prs.save(str(deck))
        after = run_folder(cfg, FOLDER, "test", progress=False)
        assert after.converted == 1 and after.resumed == 0
    finally:
        deck.write_bytes(original)


def test_a_truncated_records_file_is_treated_as_nothing_to_resume(cfg):
    """Not worth dying over: a half-written file means convert again."""
    run_folder(cfg, FOLDER, "test", progress=False)
    path = cfg.records_dir / "lecture_slides.jsonl"
    path.write_text('{"doc_id": "sld_x", "truncated', encoding="utf-8")
    assert load_existing(path) == {}
    after = run_folder(cfg, FOLDER, "test", progress=False)
    assert after.converted == 1


def test_load_existing_of_a_missing_file_is_empty(tmp_path):
    assert load_existing(tmp_path / "nope.jsonl") == {}


# --- auxiliary and routing -------------------------------------------------


def test_files_with_no_converter_are_skipped_not_failed(cfg, monkeypatch):
    """A file no converter claims is a skip, never an error. (This used the SDS
    folder before it had converters; routing is now stubbed instead.)"""
    import pipeline.run as run_module

    monkeypatch.setattr(run_module, "route", lambda folder, ext: None)
    result = run_folder(cfg, "Data Safety Sheets", "test", progress=False)
    assert result.converted == 0
    assert result.skipped > 0
    assert result.records == []


# --- auxiliary records ----------------------------------------------------


def test_auxiliary_files_are_converted_not_skipped(cfg):
    """They were being skipped outright, so the 5 SDS phrase lists and stock
    lists were missing from the manifest and invariant 5 would have failed.
    The spec says converted, then excluded from the main outputs."""
    result = run_folder(cfg, "Data Safety Sheets", "test", progress=False)
    roles = {r.converter: r.role for r in result.records}
    assert roles.get("sds_docx") == "auxiliary"
    assert roles.get("sds_xlsx") == "auxiliary"
    assert result.auxiliary == 2
    files, _ = select_files(cfg, "Data Safety Sheets", "full")
    assert check_coverage(result.records, files) == (True, 0)


def test_auxiliary_records_live_in_their_own_file(cfg):
    """So that anything reading records/*.jsonl reads the corpus and nothing
    else -- a GHS phrase list must not turn up as a safety data sheet."""
    from pipeline.schema import read_jsonl

    run_folder(cfg, "Data Safety Sheets", "test", progress=False)
    main = list(read_jsonl(cfg.records_dir / "data_safety_sheets.jsonl"))
    aux = list(read_jsonl(cfg.records_dir / "auxiliary" / "data_safety_sheets.jsonl"))
    assert main and all(r.role == "main" for r in main)
    assert len(aux) == 2 and all(r.role == "auxiliary" for r in aux)


def test_the_manifest_lists_auxiliary_records_with_their_role(cfg):
    run_folder(cfg, "Data Safety Sheets", "test", progress=False)
    n = write_combined_manifest(cfg)
    body = cfg.manifest_path.read_text(encoding="utf-8")
    assert n == 7                                  # 5 pdf + docx + xlsx
    assert body.count(",auxiliary,") == 2


def test_include_auxiliary_puts_them_back_in_the_main_file(cfg):
    from pipeline.schema import read_jsonl

    run_folder(cfg, "Data Safety Sheets", "test", progress=False)
    cfg.raw["include_auxiliary"] = True
    run_folder(cfg, "Data Safety Sheets", "test", progress=False)
    main = list(read_jsonl(cfg.records_dir / "data_safety_sheets.jsonl"))
    assert sum(1 for r in main if r.role == "auxiliary") == 2
    assert not (cfg.records_dir / "auxiliary" / "data_safety_sheets.jsonl").exists()


def test_auxiliary_records_resume_like_any_other(cfg):
    run_folder(cfg, "Data Safety Sheets", "test", progress=False)
    again = run_folder(cfg, "Data Safety Sheets", "test", progress=False)
    assert again.converted == 0
    assert again.resumed == 7


# --- manifest --------------------------------------------------------------


def test_manifest_is_rebuilt_from_what_is_on_disk(cfg):
    """Rebuilt rather than appended: a manifest that accumulates rows across
    runs eventually describes a state that never existed."""
    run_folder(cfg, FOLDER, "test", progress=False)
    n = write_combined_manifest(cfg)
    assert n == 1
    again = write_combined_manifest(cfg)
    assert again == 1


def test_manifest_contains_no_paths(cfg):
    run_folder(cfg, FOLDER, "test", progress=False)
    write_combined_manifest(cfg)
    body = cfg.manifest_path.read_text(encoding="utf-8")
    assert "deck_mixed" not in body
    assert ".pptx" not in body


# --- progress --------------------------------------------------------------


def test_progress_never_prints_a_filename():
    """The obvious thing to put in a progress bar is the file being processed.

    There is no filename here and no way to add one by accident, because
    ``tick()`` takes no argument that could carry one. This pins the output
    shape: counts, a percentage, a rate and an ETA, and nothing that could be
    a document title.
    """
    import io
    import re

    buf = io.StringIO()
    bar = Progress(3, every=0.0, stream=buf)
    for _ in range(3):
        bar.tick()
    bar.done()
    out = buf.getvalue()

    assert "3/3" in out
    # Digits, the words below, and punctuation used by the format itself.
    residue = re.sub(r"[\d\s/%().\r\n]|docs|eta|done|in|s", "", out)
    assert residue == "", f"unexpected characters in progress output: {residue!r}"
    for ext in (".pptx", ".pdf", ".docx", ".xlsx", ".xml", ".jsonl"):
        assert ext not in out


def test_progress_handles_zero_items():
    import io

    buf = io.StringIO()
    bar = Progress(0, every=0.0, stream=buf)
    bar.done()
    assert "0/0" in buf.getvalue()


# --- settings invalidate the resume cache ----------------------------------


def test_changing_a_converter_setting_reconverts(cfg, corpus):
    """The gap that nearly shipped.

    The resume key was hash(file bytes + converter + version). Editing
    imm.drop_references in config.yaml changed what the converter produces and
    changed none of those three, so the next run would have reported
    every document as resumed while serving text made under the old setting. A wrong
    answer, arrived at quickly, with a reassuring log line.
    """
    run_folder(cfg, "IMM_Publication", "test", progress=False)
    again = run_folder(cfg, "IMM_Publication", "test", progress=False)
    assert again.converted == 0, "unchanged settings must resume"

    cfg.raw.setdefault("imm", {})["drop_references"] = True
    after = run_folder(cfg, "IMM_Publication", "test", progress=False)

    # Exactly the converters that READ the setting re-convert. imm_pdf and
    # imm_xml both consult imm.drop_references; imm_jsonl does not, and its
    # records are rightly served from disk. That precision is the whole point:
    # a settings change must not cost a full re-extraction of the corpus.
    reconverted = {r.converter for r in after.records
                   if r.converter in ("imm_pdf", "imm_xml")}
    assert reconverted == {"imm_pdf", "imm_xml"}
    assert after.converted == 7          # 4 pdf + 3 xml
    assert after.resumed == 4            # the jsonl records, untouched


def test_changing_normalization_reconverts_every_converter(cfg):
    """Normalization runs inside every converter, so switching off
    de-hyphenation has to invalidate the corpus just as a converter change
    would."""
    run_folder(cfg, "Lecture_Slides", "test", progress=False)
    assert run_folder(cfg, "Lecture_Slides", "test", progress=False).converted == 0

    cfg.raw["normalize"] = {"nfc": True, "ligatures": True, "soft_hyphen": True,
                            "dehyphenate": False, "collapse_ws": True}
    after = run_folder(cfg, "Lecture_Slides", "test", progress=False)
    assert after.converted == 1


def test_an_unrelated_setting_does_not_reconvert(cfg):
    """The fingerprint covers what a converter reads, not the whole config.
    Changing the sample seed must not invalidate a full run's output."""
    run_folder(cfg, "Lecture_Slides", "test", progress=False)
    cfg.raw.setdefault("sample", {})["seed"] = 999
    cfg.raw.setdefault("langid", {})["min_chars"] = 25
    after = run_folder(cfg, "Lecture_Slides", "test", progress=False)
    assert after.converted == 0 and after.resumed == 1


def test_every_converter_declares_the_settings_it_reads(cfg):
    """A converter that reads a setting without declaring it in config_keys
    serves stale records after that setting changes, silently."""
    import re

    from pipeline.config import REPO_ROOT
    from pipeline.converters import registered

    for name, conv in registered().items():
        source = (REPO_ROOT / "pipeline" / "converters" / f"{name}.py").read_text(
            encoding="utf-8")
        # _setting(cfg, "key", default) is how every converter reads config
        read = set(re.findall(r'_setting\(cfg,\s*"(\w+)"', source))
        declared = {key for _, key in conv.config_keys}
        assert read <= declared, (
            f"{name} reads {sorted(read - declared)} but does not declare it "
            "in config_keys")


def test_the_fingerprint_is_stable_across_calls(cfg):
    from pipeline.converters import route

    conv = route("Lecture_Slides", ".pptx")
    assert conv.settings_fingerprint(cfg) == conv.settings_fingerprint(cfg)
