"""Language identification.

The identifiers are the real libraries, not stubs: both are deterministic, and
a stub would test the aggregation against labels no real identifier produces.
The aggregation maths -- kappa, dominant language, the too_short rule -- is also
tested on hand-built documents, where the right answer can be worked out by
hand.
"""

from __future__ import annotations

import json

import pytest

from pipeline.config import load_config
from pipeline.langid import (
    TOO_SHORT,
    Settings,
    block_label,
    build_identifiers,
    char_shares,
    cohens_kappa,
    disagreements,
    dominant,
    label_record,
    langid_dir,
    pairs,
    run_langid,
    sensitivity,
    settings_from,
)
from pipeline.schema import Record, assemble

DE = ("Die Empfindlichkeit der isolierten Staemme wurde mittels "
      "Bouillon-Mikrodilution nach der Standardarbeitsanweisung bestimmt.")
EN = ("Escherichia coli reference strains were included on every plate as an "
      "internal control, and ampicillin served as the comparator agent.")

SETTINGS = Settings(min_chars=50, identifiers=("lingua", "py3langid"),
                    max_chars=2000, floor=20, thresholds=(20, 50, 100))


@pytest.fixture(scope="module")
def identifiers():
    return build_identifiers(("lingua", "py3langid"))


def record(parts, doc_id="imm_00000001", folder="IMM_Publication"):
    text, blocks = assemble(parts)
    return Record(doc_id=doc_id, folder=folder, format="pdf", role="main",
                  converter="imm_pdf", tool={}, bundle_version="t", status="ok",
                  text=text, blocks=blocks, content_key="k1")


# --- labelling -------------------------------------------------------------


def test_german_and_english_are_told_apart(identifiers):
    doc = label_record(record([("paragraph", DE, {}), ("paragraph", EN, {})]),
                       identifiers, SETTINGS)
    assert [b["lingua"] for b in doc["blocks"]] == ["de", "en"]
    assert [b["py3langid"] for b in doc["blocks"]] == ["de", "en"]


def test_a_species_name_is_too_short_to_judge(identifiers):
    """The reason min_chars exists: lingua calls this Yoruba and py3langid
    French. Guessing it would put confident nonsense into every share."""
    doc = label_record(record([("paragraph", "Staphylococcus aureus", {}),
                               ("paragraph", DE, {})]), identifiers, SETTINGS)
    assert block_label(doc["blocks"][0], "lingua", 50) == TOO_SHORT
    assert block_label(doc["blocks"][0], "py3langid", 50) == TOO_SHORT


def test_blocks_below_the_floor_are_never_labelled(identifiers):
    doc = label_record(record([("paragraph", "12,5 mg/kg", {})]), identifiers, SETTINGS)
    assert doc["blocks"][0]["lingua"] is None
    assert doc["blocks"][0]["py3langid"] is None


def test_labels_are_stored_down_to_the_floor_so_min_chars_is_free(identifiers):
    """A 30-character block is labelled even though min_chars is 50: the
    threshold is applied at aggregation, which is what lets the report show
    every threshold from one pass."""
    text = "Die Proben wurden aufgearbeitet"          # 31 characters
    doc = label_record(record([("paragraph", text, {})]), identifiers, SETTINGS)
    assert doc["blocks"][0]["py3langid"] == "de"
    assert block_label(doc["blocks"][0], "py3langid", 50) == TOO_SHORT
    assert block_label(doc["blocks"][0], "py3langid", 30) == "de"


def test_long_blocks_are_truncated_and_counted(identifiers):
    doc = label_record(record([("paragraph", DE * 40, {})]), identifiers, SETTINGS)
    assert doc["truncated"] == 1
    assert doc["blocks"][0]["n"] > 2000


def test_reference_blocks_are_flagged(identifiers):
    doc = label_record(record([
        ("paragraph", EN, {"page": 1}),
        ("paragraph", EN, {"page": 9, "after_references": True}),
        ("list_item", EN, {"section": "references"}),
    ]), identifiers, SETTINGS)
    assert [b.get("ref", False) for b in doc["blocks"]] == [False, True, True]


def test_the_output_carries_no_text(identifiers):
    """Doc ids, block ids, lengths, types and language codes. Nothing else."""
    doc = label_record(record([("paragraph", DE, {}), ("paragraph", EN, {})]),
                       identifiers, SETTINGS)
    rendered = json.dumps(doc)
    assert "Empfindlichkeit" not in rendered
    assert "Escherichia" not in rendered


# --- aggregation, by hand ----------------------------------------------------


def hand(blocks):
    return {"doc_id": "x", "folder": "f", "status": "ok", "blocks": blocks}


def test_dominant_language_is_by_character_share_not_block_count():
    doc = hand([{"n": 1000, "lingua": "de", "py3langid": "de"},
                {"n": 100, "lingua": "en", "py3langid": "en"},
                {"n": 100, "lingua": "en", "py3langid": "en"}])
    assert dominant(doc, "py3langid", 50) == "de"


def test_too_short_never_wins_the_dominant_language():
    doc = hand([{"n": 30, "lingua": "en", "py3langid": "en"},
                {"n": 30, "lingua": "en", "py3langid": "en"},
                {"n": 60, "lingua": "de", "py3langid": "de"}])
    assert dominant(doc, "py3langid", 50) == "de"
    assert char_shares(doc, "py3langid", 50) == {TOO_SHORT: 60, "de": 60}


def test_a_document_with_nothing_long_enough_has_no_dominant_language():
    doc = hand([{"n": 30, "lingua": "de", "py3langid": "de"}])
    assert dominant(doc, "lingua", 50) == "none"


def test_kappa_is_one_for_perfect_agreement_and_zero_for_chance():
    assert cohens_kappa([("de", "de"), ("en", "en")] * 5) == pytest.approx(1.0)
    # identical marginals, agreement exactly at the chance rate
    chance = [("de", "de"), ("de", "en"), ("en", "de"), ("en", "en")]
    assert cohens_kappa(chance) == pytest.approx(0.0)


def test_kappa_punishes_agreement_that_one_language_hands_out_free():
    """95% raw agreement on a corpus that is almost all German is mostly luck;
    kappa says so, which is why it is the number to quote."""
    p = [("de", "de")] * 95 + [("de", "en")] * 4 + [("en", "de")]
    raw = sum(a == b for a, b in p) / len(p)
    assert raw == pytest.approx(0.95)
    assert cohens_kappa(p) < 0.1


def test_kappa_of_nothing_is_none():
    assert cohens_kappa([]) is None


def test_pairs_skip_blocks_either_identifier_could_not_judge():
    docs = [hand([{"n": 100, "lingua": "de", "py3langid": "de"},
                  {"n": 100, "lingua": None, "py3langid": "de"},
                  {"n": 10, "lingua": "de", "py3langid": "de"}])]
    assert pairs(docs, 50) == [("de", "de")]


def test_disagreements_are_reported_as_label_pairs():
    p = [("de", "en"), ("de", "en"), ("en", "la"), ("de", "de")]
    assert disagreements(p) == [("de->en", 2), ("en->la", 1)]


def test_sensitivity_moves_with_the_threshold():
    docs = [hand([{"n": 40, "lingua": "en", "py3langid": "en"},
                  {"n": 80, "lingua": "de", "py3langid": "de"}])]
    rows = {r["min_chars"]: r for r in sensitivity(docs, (20, 50, 100))}
    assert rows[20]["units"] == 2
    assert rows[50]["units"] == 1
    assert rows[100]["units"] == 0
    assert rows[100]["dominant"] == {"none": 1}


# --- the run ---------------------------------------------------------------


@pytest.fixture
def cfg(config_file):
    from pipeline.run import run_folder

    c = load_config(config_file)
    c.ensure_dirs()
    for folder in ("Lecture_Slides", "IMM_Publication", "Data Safety Sheets"):
        run_folder(c, folder, "test", progress=False)
    return c


def test_every_main_record_is_labelled(cfg):
    result = run_langid(cfg, progress=False)
    labelled = {d["doc_id"] for d in result.docs}
    from pipeline.schema import read_jsonl

    main = {r.doc_id for p in cfg.records_dir.glob("*.jsonl") for r in read_jsonl(p)}
    assert labelled == main


def test_auxiliary_records_are_not_labelled(cfg):
    result = run_langid(cfg, progress=False)
    from pipeline.schema import read_jsonl

    aux = {r.doc_id for r in read_jsonl(
        cfg.records_dir / "auxiliary" / "data_safety_sheets.jsonl")}
    assert not aux & {d["doc_id"] for d in result.docs}


def test_a_second_run_resumes(cfg):
    first = run_langid(cfg, progress=False)
    second = run_langid(cfg, progress=False)
    assert first.labelled > 0
    assert second.labelled == 0 and second.resumed == first.labelled


def test_changing_min_chars_does_not_relabel(cfg):
    run_langid(cfg, progress=False)
    cfg.raw.setdefault("langid", {})["min_chars"] = 30
    again = run_langid(cfg, progress=False)
    assert again.labelled == 0


def test_changing_max_chars_does_relabel(cfg):
    run_langid(cfg, progress=False)
    cfg.raw.setdefault("langid", {})["max_chars"] = 500
    again = run_langid(cfg, progress=False)
    assert again.labelled > 0


def test_the_langid_output_holds_no_text(cfg):
    run_langid(cfg, progress=False)
    body = "".join(p.read_text(encoding="utf-8")
                   for p in langid_dir(cfg).glob("*.jsonl"))
    assert "Escherichia" not in body
    assert "Empfindlichkeit" not in body
    assert "Antibiotikaresistenz" not in body


def test_the_fixture_sds_split_is_german_and_english(cfg):
    result = run_langid(cfg, progress=False)
    sds = [d for d in result.docs if d["folder"] == "Data Safety Sheets"]
    doms = {dominant(d, "py3langid", 50) for d in sds}
    assert {"de", "en"} <= doms


# --- config ----------------------------------------------------------------


def test_settings_default_to_the_august_values(config_file):
    s = settings_from(load_config(config_file))
    assert s.min_chars == 50
    assert s.identifiers == ("lingua", "py3langid")


def test_min_chars_below_the_floor_is_a_config_error(tmp_path, corpus):
    p = tmp_path / "c.yaml"
    p.write_text(f"data_root: {corpus.as_posix()}\n"
                 f"work_root: {(tmp_path / 'w').as_posix()}\n"
                 "langid: {min_chars: 10}\n", encoding="utf-8")
    assert any("below langid.sensitivity_floor" in x
               for x in load_config(p).validate())


def test_an_unknown_identifier_is_a_config_error(tmp_path, corpus):
    p = tmp_path / "c.yaml"
    p.write_text(f"data_root: {corpus.as_posix()}\n"
                 f"work_root: {(tmp_path / 'w').as_posix()}\n"
                 "langid: {identifiers: [lingua, langdetect]}\n", encoding="utf-8")
    assert any("unknown names" in x for x in load_config(p).validate())


# --- where the disagreement lives ------------------------------------------


def test_pairs_can_be_split_by_block_type_and_by_reference():
    """Lingua calls many reference blocks Latin where py3langid says English.
    The split is what tells a limit of one identifier on name-heavy text apart
    from a problem with the text."""
    from pipeline.langid import by_block_type, by_reference, grouped_pairs

    docs = [hand([
        {"n": 200, "t": "paragraph", "lingua": "en", "py3langid": "en"},
        {"n": 200, "t": "list_item", "ref": True, "lingua": "la", "py3langid": "en"},
        {"n": 200, "t": "list_item", "ref": True, "lingua": "la", "py3langid": "en"},
        {"n": 30, "t": "paragraph", "lingua": "yo", "py3langid": "fr"},   # too short
    ])]
    by_ref = grouped_pairs(docs, 50, by_reference)
    assert by_ref == {"body": [("en", "en")], "references": [("la", "en")] * 2}
    by_type = grouped_pairs(docs, 50, by_block_type)
    assert set(by_type) == {"paragraph", "list_item"}
