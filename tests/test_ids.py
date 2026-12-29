"""Document identity: stable, path-free, and the same on both machines."""

from __future__ import annotations

import pytest

from pipeline.ids import (
    content_key,
    folder_prefix,
    hash_file,
    hash_text,
    make_doc_id,
    slugify,
)


def test_doc_id_is_deterministic():
    a = make_doc_id("Data Safety Sheets", "pdf/ethanol.pdf")
    b = make_doc_id("Data Safety Sheets", "pdf/ethanol.pdf")
    assert a == b


def test_doc_id_is_the_same_on_windows_and_linux():
    """The output set must not change identity when the run moves machines.
    If it did, the resume ledger would re-extract the entire corpus."""
    assert (make_doc_id("IMM_Publication", r"pdf\article.pdf")
            == make_doc_id("IMM_Publication", "pdf/article.pdf"))


def test_doc_id_carries_a_readable_folder_prefix():
    assert make_doc_id("Data Safety Sheets", "a.pdf").startswith("sds_")
    assert make_doc_id("Lecture_Slides", "a.pptx").startswith("sld_")
    assert make_doc_id("IMM_Publication", "a.xml").startswith("imm_")


def test_doc_id_contains_nothing_readable_from_the_path():
    """The whole reason for a hash: a filename here is frequently the title."""
    did = make_doc_id("IMM_Publication", "pdf/Resistenzlage Klebsiella 2019.pdf")
    assert "Klebsiella" not in did
    assert "Resistenzlage" not in did
    assert did.replace("imm_", "").isalnum()


def test_different_paths_give_different_ids():
    assert make_doc_id("SOP", "a.docx") != make_doc_id("SOP", "b.docx")


def test_same_path_in_different_folders_gives_different_ids():
    assert make_doc_id("SOP", "a.docx") != make_doc_id("QM Handbuch", "a.docx")


def test_record_index_distinguishes_records_in_one_container():
    """abstracts.jsonl is one file and many documents."""
    base = make_doc_id("IMM_Publication", "abstracts.jsonl")
    ids = {make_doc_id("IMM_Publication", "abstracts.jsonl", i) for i in range(50)}
    assert len(ids) == 50
    assert base not in ids


def test_both_spellings_of_the_mol_folder_share_a_prefix():
    """The folder is spelled without the second "i" on disk. Mapping both keeps
    a future rename from silently renumbering every id in it."""
    assert folder_prefix("Publkationen Handbuch MOL") == "pub"
    assert folder_prefix("Publikationen Handbuch MOL") == "pub"


def test_an_unknown_folder_still_gets_a_deterministic_prefix():
    """The inventory walks whatever is on disk; a folder nobody listed must
    still produce usable ids rather than an exception."""
    p = folder_prefix("Neuer Ordner Irgendwas")
    assert p == folder_prefix("Neuer Ordner Irgendwas")
    assert len(p) == 3


@pytest.mark.parametrize("name,expected", [
    ("Data Safety Sheets", "data_safety_sheets"),
    ("Data_Safety_Sheets", "data_safety_sheets"),
    ("QM Handbuch", "qm_handbuch"),
    ("Packungsbeilagen Bakteriologie", "packungsbeilagen_bakteriologie"),
    ("Ümläute und Ähnliches", "umlaute_und_ahnliches"),
    ("!!!", "unnamed"),
])
def test_slugify(name, expected):
    assert slugify(name) == expected


def test_folder_prefix_is_insensitive_to_separator_style():
    assert folder_prefix("Data Safety Sheets") == folder_prefix("Data_Safety_Sheets")


# --- resume keys -----------------------------------------------------------


def test_content_key_changes_when_the_converter_version_changes():
    """This is the resume mechanism: after a code update, exactly the
    documents whose converter moved are re-extracted."""
    a = content_key("abc123", "sds_pdf", "0.1.0")
    b = content_key("abc123", "sds_pdf", "0.2.0")
    assert a != b


def test_content_key_changes_when_the_input_changes():
    assert content_key("abc", "sds_pdf", "0.1.0") != content_key("xyz", "sds_pdf", "0.1.0")


def test_content_key_is_stable_when_nothing_changes():
    assert content_key("abc", "sds_pdf", "0.1.0") == content_key("abc", "sds_pdf", "0.1.0")


def test_hash_file_matches_hash_of_the_bytes(tmp_path):
    import hashlib
    p = tmp_path / "f.bin"
    payload = b"x" * (3 * 1024 * 1024)   # larger than one read chunk
    p.write_bytes(payload)
    assert hash_file(p) == hashlib.sha256(payload).hexdigest()


def test_hash_text_is_stable_and_differs_on_a_single_character():
    assert hash_text("Escherichia coli") == hash_text("Escherichia coli")
    assert hash_text("Escherichia coli") != hash_text("Escherichia colI")
