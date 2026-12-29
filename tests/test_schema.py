"""Schema, offsets, and the five invariants.

The invariant tests deliberately construct *broken* records by hand. A checker
that has only ever seen valid input is a checker nobody has tested.
"""

from __future__ import annotations

import pytest

from pipeline.schema import (
    BLOCK_SEP,
    BLOCK_TYPES,
    MANIFEST_COLUMNS,
    Block,
    Record,
    SchemaError,
    assemble,
    assert_unique_doc_ids,
    check_nonempty_blocks,
    check_offsets,
    check_roundtrip,
    check_types,
    read_jsonl,
    validate_record,
    write_jsonl,
)


def make_record(parts=None, **kw) -> Record:
    parts = parts if parts is not None else [
        ("heading", "Titel", {"page": 1}),
        ("paragraph", "Ein erster Satz.", {"page": 1}),
        ("paragraph", "Ein zweiter Satz.", {"page": 2}),
    ]
    text, blocks = assemble(parts)
    defaults = dict(
        doc_id="sds_deadbeef", folder="Data Safety Sheets", format="pdf",
        role="main", converter="sds_pdf", tool={"name": "pymupdf", "version": "1.28.2"},
        bundle_version="0.1.0", status="ok", text=text, blocks=blocks,
    )
    defaults.update(kw)
    return Record(**defaults)


# --- assemble --------------------------------------------------------------


def test_assemble_produces_offsets_into_the_joined_text():
    text, blocks = assemble([("heading", "A", {}), ("paragraph", "BB", {})])
    assert text == "A\n\nBB"
    assert (blocks[0].start, blocks[0].end) == (0, 1)
    assert (blocks[1].start, blocks[1].end) == (3, 5)


def test_assemble_drops_whitespace_only_parts():
    """Invariant 3 holds by construction, not by later inspection."""
    text, blocks = assemble([
        ("paragraph", "keep", {}), ("paragraph", "   \n  ", {}), ("paragraph", "also", {}),
    ])
    assert [b.id for b in blocks] == [0, 1]
    assert text == "keep\n\nalso"


def test_assemble_strips_each_part():
    text, blocks = assemble([("paragraph", "  padded  ", {})])
    assert text == "padded"
    assert blocks[0].n_chars == 6


def test_assemble_renumbers_after_dropping():
    """Block.id must stay a dense index into Record.blocks, or addressing a
    block by id silently returns the wrong one."""
    _, blocks = assemble([("paragraph", "", {}), ("paragraph", "x", {}),
                          ("paragraph", "  ", {}), ("paragraph", "y", {})])
    assert [b.id for b in blocks] == [0, 1]


def test_assemble_rejects_an_unknown_block_type():
    with pytest.raises(SchemaError):
        assemble([("slide_title", "x", {})])


def test_assemble_copies_the_locator():
    """A converter that reuses one dict for every block must not end up with
    every block pointing at the last page it processed."""
    shared = {"page": 1}
    _, blocks = assemble([("paragraph", "a", shared), ("paragraph", "b", shared)])
    shared["page"] = 99
    assert blocks[0].locator == {"page": 1}


def test_assemble_of_nothing_is_empty():
    text, blocks = assemble([])
    assert text == "" and blocks == []


# --- invariants ------------------------------------------------------------


def test_valid_record_passes_every_invariant():
    assert validate_record(make_record()) == []


def test_invariant_2_holds_for_an_assembled_record():
    rec = make_record()
    assert rec.text == BLOCK_SEP.join(b.text_of(rec.text) for b in rec.blocks)


def test_check_offsets_catches_out_of_range():
    rec = make_record()
    rec.blocks[-1] = Block(id=len(rec.blocks) - 1, type="paragraph",
                           start=0, end=len(rec.text) + 5)
    assert check_offsets(rec)


def test_check_offsets_catches_overlap():
    rec = make_record()
    rec.blocks[1] = Block(id=1, type="paragraph", start=0, end=10)
    assert any("overlaps" in f for f in check_offsets(rec))


def test_check_offsets_catches_a_non_dense_id():
    rec = make_record()
    rec.blocks[1] = Block(id=7, type="paragraph", start=rec.blocks[1].start,
                          end=rec.blocks[1].end)
    assert any("block id 7" in f for f in check_offsets(rec))


def test_check_roundtrip_catches_a_shifted_offset():
    rec = make_record()
    b = rec.blocks[1]
    rec.blocks[1] = Block(id=b.id, type=b.type, start=b.start + 1, end=b.end)
    assert check_roundtrip(rec)


def test_check_nonempty_catches_a_whitespace_block():
    rec = Record(doc_id="x", folder="f", format="pdf", role="main", converter="c",
                 tool={}, bundle_version="0", status="ok",
                 text="a  \n\nb", blocks=[Block(0, "paragraph", 1, 3)])
    assert check_nonempty_blocks(rec)


@pytest.mark.parametrize("kw,fragment", [
    ({"status": "nonsense"}, "bad status"),
    ({"role": "nonsense"}, "bad role"),
    ({"status": "error"}, "no error_class"),
])
def test_check_types_catches_bad_enums(kw, fragment):
    assert any(fragment in f for f in check_types(make_record(**kw)))


def test_check_types_catches_ok_with_no_blocks():
    rec = make_record(parts=[])
    rec.status = "ok"
    assert any("zero blocks" in f for f in check_types(rec))


def test_check_types_catches_empty_with_text():
    rec = make_record()
    rec.status = "empty"
    assert any("status empty" in f for f in check_types(rec))


def test_invariant_5_catches_a_duplicate_doc_id():
    a, b = make_record(), make_record()
    assert assert_unique_doc_ids([a, b])
    assert assert_unique_doc_ids([a]) == []


# --- the reportable projection ---------------------------------------------


def test_manifest_columns_exclude_text_and_rel_path():
    """The data-safety boundary, as an assertion.

    ``rel_path`` is the trap: it holds no document text, but a filename in this
    corpus is frequently the document title.
    """
    assert "text" not in MANIFEST_COLUMNS
    assert "rel_path" not in MANIFEST_COLUMNS
    assert "source_hash" not in MANIFEST_COLUMNS


def test_manifest_row_contains_exactly_the_declared_columns():
    row = make_record(rel_path="pdf/Sehr Spezifischer Titel.pdf").manifest_row()
    assert tuple(row) == MANIFEST_COLUMNS
    assert not any("Spezifischer" in str(v) for v in row.values())


def test_a_new_record_field_does_not_reach_the_manifest():
    """manifest_row names its columns rather than filtering the dataclass, so
    adding a field to Record cannot leak it by default."""
    rec = make_record()
    rec.meta["secret_title"] = "should never be reported"
    assert "secret_title" not in str(rec.manifest_row())


# --- serialization ---------------------------------------------------------


def test_json_roundtrip_is_exact():
    rec = make_record(meta={"pages": 3, "normalization": {"nfc": 1}})
    assert Record.from_json(rec.to_json()).to_json() == rec.to_json()


def test_json_is_byte_stable_across_calls():
    """Invariant 4 is checked by hashing output files, which only works if
    serialization is stable."""
    rec = make_record(meta={"b": 1, "a": 2})
    assert rec.to_json() == rec.to_json()
    assert '"a":2' in rec.to_json()  # sort_keys, compact separators


def test_from_dict_rejects_an_unknown_field():
    d = make_record().to_dict()
    d["surprise"] = 1
    with pytest.raises(SchemaError):
        Record.from_dict(d)


def test_jsonl_roundtrip(tmp_path):
    recs = [make_record(doc_id=f"sds_{i:08x}") for i in range(3)]
    p = tmp_path / "records.jsonl"
    assert write_jsonl(p, recs) == 3
    back = list(read_jsonl(p))
    assert [r.doc_id for r in back] == [r.doc_id for r in recs]
    assert all(validate_record(r) == [] for r in back)


def test_jsonl_is_written_with_unix_line_endings(tmp_path):
    """Code edited on Windows may run on Linux. A CRLF here makes the
    same run produce different file hashes on the two machines."""
    p = tmp_path / "records.jsonl"
    write_jsonl(p, [make_record()])
    assert b"\r\n" not in p.read_bytes()


def test_block_types_are_the_documented_set():
    assert BLOCK_TYPES == {
        "heading", "paragraph", "list_item", "table", "caption",
        "abstract", "slide_body", "slide_notes", "sds_section",
    }


def test_join_key_is_not_reportable():
    """A DOI is not document text, but it identifies a specific paper. Same
    handling as rel_path: it exists for the dedup join and never leaves."""
    assert "join_key" not in MANIFEST_COLUMNS
    row = make_record(join_key="10.9999/invented.2019.001").manifest_row()
    assert not any("10.9999" in str(v) for v in row.values())
