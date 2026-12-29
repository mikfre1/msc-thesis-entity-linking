"""The output schema: ``Block``, ``Record``, their JSON form, and the invariants.

One record per document, one JSONL file per folder. Every downstream stage --
dedup, language id, statistics, and eventually the recogniser -- reads this and
nothing else, so this module is the contract the rest of the project is written
against.

Offsets
-------

``Record.text`` is the whole document as one normalized string. Every block
carries ``start``/``end`` into *that* string, not into the source file. Blocks
tile the text exactly, separated by ``BLOCK_SEP``::

    text == BLOCK_SEP.join(text[b.start:b.end] for b in blocks)

Converters never compute offsets themselves. They emit ``(type, text, locator)``
triples and call :func:`assemble`, which does the joining and the arithmetic.
That is deliberate: offset arithmetic done seven times in seven converters is
offset arithmetic done wrong at least once, and the failure is silent.

What an offset does NOT give you
--------------------------------

Normalization de-hyphenates line breaks and collapses whitespace, so a block's
text is not a substring of the source file. Character-exact mapping back into
the PDF or the XML is **not** a property of this pipeline. ``Block.locator`` is the traceability mechanism, and it is coarse
on purpose: page, slide, shape, XPath, JSONL line.

=========================== DATA-SAFETY BOUNDARY ===========================
``Record.text`` and ``Record.rel_path`` are the two fields that must never
leave the data machine.

``text`` is obvious. ``rel_path`` is the trap: it carries no document text, but
filenames in this corpus are frequently the document title, so it is a
disclosure in exactly the same way. It lives here because dedup and the
markdown comparison need to match documents by path, and because the records
file already holds the full text -- adding a path to the most-classified
artefact changes nothing about how that artefact is handled.

The rule that follows: ``manifest_row()`` and everything in ``report.py`` are
built from an explicit column list that contains neither field, and a test
asserts it. Nothing else may read ``rel_path``.
============================================================================
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Iterator, Sequence

SCHEMA_VERSION = "2.0.0"

#: Blocks are joined with exactly this. Changing it changes every offset in
#: every record, so it is a constant and not a setting.
BLOCK_SEP = "\n\n"

#: A closed set: a small vocabulary lets the statistics report block types
#: without a legend three pages long.
BLOCK_TYPES = frozenset({
    "heading",
    "paragraph",
    "list_item",
    "table",        # linearized: cells joined by " | ", rows by newline
    "caption",
    "abstract",
    "slide_body",
    "slide_notes",
    "sds_section",
})

#: ok      text was extracted
#: empty   the converter ran cleanly and found no text (scanned, or truly blank)
#: error   the converter raised; error_class says which exception
#: skipped policy excluded it (legacy format, out-of-scope subtree, auxiliary)
STATUSES = frozenset({"ok", "empty", "error", "skipped"})

#: main documents are the corpus. auxiliary ones (the SDS phrase lists and
#: chemical inventories) are converted so they are counted and traceable, but
#: excluded from the corpus by default -- they are reference material about
#: documents rather than documents.
ROLES = frozenset({"main", "auxiliary"})

#: Columns of outputs/manifest.csv. This tuple is the allow-list: neither
#: ``text`` nor ``rel_path`` appears, and test_schema.py pins that.
MANIFEST_COLUMNS = (
    "doc_id",
    "folder",
    "format",
    "role",
    "converter",
    "tool_name",
    "tool_version",
    "bundle_version",
    "status",
    "error_class",
    "n_blocks",
    "n_chars",
)


class SchemaError(ValueError):
    """A record violated the schema or an invariant. Carries the doc_id and
    never the offending text -- an exception message ends up in a report."""


@dataclass(frozen=True, slots=True)
class Block:
    """One addressable span of ``Record.text``."""

    id: int
    type: str
    start: int
    end: int
    locator: dict[str, Any] = field(default_factory=dict)

    @property
    def n_chars(self) -> int:
        return self.end - self.start

    def text_of(self, text: str) -> str:
        """The block's own characters.

        Named so that grepping a reporting module for ``.text`` finds nothing:
        this is the only way to get characters out of a block, and every call
        site is therefore something to look at twice.
        """
        return text[self.start:self.end]


@dataclass
class Record:
    """Everything one source document produced."""

    doc_id: str
    folder: str
    format: str
    role: str
    converter: str
    tool: dict[str, str]
    bundle_version: str
    status: str
    text: str = ""
    blocks: list[Block] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    error_class: str | None = None

    # --- data-machine-only fields, never reported -------------------------
    rel_path: str = ""
    source_hash: str = ""
    content_key: str = ""

    #: Publication identity (rec_id / doi / pmid), for joining abstracts to the
    #: full texts of the same article. Same handling as rel_path: it
    #: is not document text, but a DOI identifies a specific paper and so is a
    #: disclosure. Never in the manifest, never in a report.
    join_key: str = ""

    schema_version: str = SCHEMA_VERSION

    @property
    def n_chars(self) -> int:
        return len(self.text)

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    def block_type_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for b in self.blocks:
            counts[b.type] = counts.get(b.type, 0) + 1
        return counts

    def manifest_row(self) -> dict[str, Any]:
        """The reportable projection.

        Built by naming every column explicitly rather than by filtering the
        dataclass, so a field added to ``Record`` later cannot reach the
        manifest just by existing.
        """
        source = {
            "doc_id": self.doc_id,
            "folder": self.folder,
            "format": self.format,
            "role": self.role,
            "converter": self.converter,
            "tool_name": self.tool.get("name", ""),
            "tool_version": self.tool.get("version", ""),
            "bundle_version": self.bundle_version,
            "status": self.status,
            "error_class": self.error_class or "",
            "n_blocks": self.n_blocks,
            "n_chars": self.n_chars,
        }
        return {col: source[col] for col in MANIFEST_COLUMNS}

    # --- serialization ----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["blocks"] = [asdict(b) for b in self.blocks]
        return d

    def to_json(self) -> str:
        """One line of JSONL.

        ``sort_keys`` with no separator padding: two runs that produce the same
        record must produce the same bytes, which is what lets the determinism
        invariant be checked by hashing the output file.
        """
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Record":
        d = dict(d)
        d["blocks"] = [Block(**b) for b in d.get("blocks", [])]
        d.pop("schema_version", None)
        known = {f for f in cls.__dataclass_fields__ if f != "schema_version"}
        unknown = set(d) - known
        if unknown:
            raise SchemaError(f"unknown record fields: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_json(cls, line: str) -> "Record":
        return cls.from_dict(json.loads(line))


def assemble(
    parts: Iterable[tuple[str, str, dict[str, Any]]],
) -> tuple[str, list[Block]]:
    """Turn ``(type, text, locator)`` triples into a document text plus blocks.

    The single place offsets are computed. Empty and whitespace-only parts are
    dropped rather than kept as zero-length blocks, which is what makes
    invariant 3 hold by construction instead of by inspection.

    Blocks are numbered after the drop, so ``Block.id`` is always a dense index
    into ``Record.blocks`` and can be used to address one directly.
    """
    kept: list[tuple[str, str, dict[str, Any]]] = []
    for btype, text, locator in parts:
        if btype not in BLOCK_TYPES:
            raise SchemaError(f"unknown block type: {btype!r}")
        stripped = text.strip()
        if stripped:
            kept.append((btype, stripped, locator))

    blocks: list[Block] = []
    cursor = 0
    for idx, (btype, text, locator) in enumerate(kept):
        blocks.append(Block(id=idx, type=btype, start=cursor,
                            end=cursor + len(text), locator=dict(locator)))
        cursor += len(text) + len(BLOCK_SEP)

    return BLOCK_SEP.join(t for _, t, _ in kept), blocks


# --------------------------------------------------------------------------
# invariants
#
# Each returns a list of human-readable failures; an empty list is a pass.
# They return rather than raise so a report can say "3 documents
# failed check 2" instead of stopping at the first one -- on a run this long,
# the shape of the failures matters more than the first instance of one.
# --------------------------------------------------------------------------


def check_offsets(rec: Record) -> list[str]:
    """Invariant 1: in range, sorted, non-overlapping, ids dense."""
    fails: list[str] = []
    n = len(rec.text)
    prev_end = -1
    for i, b in enumerate(rec.blocks):
        if b.id != i:
            fails.append(f"{rec.doc_id}: block id {b.id} at position {i}")
        if not (0 <= b.start < b.end <= n):
            fails.append(f"{rec.doc_id}: block {b.id} offsets {b.start}..{b.end} "
                         f"outside 0..{n}")
            continue
        if b.start < prev_end:
            fails.append(f"{rec.doc_id}: block {b.id} overlaps previous")
        prev_end = b.end
    return fails


def check_roundtrip(rec: Record) -> list[str]:
    """Invariant 2: the blocks reconstruct the text exactly.

    The failure message reports lengths, not content: it says how far off the
    reconstruction is without quoting a character of the document.
    """
    rebuilt = BLOCK_SEP.join(b.text_of(rec.text) for b in rec.blocks)
    if rebuilt == rec.text:
        return []
    return [f"{rec.doc_id}: roundtrip mismatch, rebuilt {len(rebuilt)} chars "
            f"vs text {len(rec.text)} chars"]


def check_nonempty_blocks(rec: Record) -> list[str]:
    """Invariant 3: no block is empty after stripping."""
    return [f"{rec.doc_id}: block {b.id} is empty after stripping"
            for b in rec.blocks if not b.text_of(rec.text).strip()]


def check_types(rec: Record) -> list[str]:
    """Enum hygiene, plus the status/content agreements.

    Cheap, and it catches a converter inventing a block type long before that
    type turns up as a mystery column in a statistics table.
    """
    fails: list[str] = []
    if rec.status not in STATUSES:
        fails.append(f"{rec.doc_id}: bad status {rec.status!r}")
    if rec.role not in ROLES:
        fails.append(f"{rec.doc_id}: bad role {rec.role!r}")
    for b in rec.blocks:
        if b.type not in BLOCK_TYPES:
            fails.append(f"{rec.doc_id}: bad block type {b.type!r}")
    if rec.status == "ok" and not rec.blocks:
        fails.append(f"{rec.doc_id}: status ok with zero blocks")
    if rec.status == "empty" and rec.text:
        fails.append(f"{rec.doc_id}: status empty with {len(rec.text)} chars")
    if rec.status == "error" and not rec.error_class:
        fails.append(f"{rec.doc_id}: status error with no error_class")
    return fails


#: Invariant name -> checker. The convert step iterates this, so a new
#: invariant shows up in its report without anything else being edited.
INVARIANTS = {
    "1_offsets_in_range": check_offsets,
    "2_blocks_reconstruct_text": check_roundtrip,
    "3_no_empty_blocks": check_nonempty_blocks,
    "4_enums_and_status": check_types,
}


def validate_record(rec: Record) -> list[str]:
    fails: list[str] = []
    for check in INVARIANTS.values():
        fails.extend(check(rec))
    return fails


def assert_unique_doc_ids(records: Sequence[Record]) -> list[str]:
    """Invariant 5, first half: no id serves two documents.

    Separate from ``validate_record`` because it is a property of a set, not of
    a record. The second half -- every input file appears exactly once -- is
    checked in report.py against the inventory, which is the only place that
    knows what was actually on disk.
    """
    seen: dict[str, int] = {}
    for r in records:
        seen[r.doc_id] = seen.get(r.doc_id, 0) + 1
    return [f"doc_id {d} used by {n} records" for d, n in seen.items() if n > 1]


# --------------------------------------------------------------------------
# JSONL io
# --------------------------------------------------------------------------


def write_jsonl(path, records: Iterable[Record]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(rec.to_json())
            fh.write("\n")
            n += 1
    return n


def read_jsonl(path) -> Iterator[Record]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield Record.from_json(line)
