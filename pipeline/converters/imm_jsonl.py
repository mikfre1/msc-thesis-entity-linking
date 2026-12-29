"""Publication abstracts from ``abstracts.jsonl``.

Library:      stdlib (json)
Keeps:        one abstract per record, plus rec_id/doi/pmid as the dedup join key
Drops:        title, journal, year and every other field -- they are metadata
              about the document, not the document
Blocks:       one ``abstract`` block per record; a record with no abstract text
              becomes a document with status ``empty``
Limitations:  a malformed line is counted and skipped, and does not shift the
              line numbers of the records after it

One file, many documents
------------------------

This is the only converter that returns a list. ``abstracts.jsonl`` holds
many records and therefore many documents, all sharing one ``file_id`` and one source
hash, distinguished by ``record_index`` in their ``doc_id``. The runner already
handles a converter returning several records; invariant 5 joins on ``file_id``
precisely so that a container expanding does not look like missing files.

Field names are probed, not assumed
-----------------------------------

The file's records carry ``rec_id``, ``doi``, ``pmid``, ``title``, ``year``,
``journal`` and ``abstract``, and this still probes a candidate list rather
than hard-coding ``abstract``. A schema that changes under a hard-coded key
gives empty documents and no error. A probe gives a count of which key was
used, in the report, where it is visible.

=========================== DATA-SAFETY BOUNDARY ===========================
``rec_id``/``doi``/``pmid`` go into ``Record.join_key``, never into ``meta``.
A deduplication needs them to match an abstract to the full text of the same article.
A DOI is not document text, but it identifies a specific paper, so it is
handled exactly like ``rel_path``: on the data machine only, out of the
manifest, out of every report.

What IS reported is which field name each record's text came from. A JSON key
is schema, not content, and "did we read the right field?" is unanswerable
without it.
============================================================================
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .. import ids
from ..report import sanitize_message
from ..schema import Record
from .base import Converter, Part, register

#: Candidate text fields, in priority order.
TEXT_KEYS = ("abstract", "abstractText", "abstract_text", "text", "body", "content")

#: Candidate identity fields, in priority order. The first one present wins,
#: so a record with both a DOI and a PMID joins on the DOI.
JOIN_KEYS = ("rec_id", "doi", "pmid", "id", "pmcid")


class ImmJsonl(Converter):
    name = "imm_jsonl"
    version = "0.1.0"
    library = "stdlib"
    extensions = (".jsonl",)
    role = "main"

    def extract(self, path: Path, cfg: Any) -> tuple[list[Part], dict[str, Any]]:
        # Unused: this converter overrides convert() because one file produces
        # many documents. Kept so the class still satisfies the interface.
        raise NotImplementedError("imm_jsonl overrides convert()")

    def convert(
        self,
        path: Path,
        folder: str,
        rel_path: str,
        cfg: Any,
        bundle_version: str,
        record_index: int | None = None,
        source_hash: str | None = None,
    ) -> list[Record]:
        """One record per line. Never raises; a bad line becomes a count."""
        file_id = ids.make_doc_id(folder, rel_path)
        fingerprint = self.settings_fingerprint(cfg)
        base = {
            "folder": folder,
            "format": "jsonl",
            "role": self.role,
            "converter": self.name,
            "tool": self.tool(),
            "bundle_version": bundle_version,
            "rel_path": rel_path,
            "source_hash": source_hash or "",
            "content_key": ids.content_key(
                source_hash or "", self.name, self.version, fingerprint),
        }

        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            rec = Record(doc_id=ids.make_doc_id(folder, rel_path), status="error",
                         error_class=type(exc).__name__, **base)
            rec.meta = {"file_id": file_id, "converter_version": self.version,
                        "settings_fingerprint": fingerprint,
                        "error_stem": sanitize_message(exc)}
            return [rec]

        records: list[Record] = []
        malformed = 0
        key_usage: dict[str, int] = {}
        no_text = 0

        for line_no, line in enumerate(raw.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                # Counted and skipped. Critically, the line number still
                # advances, so a malformed line does not renumber everything
                # after it -- and record_index is the line number, so a shift
                # would silently change every later doc_id.
                malformed += 1
                continue

            if not isinstance(obj, dict):
                malformed += 1
                continue

            text, key = _first_present(obj, TEXT_KEYS)
            join_key, _ = _first_present(obj, JOIN_KEYS)

            if key:
                key_usage[key] = key_usage.get(key, 0) + 1
            if not text.strip():
                no_text += 1

            rec = Record(
                doc_id=ids.make_doc_id(folder, rel_path, line_no),
                status="ok",
                join_key=str(join_key),
                **base,
            )
            rec.meta = {
                "file_id": file_id,
                "converter_version": self.version,
                "settings_fingerprint": fingerprint,
                "line": line_no,
                "text_field": key or "(none)",
                "has_join_key": bool(join_key),
            }
            parts: list[Part] = [("abstract", text, {"line": line_no})]
            rec.text, rec.blocks = self.normalize_parts(parts, cfg, rec.meta)
            if not rec.blocks:
                rec.status = "empty"
                rec.text = ""
            records.append(rec)

        # File-level counts, repeated on every record so the report can compute
        # them without needing to know which record came from which file.
        for rec in records:
            rec.meta["malformed_lines"] = malformed
            rec.meta["records_in_file"] = len(records)
            rec.meta["text_field_usage"] = dict(sorted(key_usage.items()))
            rec.meta["records_without_text"] = no_text

        return records


def _first_present(obj: dict[str, Any], keys: tuple[str, ...]) -> tuple[str, str]:
    """First non-empty value among ``keys``, with the key that supplied it."""
    for key in keys:
        value = obj.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text, key
    return "", ""


register(ImmJsonl(), folders=["IMM_Publication"])
