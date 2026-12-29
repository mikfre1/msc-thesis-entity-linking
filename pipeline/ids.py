"""Deterministic, path-free document identifiers.

Why a hash and not the relative path
------------------------------------

``doc_id`` is the join key between every artefact this pipeline produces: the
records, the manifest and the reports. Filenames in the corpus are frequently
the document title, so a path in a report is a disclosure. A hash is not.

The id is derived from ``folder`` and ``rel_path`` and, for container formats
that hold many documents in one file, a record index. Nothing about the id
depends on where the corpus is mounted, so the same file yields the same id on
every machine.

The prefix is human-useful and leaks nothing: ``sds_3f9a1c02`` says which
folder a record came from, which is exactly the granularity the data-handling
rules allow in anything that leaves the data machine.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

# Short, fixed folder prefixes. A hash alone would be unreadable in a report
# table; the folder is already reportable, so spending eight characters on it
# costs nothing and makes every diagnostic easier to read.
#
# Keys are matched case-insensitively against the on-disk folder name after
# slugification, so "Data Safety Sheets" and "Data_Safety_Sheets" both hit.
FOLDER_PREFIXES = {
    "imm_publication": "imm",
    "lecture_slides": "sld",
    "data_safety_sheets": "sds",
    "sop": "sop",
    "qm_handbuch": "qmh",
    # Spelled without the second "i" on disk. The corpus documentation spells it
    # correctly, which makes the documentation the thing that is wrong. Both
    # spellings map to the same prefix so a folder rename does not silently
    # renumber every id.
    "publkationen_handbuch_mol": "pub",
    "publikationen_handbuch_mol": "pub",
    "packungsbeilagen_bakteriologie": "pbb",
    "packungsbeilagen_serologie": "pbs",
    "eintrittsdokumente": "ein",
}

# Length of the hex digest kept. 8 hex characters is 32 bits, so by the birthday
# bound a collision becomes likely around ~77k documents in one folder. Folders of
# this corpus are far smaller, and `assert_unique_doc_ids` turns a collision
# into a loud failure rather than a silently merged pair of documents.
DIGEST_CHARS = 8

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def slugify(name: str) -> str:
    """Lowercase ASCII slug. Used for folder prefix lookup only, never for ids."""
    folded = unicodedata.normalize("NFKD", name)
    folded = folded.encode("ascii", "ignore").decode("ascii")
    return _NON_ALNUM.sub("_", folded.lower()).strip("_") or "unnamed"


def folder_prefix(folder: str) -> str:
    """Three-letter prefix for a folder, falling back to its own initials.

    An unknown folder gets a deterministic prefix rather than an error: the
    inventory walks whatever is on disk, and a folder nobody listed must still
    produce usable ids.
    """
    slug = slugify(folder)
    if slug in FOLDER_PREFIXES:
        return FOLDER_PREFIXES[slug]
    parts = [p for p in slug.split("_") if p]
    if len(parts) >= 3:
        return "".join(p[0] for p in parts[:3])
    return (slug + "xxx")[:3]


def make_doc_id(folder: str, rel_path: str, record_index: int | None = None) -> str:
    """Stable id for one document.

    ``rel_path`` is POSIX-normalized first, so a path collected on Windows and
    the same path collected on Linux produce the same id. Without that the
    entire output set would change identity when the run moves machines, and
    the resume ledger would re-extract everything.
    """
    key = f"{slugify(folder)}\x00{rel_path.replace(chr(92), '/')}"
    if record_index is not None:
        key = f"{key}\x00{record_index}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:DIGEST_CHARS]
    return f"{folder_prefix(folder)}_{digest}"


def content_key(
    file_hash: str,
    converter: str,
    converter_version: str,
    settings: str = "",
) -> str:
    """Resume key: same input, same converter, same settings means skip.

    Part of the schema rather than the runner because it decides which records
    survive a code update. A converter that changes its version string
    invalidates exactly its own documents and nothing else.

    ``settings`` is the gap this closes. Without it, editing
    ``imm.drop_references`` in config.yaml left every record on disk untouched,
    and the next run reported every document as resumed while serving text produced under
    the old setting. A configuration change that alters output has to
    invalidate that output, or resuming becomes a fast way to get a wrong
    answer.
    """
    return hashlib.sha256(
        f"{file_hash}\x00{converter}\x00{converter_version}\x00{settings}"
        .encode("utf-8")
    ).hexdigest()[:16]


def hash_file(path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file's bytes, for the resume ledger.

    Streamed: safety data sheets are small but lecture decks run to hundreds of
    megabytes, and reading one into memory to hash it is a needless way to fail.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def hash_text(text: str) -> str:
    """SHA-256 of normalized text. The exact-duplicate key, and the determinism
    check: two runs that produce different digests produced different text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
