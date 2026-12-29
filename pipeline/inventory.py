"""File-level census of every folder under ``data_root``. Opens nothing.

What it is for
--------------

Three separate jobs, which is why it runs before any converter:

1. **The Data chapter's file table.** All nine folders, counted by format and
   by disk size, including the six that are never converted. A corpus section
   that describes only the parts that were used is a corpus section that
   invites the question it failed to answer.
2. **The denominator.** Invariant 5 is "every input file in scope appears
   exactly once in the manifest". That check needs a list of what was on disk,
   produced independently of the thing being checked.
3. **Catching the folder that is not there.** The corpus has a folder spelled
   ``Publkationen Handbuch MOL`` on disk, missing the second "i". Anything that
   trusts the documented spelling silently finds nothing. The inventory reports
   what exists, then says which configured folders it could not find.

It reads names, sizes and modification times from the directory entry. It never
opens a file, so it is safe to run on a corpus with encrypted, corrupt or
enormous members, and it costs one stat per file.
"""

from __future__ import annotations

import csv
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

from . import ids

#: Formats a converter exists for. Anything else is counted and skipped.
CONVERTIBLE = frozenset({".pdf", ".xml", ".jsonl", ".pptx", ".docx", ".xlsx"})

#: Legacy binary Office formats. Present in the corpus, unreadable without a
#: converter, and out of scope. Counted separately from "other" so
#: the Data chapter can state how much of the corpus was lost to file format
#: rather than to extraction failure -- those are different findings.
LEGACY = frozenset({".doc", ".ppt", ".xls", ".pps", ".dot", ".xlt", ".pot"})

#: Directory names skipped wherever they appear. Editor and OS droppings, plus
#: anything that looks like a previous run's output living inside the corpus.
SKIP_DIRS = frozenset({
    ".git", ".svn", "__pycache__", ".ipynb_checkpoints", ".DS_Store",
    "outputs", "cache", "pipeline_work",
})

#: Files skipped wherever they appear.
SKIP_FILES = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})

#: Per-folder scope rules. A folder absent from this mapping is walked whole.
#:
#: IMM_Publication is the only folder with an internal policy: the earlier
#: triage settled that only the pdf/ and xml/ subtrees plus abstracts.jsonl are
#: in scope. metadata/manifest.csv is readable BY CODE for the dedup join and
#: the retrieval-outcome statistics, but only a fixed column allow-list of it
#: may be reported, so it is marked as a join source rather than an input.
FOLDER_SCOPE: dict[str, dict[str, Any]] = {
    "imm_publication": {
        "include_subpaths": ("pdf", "xml", "abstracts.jsonl"),
        "join_sources": ("metadata/manifest.csv",),
    },
}

#: Columns of outputs/inventory.csv. No path, by the same rule as the manifest.
INVENTORY_COLUMNS = (
    "file_id", "folder", "subtree", "ext", "size_bytes",
    "in_scope", "disposition",
)


@dataclass(frozen=True, slots=True)
class FileRow:
    """One file on disk. ``file_id`` is the path-free identity used everywhere.

    ``subtree`` is the first path component below the folder, or ``"."`` for a
    file sitting directly in it. It is the one piece of path structure that is
    reportable: "pdf" and "xml" are policy categories set by the corpus owner,
    not document titles.
    """

    file_id: str
    folder: str
    subtree: str
    ext: str
    size_bytes: int
    in_scope: bool
    disposition: str  # convert | skip_out_of_scope | skip_legacy | skip_format |
                      # skip_folder_not_in_scope | join_source

    # data-machine only, like Record.rel_path -- never written to the csv
    rel_path: str = ""


def _disposition(ext: str, in_scope_folder: bool, in_scope_path: bool) -> str:
    if ext in LEGACY:
        return "skip_legacy"
    if not in_scope_folder:
        return "skip_folder_not_in_scope"
    if not in_scope_path:
        return "skip_out_of_scope"
    if ext not in CONVERTIBLE:
        return "skip_format"
    return "convert"


def _in_scope_path(folder_slug: str, rel_parts: Sequence[str]) -> tuple[bool, str]:
    """Apply the per-folder subtree policy. Returns (in_scope, is_join_source)."""
    rule = FOLDER_SCOPE.get(folder_slug)
    rel = "/".join(rel_parts)
    if not rule:
        return True, False
    for js in rule.get("join_sources", ()):
        if rel == js:
            return False, True
    allowed = rule.get("include_subpaths")
    if not allowed:
        return True, False
    head = rel_parts[0] if rel_parts else ""
    return (head in allowed or rel in allowed), False


def walk_folder(
    folder_dir: Path,
    folder: str,
    in_scope_folder: bool,
) -> Iterator[FileRow]:
    """Yield one FileRow per file. Sorted, so two runs agree byte for byte."""
    folder_dir = Path(folder_dir)
    folder_slug = ids.slugify(folder)

    for dirpath, dirnames, filenames in os.walk(folder_dir):
        # Prune in place so os.walk does not descend. Sorted for determinism:
        # the ledger and the output files must not depend on filesystem order.
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            if name in SKIP_FILES or name.startswith("~$"):
                continue
            full = Path(dirpath) / name
            rel = full.relative_to(folder_dir).as_posix()
            rel_parts = rel.split("/")
            ext = full.suffix.lower()

            path_ok, is_join = _in_scope_path(folder_slug, rel_parts)
            if is_join:
                disposition = "join_source"
                in_scope = False
            else:
                disposition = _disposition(ext, in_scope_folder, path_ok)
                in_scope = disposition == "convert"

            try:
                size = full.stat().st_size
            except OSError:
                # A file that cannot be stat'ed still exists and still counts.
                # Recording -1 keeps it in the census and makes it findable.
                size = -1

            yield FileRow(
                file_id=ids.make_doc_id(folder, rel),
                folder=folder,
                subtree=rel_parts[0] if len(rel_parts) > 1 else ".",
                ext=ext or "(none)",
                size_bytes=size,
                in_scope=in_scope,
                disposition=disposition,
                rel_path=rel,
            )


def take_inventory(
    data_root: Path,
    folders_in_scope: Sequence[str],
) -> tuple[list[FileRow], list[str]]:
    """Walk every folder under ``data_root``.

    Returns the rows and a list of configured folders that are not on disk --
    the check that catches a misspelling before it becomes a silently empty
    stage.
    """
    data_root = Path(data_root)
    scope_slugs = {ids.slugify(f) for f in folders_in_scope}

    on_disk = sorted(
        (p for p in data_root.iterdir() if p.is_dir() and p.name not in SKIP_DIRS),
        key=lambda p: p.name,
    )
    found_slugs = {ids.slugify(p.name) for p in on_disk}
    missing = [f for f in folders_in_scope if ids.slugify(f) not in found_slugs]

    rows: list[FileRow] = []
    for folder_dir in on_disk:
        rows.extend(walk_folder(
            folder_dir,
            folder_dir.name,
            in_scope_folder=ids.slugify(folder_dir.name) in scope_slugs,
        ))
    return rows, missing


# --------------------------------------------------------------------------
# output and reporting
# --------------------------------------------------------------------------


def write_inventory(path: Path, rows: Sequence[FileRow]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(INVENTORY_COLUMNS),
                                lineterminator="\n")
        writer.writeheader()
        for r in rows:
            d = asdict(r)
            writer.writerow({c: d[c] for c in INVENTORY_COLUMNS})
    return len(rows)


def read_inventory(path: Path) -> list[FileRow]:
    """Read back the csv. ``rel_path`` comes back empty -- it was never written."""
    out: list[FileRow] = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for d in csv.DictReader(fh):
            out.append(FileRow(
                file_id=d["file_id"], folder=d["folder"], subtree=d["subtree"],
                ext=d["ext"], size_bytes=int(d["size_bytes"]),
                in_scope=d["in_scope"] == "True", disposition=d["disposition"],
            ))
    return out


def census(rows: Sequence[FileRow]) -> list[str]:
    """Per-folder, per-format counts and sizes. The Data chapter's file table."""
    by_folder: dict[str, Counter] = defaultdict(Counter)
    size_by_folder: dict[str, int] = defaultdict(int)
    for r in rows:
        by_folder[r.folder][r.ext] += 1
        size_by_folder[r.folder] += max(r.size_bytes, 0)

    lines = []
    for folder in sorted(by_folder):
        c = by_folder[folder]
        total = sum(c.values())
        mb = size_by_folder[folder] / (1024 * 1024)
        formats = " ".join(f"{ext}={n}" for ext, n in sorted(c.items()))
        lines.append(f"{folder:<32} files={total:<6} size={mb:>9.1f}MB  {formats}")
    return lines or ["(no folders found)"]


def disposition_summary(rows: Sequence[FileRow]) -> list[str]:
    by: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by[r.folder][r.disposition] += 1
    lines = []
    for folder in sorted(by):
        parts = " ".join(f"{k}={v}" for k, v in sorted(by[folder].items()))
        lines.append(f"{folder:<32} {parts}")
    return lines or ["(nothing to dispose of)"]


def excluded_convertible(rows: Sequence[FileRow]) -> list[str]:
    """Files we COULD have converted but did not, grouped by folder and reason.

    The gap this closes: the first real inventory run showed IMM_Publication
    holding two .jsonl files where the scope policy names only
    ``abstracts.jsonl``. Nothing in the report said so -- the second one was
    folded into a ``skip_out_of_scope=4`` alongside two csv and a log, and the
    only way to notice was to subtract the extension counts by hand.

    A file in a format we can read that we chose not to read is a *decision*,
    and decisions belong in the report where they can be argued with. Formats
    we cannot read (.lnk, .log) are listed separately, because those are facts
    about the corpus rather than choices we made.
    """
    from collections import defaultdict

    chosen: dict[tuple[str, str, str], int] = defaultdict(int)
    unreadable: dict[tuple[str, str], int] = defaultdict(int)
    for r in rows:
        if r.in_scope or r.disposition == "join_source":
            continue
        if r.ext in CONVERTIBLE:
            chosen[(r.folder, r.ext, r.disposition)] += 1
        elif r.ext not in LEGACY:
            unreadable[(r.folder, r.ext)] += 1

    lines: list[str] = []
    interesting = {k: v for k, v in chosen.items()
                   if k[2] != "skip_folder_not_in_scope"}
    if interesting:
        lines.append("convertible format, excluded by policy:")
        for (folder, ext, why), n in sorted(interesting.items()):
            lines.append(f"  {folder:<32} {ext:<7} {why:<22} n={n}")
    if unreadable:
        lines.append("format we have no converter for:")
        for (folder, ext), n in sorted(unreadable.items()):
            lines.append(f"  {folder:<32} {ext:<7} n={n}")
    return lines or ["(nothing excluded that we could have read)"]


def scope_counts(rows: Sequence[FileRow]) -> dict[str, int]:
    """Observed counts keyed to match tests/expected_counts.yaml."""
    out: dict[str, int] = {}
    in_scope = [r for r in rows if r.in_scope]
    out["total_files_all_folders"] = len(rows)
    out["total_in_scope"] = len(in_scope)
    per_folder: Counter = Counter(r.folder for r in in_scope)
    for folder, n in per_folder.items():
        out[f"in_scope.{ids.slugify(folder)}"] = n
    per_ff: Counter = Counter(
        (ids.slugify(r.folder), r.ext.lstrip(".")) for r in in_scope
    )
    for (folder, ext), n in per_ff.items():
        out[f"in_scope.{folder}.{ext}"] = n
    all_folders: Counter = Counter(r.folder for r in rows)
    for folder, n in all_folders.items():
        out[f"all_files.{ids.slugify(folder)}"] = n
    return out
