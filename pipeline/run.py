"""The conversion runner: files in scope -> records on disk, one folder at a
time.

What it owns
------------

Selecting files, sampling, resuming, routing to a converter, writing the
JSONL and the manifest, and counting what happened.

Resuming
--------

Every record carries a ``content_key`` = hash(file bytes + converter name +
converter version). A file whose key is unchanged is read back from the
existing records file instead of being converted again. So after a code
update, a run converts exactly the documents whose converter changed and no
others.

The ledger is the records file itself rather than a separate index. One fewer
thing to keep in sync, and a records file that was truncated mid-write simply
looks like fewer completed documents.

=========================== DATA-SAFETY BOUNDARY ===========================
This module writes document text to ``outputs/records/*.jsonl`` and prints
nothing but counts. The progress indicator shows a count and a percentage; it
must never show a file name, because a filename in this corpus is frequently
the document title.
============================================================================
"""

from __future__ import annotations

import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from . import ids
from .converters import route
from .inventory import FileRow, take_inventory
from .report import write_manifest
from .schema import Record, read_jsonl, write_jsonl

#: Subdirectory of outputs/records/ for auxiliary records. Kept out of the
#: top level so that `records/*.jsonl` means the corpus and nothing else.
AUXILIARY_SUBDIR = "auxiliary"


@dataclass
class RunResult:
    """What one stage run produced. Aggregates only; safe to report."""

    records: list[Record] = field(default_factory=list)
    converted: int = 0
    resumed: int = 0
    skipped: int = 0
    seconds: float = 0.0
    files_considered: int = 0
    sampled_from: int = 0
    auxiliary: int = 0

    def counts_by_status(self) -> dict[str, int]:
        return dict(Counter(r.status for r in self.records))

    def summary_lines(self) -> list[str]:
        lines = [
            f"files considered: {self.files_considered}",
            f"converted:        {self.converted}",
            f"resumed:          {self.resumed}",
            f"skipped:          {self.skipped}",
            f"records written:  {len(self.records)}",
            f"  of which auxiliary: {self.auxiliary}",
            f"elapsed:          {self.seconds:.1f}s",
        ]
        if self.sampled_from:
            lines.insert(1, f"sampled from:     {self.sampled_from}")
        return lines


class Progress:
    """A counter on one line. Deliberately not tqdm.

    tqdm would be a dependency for a progress line, and more importantly the
    obvious thing to put in a progress bar is the
    filename being processed. There is no filename here and no way to add one
    by accident.
    """

    def __init__(self, total: int, every: float = 2.0, stream=None):
        self.total = total
        self.every = every
        self.n = 0
        self.start = time.monotonic()
        self.last = 0.0
        self.stream = stream or sys.stdout

    def tick(self, n: int = 1) -> None:
        self.n += n
        now = time.monotonic() - self.start
        if now - self.last < self.every and self.n < self.total:
            return
        self.last = now
        pct = 100.0 * self.n / self.total if self.total else 100.0
        rate = self.n / now if now > 0 else 0.0
        eta = (self.total - self.n) / rate if rate > 0 else 0.0
        self.stream.write(
            f"\r  {self.n}/{self.total} ({pct:5.1f}%)  {rate:6.1f} docs/s  "
            f"eta {eta:5.0f}s   "
        )
        self.stream.flush()

    def done(self) -> None:
        elapsed = time.monotonic() - self.start
        self.stream.write(f"\r  {self.n}/{self.total} done in {elapsed:.1f}s"
                          f"{' ' * 30}\n")
        self.stream.flush()


def select_files(
    cfg: Any,
    folder: str,
    mode: str = "full",
) -> tuple[list[FileRow], int]:
    """In-scope files for one folder, sampled if asked.

    Sampling is stratified by extension and seeded from config, so "sample"
    means the same twenty files every time. A sample that moved between runs
    would make two reports incomparable, which is the one thing a sample has to
    avoid.
    """
    rows, _ = take_inventory(cfg.require_data_root('conversion'), cfg.folders_in_scope)
    in_scope = [r for r in rows
                if r.in_scope and ids.slugify(r.folder) == ids.slugify(folder)]
    total = len(in_scope)

    if mode != "sample":
        return in_scope, 0

    per_format = int(cfg.get("sample", "per_format", default=20))
    seed = int(cfg.get("sample", "seed", default=13))
    by_ext: dict[str, list[FileRow]] = defaultdict(list)
    for r in in_scope:
        by_ext[r.ext].append(r)

    picked: list[FileRow] = []
    for ext in sorted(by_ext):
        group = sorted(by_ext[ext], key=lambda r: r.file_id)
        rng = random.Random(f"{seed}:{ext}")
        picked.extend(group if len(group) <= per_format
                      else rng.sample(group, per_format))
    picked.sort(key=lambda r: r.file_id)
    return picked, total


def load_existing(path: Path) -> dict[str, list[Record]]:
    """Existing records keyed by ``meta.file_id``, for the resume check."""
    out: dict[str, list[Record]] = defaultdict(list)
    if not Path(path).is_file():
        return out
    try:
        for rec in read_jsonl(path):
            key = str(rec.meta.get("file_id", ""))
            if key:
                out[key].append(rec)
    except (OSError, ValueError):
        # A truncated or hand-edited records file is not worth dying over:
        # treat it as "nothing to resume" and convert everything again.
        return defaultdict(list)
    return out


def run_folder(
    cfg: Any,
    folder: str,
    bundle_version: str,
    mode: str = "full",
    force: bool = False,
    progress: bool = True,
    on_record: Callable[[Record], None] | None = None,
) -> RunResult:
    """Convert one folder. Never raises on a document; errors become records."""
    started = time.monotonic()
    files, sampled_from = select_files(cfg, folder, mode)
    result = RunResult(files_considered=len(files), sampled_from=sampled_from)

    out_path = cfg.records_dir / f"{ids.slugify(folder)}.jsonl"
    aux_path = cfg.records_dir / AUXILIARY_SUBDIR / f"{ids.slugify(folder)}.jsonl"
    existing: dict[str, list[Record]] = {}
    if not force:
        existing = load_existing(out_path)
        for key, recs in load_existing(aux_path).items():
            existing.setdefault(key, []).extend(recs)

    bar = Progress(len(files)) if progress and files else None

    for row in files:
        converter = route(row.folder, row.ext)
        if converter is None:
            result.skipped += 1
            if bar:
                bar.tick()
            continue

        full = cfg.data_root / row.folder / row.rel_path
        prior = existing.get(row.file_id, [])
        expected_key = None
        if prior:
            # Only hash the file when there is something to compare against.
            # Hashing 6 GB of lecture slides to discover there is no prior run
            # would be a slow way to learn nothing.
            expected_key = ids.content_key(
                ids.hash_file(full), converter.name, converter.version,
                converter.settings_fingerprint(cfg))

        if prior and all(r.content_key == expected_key for r in prior):
            result.records.extend(prior)
            result.resumed += len(prior)
            if bar:
                bar.tick()
            continue

        source_hash = ids.hash_file(full)
        produced = converter.convert(
            path=full, folder=row.folder, rel_path=row.rel_path, cfg=cfg,
            bundle_version=bundle_version, source_hash=source_hash,
        )
        records = produced if isinstance(produced, list) else [produced]
        for rec in records:
            if on_record:
                on_record(rec)
        result.records.extend(records)
        result.converted += len(records)
        if bar:
            bar.tick()

    if bar:
        bar.done()

    # Auxiliary records are converted like everything else --
    # counted, in the manifest, covered by invariant 5 -- but written to their
    # own file so that no downstream stage reading records/*.jsonl picks up a
    # GHS phrase list as if it were a safety data sheet. include_auxiliary puts
    # them back in the main file.
    main = [r for r in result.records
            if r.role != "auxiliary" or cfg.include_auxiliary]
    aux = [r for r in result.records
           if r.role == "auxiliary" and not cfg.include_auxiliary]
    result.auxiliary = len(aux)

    cfg.records_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_path, main)
    if aux:
        aux_path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(aux_path, aux)
    elif aux_path.is_file():
        aux_path.unlink()          # include_auxiliary was switched on
    result.seconds = time.monotonic() - started
    return result


def write_combined_manifest(cfg: Any, folders: Iterable[str] | None = None) -> int:
    """Rebuild ``outputs/manifest.csv`` from every records file on disk.

    Rebuilt rather than appended so the manifest always describes what is
    actually there. A manifest that accumulates rows across runs eventually
    describes a state that never existed.
    """
    records: list[Record] = []
    paths = sorted(cfg.records_dir.glob("*.jsonl"))
    paths += sorted((cfg.records_dir / AUXILIARY_SUBDIR).glob("*.jsonl"))
    for path in paths:
        records.extend(read_jsonl(path))
    return write_manifest(cfg.manifest_path, records)


def check_invariants(records: Sequence[Record]) -> dict[str, tuple[bool, int]]:
    """Every invariant over a run's records. Returns name -> (passed, failures)."""
    from .schema import INVARIANTS, assert_unique_doc_ids

    out: dict[str, tuple[bool, int]] = {}
    for name, check in INVARIANTS.items():
        n = sum(len(check(r)) for r in records)
        out[name] = (n == 0, n)
    dupes = assert_unique_doc_ids(records)
    out["5a_doc_ids_unique"] = (not dupes, len(dupes))
    return out


def check_coverage(records: Sequence[Record], files: Sequence[FileRow]) -> tuple[bool, int]:
    """Invariant 5: every in-scope file appears exactly once.

    Joined on ``meta.file_id`` rather than ``doc_id``, because a container
    expands: ``abstracts.jsonl`` is one file and many records, and all carry
    the same ``file_id``.
    """
    seen = {str(r.meta.get("file_id", "")) for r in records}
    expected = {r.file_id for r in files}
    missing = expected - seen
    return not missing, len(missing)
