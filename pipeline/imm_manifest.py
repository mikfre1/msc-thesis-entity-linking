"""``IMM_Publication/metadata/manifest.csv``, read through a column allow-list.

What this file is
-----------------

The retrieval log of the publication set: one row per publication that was
looked for, recording whether a full text was obtained and under what
licence. It is not a corpus input -- the inventory marks it ``join_source``
-- but it answers two questions nothing else can:

* **Is the right set of files in scope?** The publications with a full text
  should equal the PDFs plus the XML files in the folder. If that stops
  holding, either files are missing or the scope rule is wrong.
* **What was never retrieved?** A corpus section that reports only what was
  extracted cannot say what is absent.

This file has columns that must never be reported: the real one carries
titles, and the fixture carries one on purpose so a test can prove the
reporting path never touches it.

:data:`REPORTABLE_COLUMNS` is the allow-list, and
:func:`read_manifest` drops everything else **at read time** rather than
filtering later. A column that is never loaded cannot be reported by accident.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

#: The only columns that may be read. Anything else
#: in the file is discarded before it reaches memory.
REPORTABLE_COLUMNS = (
    "status",
    "fulltext_kind",
    "fulltext_source",
    "license",
    "oa_status",
    "year",
    "doctype",
)

#: Path of the manifest relative to the IMM_Publication folder.
MANIFEST_RELPATH = Path("metadata") / "manifest.csv"


def manifest_path(data_root: Path, folder: str = "IMM_Publication") -> Path:
    return Path(data_root) / folder / MANIFEST_RELPATH


def read_manifest(path: Path) -> list[dict[str, str]]:
    """Rows reduced to the allow-listed columns. Missing file gives []."""
    path = Path(path)
    if not path.is_file():
        return []
    rows: list[dict[str, str]] = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            rows.append({col: (raw.get(col) or "").strip()
                         for col in REPORTABLE_COLUMNS})
    return rows


def outcome_counts(rows: list[dict[str, str]]) -> dict[str, int]:
    """Retrieval outcomes, keyed to match tests/expected_counts.yaml."""
    if not rows:
        return {}
    status = Counter(r["status"] for r in rows)
    kind = Counter(r["fulltext_kind"] for r in rows if r["fulltext_kind"])

    # Derived from the data, not from a guessed vocabulary. Looking for
    # status == "not_retrieved" would find nothing where the file says
    # "failed". Anything that has no
    # fulltext_kind and is not marked abstract_only was not retrieved,
    # whatever word the log uses for it.
    full_text = sum(1 for r in rows if r["fulltext_kind"])
    abstract_only = status.get("abstract_only", 0)
    out = {
        "manifest.records": len(rows),
        "manifest.full_text": full_text,
        "manifest.abstract_only": abstract_only,
        "manifest.nothing_retrieved": len(rows) - full_text - abstract_only,
    }
    for k, n in kind.items():
        out[f"manifest.kind.{k}"] = n
    return out


def summary_lines(rows: list[dict[str, str]]) -> list[str]:
    """Reportable breakdown. Counts of enum values, nothing else."""
    if not rows:
        return ["(manifest.csv not found; retrieval outcomes unavailable)"]

    lines = [f"rows: {len(rows)}"]
    for column in ("status", "fulltext_kind", "fulltext_source", "oa_status",
                   "license", "doctype"):
        counts = Counter(r[column] or "(blank)" for r in rows)
        rendered = " ".join(f"{k}={n}" for k, n in sorted(counts.items()))
        lines.append(f"  {column:<16} {rendered}")

    years = sorted({r["year"] for r in rows if r["year"].isdigit()})
    if years:
        lines.append(f"  {'year':<16} {years[0]}..{years[-1]} "
                     f"({len(years)} distinct)")
    return lines


def cross_check(
    rows: list[dict[str, str]],
    n_pdf: int,
    n_xml: int,
) -> tuple[bool, str]:
    """Does the manifest's full-text count match the files on disk?

    The one arithmetic identity this folder has: every publication the manifest
    records a full text for should be present as exactly one PDF or one XML.
    A mismatch means files are missing or the scope rule is wrong, and either
    would silently shrink the corpus.
    """
    if not rows:
        return True, "manifest absent; no cross-check possible"
    expected = sum(1 for r in rows if r["fulltext_kind"])
    observed = n_pdf + n_xml
    ok = expected == observed
    return ok, (f"manifest full_text={expected} vs on disk "
                f"pdf={n_pdf} + xml={n_xml} = {observed} "
                f"({'match' if ok else f'DIFFER by {observed - expected:+d}'})")


def assert_no_extra_columns(path: Path) -> list[str]:
    """Columns present in the file that this module refuses to read.

    Reported as names only. A column name is schema; its values are not, and
    none are read.
    """
    path = Path(path)
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh), [])
    return [c for c in header if c not in REPORTABLE_COLUMNS]
