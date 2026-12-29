"""Aggregate-only diagnostics, and the report block every step prints and
saves under ``<work_root>/reports/``.

Reports hold counts, shares, quantiles, ids and settings -- never document
text -- so that they can be read and shared away from the data. The rules:

* Documents are named by ``doc_id`` and never by path. ``Record.rel_path``
  exists, and nothing here reads it -- ``test_report.py`` asserts that by
  running a report over records whose paths are distinctive strings and
  checking that none of them appear in the output.
* Exception messages are reduced to a class plus a sanitized stem
  (:func:`sanitize_message`). Library exceptions quote their input.
* Numbers only. Every section is counts, shares, or quantiles.

Every string this module returns is ASCII, and :func:`print_report`
reconfigures stdout when it can: on Windows, ``sys.stdout`` defaults to
cp1252 and printing a single "fi" ligature would raise ``UnicodeEncodeError``.
"""

from __future__ import annotations

import platform
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .schema import INVARIANTS, MANIFEST_COLUMNS, Record

#: Hard cap on a sanitized exception stem.
STEM_CHARS = 80

# --- sanitizer patterns ---------------------------------------------------
# Order matters: paths go before quotes, because a quoted path should be
# removed as a path rather than reduced to a bare filename by the quote rule.

#: Anything with a path separator and a neighbour, plus Windows drive letters
#: and UNC prefixes. Greedy on purpose -- over-redaction costs a diagnostic,
#: under-redaction costs a disclosure.
_PATHISH = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\|/)[^\s'\"]*"
    r"|[\w.\-]+[\\/][\w.\-\\/]*"
)

#: A bare filename: a token with a known-ish extension and no separator. In
#: this corpus a filename is frequently the document title.
_FILENAME = re.compile(
    r"\b[\w\-. ]{1,120}\.(?:pdf|docx?|pptx?|xlsx?|xml|jsonl|json|txt|csv|zip|"
    r"png|jpe?g|tiff?|emf|wmf)\b",
    re.IGNORECASE,
)

#: Quoted spans. Libraries quote the input that broke them; that input is the
#: document. Backticks included -- lxml uses them.
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"|`[^`]*`")

#: Numbers of more than four digits. Page 12 and section 3 are diagnostics;
#: a 7-digit PMID, an ISBN or a byte offset into a document are identifiers.
_LONG_NUMBER = re.compile(r"\b\d{5,}\b")

#: DOIs, which are neither quoted nor path-like nor long-number-shaped.
_DOI = re.compile(r"\b10\.\d{4,9}/\S+", re.IGNORECASE)

#: Anything left that is not plainly safe. Applied last: collapses runs of
#: non-ASCII to a marker so a message in German or with a stray glyph cannot
#: smuggle content through, and so the output is ASCII for Windows stdout.
_NON_ASCII = re.compile(r"[^\x20-\x7e]+")

_WS = re.compile(r"\s+")


def sanitize_message(exc: BaseException | str) -> str:
    """Reduce an exception to a message stem safe to show in a report.

    Removes, in order: DOIs, path-like tokens, bare filenames, quoted spans,
    numbers longer than four digits, and any non-ASCII run. Truncates to
    ``STEM_CHARS``.

    What survives is the library's own wording -- "unsupported font encoding",
    "not a zip file", "premature end of data" -- which is exactly what makes an
    error class actionable and contains nothing from the document.
    """
    text = str(exc)
    for pattern, replacement in (
        (_DOI, " <doi> "),
        (_PATHISH, " <path> "),
        (_FILENAME, " <file> "),
        (_QUOTED, " <q> "),
        (_LONG_NUMBER, " <n> "),
        (_NON_ASCII, " <x> "),
    ):
        text = pattern.sub(replacement, text)
    text = _WS.sub(" ", text).strip()
    if len(text) > STEM_CHARS:
        text = text[:STEM_CHARS].rstrip() + "..."
    return text or "(empty)"


# --------------------------------------------------------------------------
# small statistics
# --------------------------------------------------------------------------


def quantiles(values: Sequence[float]) -> dict[str, float]:
    """min / p25 / median / p75 / max. Empty input gives zeros, not an error.

    Nearest-rank rather than interpolated: these describe counts of characters
    and blocks, and reporting a median of 417.5 blocks would be a false
    precision that invites the reader to trust the third digit.
    """
    if not values:
        return {k: 0 for k in ("min", "p25", "median", "p75", "max")}
    s = sorted(values)
    n = len(s)

    def at(q: float) -> float:
        return s[min(n - 1, max(0, int(round(q * (n - 1)))))]

    return {"min": s[0], "p25": at(0.25), "median": at(0.5),
            "p75": at(0.75), "max": s[-1]}


def fmt_quantiles(q: Mapping[str, float]) -> str:
    return "/".join(f"{q[k]:g}" for k in ("min", "p25", "median", "p75", "max"))


# --------------------------------------------------------------------------
# report sections
# --------------------------------------------------------------------------


def env_line() -> str:
    """Python, OS, and the versions of every library that changes output.

    The package list is not decoration. Every one of these can change extracted
    text without changing any code, and a number in the thesis that cannot be
    traced to the versions that produced it is a number that has to be produced
    again.
    """
    import importlib.metadata as md

    packages = ["pymupdf", "lxml", "python-pptx", "python-docx", "openpyxl",
                "pyyaml", "lingua-language-detector", "py3langid"]
    versions = []
    for p in packages:
        try:
            versions.append(f"{p}=={md.version(p)}")
        except md.PackageNotFoundError:
            versions.append(f"{p}==absent")
    return (f"env: python={platform.python_version()} "
            f"os={platform.system()}-{platform.release()} "
            f"packages={' '.join(versions)}")


def status_section(records: Sequence[Record]) -> list[str]:
    by_conv: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        by_conv[r.converter][r.status] += 1
    lines = []
    for conv in sorted(by_conv):
        c = by_conv[conv]
        total = sum(c.values())
        parts = " ".join(f"{k}={c[k]}" for k in ("ok", "empty", "error", "skipped") if c[k])
        lines.append(f"  {conv:<14} n={total:<6} {parts}")
    return lines or ["  (no records)"]


def error_section(records: Sequence[Record], top: int = 10) -> list[str]:
    counts: Counter = Counter()
    for r in records:
        if r.status == "error":
            stem = str(r.meta.get("error_stem", ""))[:STEM_CHARS]
            counts[(r.converter, r.error_class or "?", stem)] += 1
    if not counts:
        return ["  (none)"]
    lines = []
    for (conv, cls, stem), n in counts.most_common(top):
        lines.append(f"  {n:>5}x {conv}/{cls}: {stem}")
    if len(counts) > top:
        lines.append(f"  ... and {len(counts) - top} more distinct error stems")
    return lines


def block_section(records: Sequence[Record]) -> list[str]:
    by_conv: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        if r.status == "ok":
            by_conv[r.converter].append(r)

    lines = []
    for conv in sorted(by_conv):
        rs = by_conv[conv]
        per_doc = quantiles([r.n_blocks for r in rs])
        chars = quantiles([b.n_chars for r in rs for b in r.blocks])
        types: Counter = Counter()
        for r in rs:
            types.update(r.block_type_counts())
        lines.append(f"  {conv}: docs={len(rs)} chars={sum(r.n_chars for r in rs)}")
        lines.append(f"    blocks/doc  {fmt_quantiles(per_doc)}")
        lines.append(f"    chars/block {fmt_quantiles(chars)}")
        lines.append("    types       " +
                     " ".join(f"{t}={n}" for t, n in sorted(types.items())))
    return lines or ["  (no successful records)"]


def normalization_section(records: Sequence[Record]) -> list[str]:
    total: Counter = Counter()
    docs_touched: Counter = Counter()
    for r in records:
        for rule, n in (r.meta.get("normalization") or {}).items():
            total[rule] += n
            if n:
                docs_touched[rule] += 1
    if not total:
        return ["  (no records carried normalization counts)"]
    return [f"  {rule:<12} fired={total[rule]:<9} in {docs_touched[rule]} docs"
            for rule in sorted(total)]


def invariant_section(records: Sequence[Record]) -> list[str]:
    lines = []
    for name, check in INVARIANTS.items():
        failures = 0
        failing_docs = set()
        for r in records:
            fails = check(r)
            if fails:
                failures += len(fails)
                failing_docs.add(r.doc_id)
        verdict = "PASS" if not failures else "FAIL"
        lines.append(f"  {verdict}  {name:<28} "
                     f"failures={failures} docs={len(failing_docs)}")
    return lines


# --------------------------------------------------------------------------
# the block
# --------------------------------------------------------------------------


def settings_section(settings: Mapping[str, Any] | None) -> list[str]:
    """The configuration values actually in force for this run. Not the same
    as printing config.yaml: a setting can come from the file or from the
    defaults in ``config.py``, and the run behaves according to whichever won,
    so the effective value belongs in the report as a value."""
    if not settings:
        return ["(none reported)"]
    # ascii() rather than repr(): a setting is configuration, not document
    # text, and it should read back exactly. repr() would leave an umlaut in a
    # heading pattern for the ASCII safety net to turn into "?"; ascii()
    # writes it as an escape.
    return [f"{key} = {ascii(value)}" for key, value in sorted(settings.items())]


def build_report(
    stage: str,
    mode: str,
    version: str,
    records: Sequence[Record] = (),
    inputs: Sequence[str] = (),
    meta_lines: Sequence[str] = (),
    settings: Mapping[str, Any] | None = None,
) -> str:
    """Assemble the report block. Pure: no file access, no globals."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out: list[str] = [
        f"=== REPORT step={stage} mode={mode} version={version} date={now} ===",
        env_line(),
        "settings in force:",
        *(f"  {line}" for line in settings_section(settings)),
        "inputs:",
        *(f"  {line}" for line in (inputs or ["(none reported)"])),
        "status:",
        *status_section(records),
        "errors:",
        *error_section(records),
        "blocks:",
        *block_section(records),
        "meta:",
        *(f"  {line}" for line in (meta_lines or ["(none)"])),
        "normalization:",
        *normalization_section(records),
        "invariants:",
        *invariant_section(records),
        "=== END REPORT ===",
    ]
    return "\n".join(_ascii(line) for line in out)


def _ascii(line: str) -> str:
    """Last line of defence for Windows stdout, and a redaction of last resort.

    A non-ASCII character reaching the report means some section built a string
    out of something it should not have. Replacing it keeps the report
    printable and makes the leak visible as a run of ``?`` rather than shipping
    the character.
    """
    return line.encode("ascii", "replace").decode("ascii")


def print_report(text: str) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    print(text)


def save_report(work_root: Path, stage: str, mode: str, text: str) -> Path:
    """Write the block under ``reports/`` and return the path.

    Timestamped rather than overwritten, so that two runs of the same step
    can be put side by side.
    """
    reports = Path(work_root) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = reports / f"{stage}_{mode}_{stamp}.txt"
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


# --------------------------------------------------------------------------
# manifest
# --------------------------------------------------------------------------


def write_manifest(path: Path, records: Iterable[Record]) -> int:
    """Write outputs/manifest.csv from MANIFEST_COLUMNS.

    ``csv`` rather than a DataFrame so this works with nothing installed, and
    ``newline=""`` so Windows does not turn every line ending into CRLF and
    make the file differ between machines for no reason.
    """
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MANIFEST_COLUMNS),
                                lineterminator="\n")
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.manifest_row())
            n += 1
    return n
