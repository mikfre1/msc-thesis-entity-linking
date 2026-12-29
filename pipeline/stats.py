"""Every number of the thesis's Data chapter, from the pipeline's outputs.

Each number comes out of one function here, from files the pipeline wrote,
and the summary it writes opens with the provenance of those files: which
pipeline versions produced the records, which converter version and library
version made each kind of document, and the settings in force. "Which script produced this number with
which library" stops being a question.

Inputs
------

Everything under ``outputs/`` -- records (main and auxiliary), ``inventory.csv``
and ``langid/`` -- plus one exception: the publication retrieval log
``IMM_Publication/metadata/manifest.csv``, which is the only source for
retrieval outcome by open-access status. It is read through
``imm_manifest.read_manifest``, which keeps seven allow-listed columns and
drops the rest at read time.

Outputs
-------

``outputs/stats/*.csv``, one table per section, and ``stats_summary.md`` with
the same numbers laid out for the chapter. Aggregates only: counts, sums,
shares, quantiles, language codes, enum values. No text, no paths, no doc_ids.

Two conventions that matter for reading the numbers
---------------------------------------------------

* **Characters** are ``len(Record.text)``: normalized text with blocks joined by
  a blank line, as everywhere else in the pipeline. "Excluding references"
  rebuilds that length from the non-reference blocks alone, so it is the
  length the text would have had with ``imm.drop_references`` on.
* **Language** uses py3langid as the primary identifier and lingua as the second
  opinion. Block agreement is always given with kappa beside it, never
  kappa alone, because kappa collapses where one language dominates.

The corpus is **not deduplicated**; the summary says so.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from . import imm_manifest
from .inventory import read_inventory, scope_counts
from .langid import (
    by_block_type,
    by_reference,
    char_shares,
    cohens_kappa,
    dominant,
    grouped_pairs,
    pairs,
    settings_from,
)
from .report import quantiles
from .run import AUXILIARY_SUBDIR
from .schema import BLOCK_SEP, Record, read_jsonl

PRIMARY = "py3langid"
SECOND = "lingua"


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


def load_records(cfg: Any) -> list[Record]:
    records_dir = Path(cfg.records_dir)
    paths = sorted(records_dir.glob("*.jsonl"))
    paths += sorted((records_dir / AUXILIARY_SUBDIR).glob("*.jsonl"))
    out: list[Record] = []
    for p in paths:
        out.extend(read_jsonl(p))
    return out


def load_langid(cfg: Any) -> list[dict[str, Any]]:
    import json

    out: list[dict[str, Any]] = []
    for p in sorted((Path(cfg.work_root) / "outputs" / "langid").glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as fh:
            out.extend(json.loads(line) for line in fh if line.strip())
    return out


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def is_reference(block: Any) -> bool:
    loc = block.locator
    return bool(loc.get("after_references")) or loc.get("section") == "references"


def chars_without_references(rec: Record) -> int:
    """Length the text would have had with the reference blocks left out."""
    kept = [b.n_chars for b in rec.blocks if not is_reference(b)]
    if not kept:
        return 0
    return sum(kept) + len(BLOCK_SEP) * (len(kept) - 1)


def q5(values: Sequence[float]) -> dict[str, float]:
    return quantiles(list(values))


def pct(part: float, whole: float) -> float:
    return round(100.0 * part / whole, 1) if whole else 0.0


# --------------------------------------------------------------------------
# the tables
# --------------------------------------------------------------------------


@dataclass
class Stats:
    tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    observed: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, tuple[bool, str]] = field(default_factory=dict)


def census_tables(inventory: Sequence[Any]) -> tuple[list[dict], list[dict]]:
    by_folder: dict[str, Counter] = defaultdict(Counter)
    size: Counter = Counter()
    by_format: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for r in inventory:
        f = by_folder[r.folder]
        f["files"] += 1
        f[r.disposition] += 1
        size[r.folder] += max(r.size_bytes, 0)
        ff = by_format[(r.folder, r.ext)]
        ff["files"] += 1
        ff["bytes"] += max(r.size_bytes, 0)
        ff["in_scope"] += int(r.in_scope)

    folders = []
    for folder in sorted(by_folder):
        c = by_folder[folder]
        folders.append({
            "folder": folder,
            "files": c["files"],
            "size_mb": round(size[folder] / 2**20, 1),
            "converted": c["convert"],
            "legacy_format": c["skip_legacy"],
            "no_converter": c["skip_format"],
            "outside_scope_rule": c["skip_out_of_scope"],
            "folder_not_in_scope": c["skip_folder_not_in_scope"],
            "join_source": c["join_source"],
        })
    formats = [{"folder": folder, "ext": ext, "files": c["files"],
                "size_mb": round(c["bytes"] / 2**20, 1), "in_scope": c["in_scope"]}
               for (folder, ext), c in sorted(by_format.items())]
    return folders, formats


def corpus_table(records: Sequence[Record]) -> list[dict]:
    by: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for r in records:
        by[(r.folder, r.role)].append(r)
    total_main_chars = sum(r.n_chars for r in records if r.role == "main")

    rows = []
    for (folder, role), recs in sorted(by.items()):
        ok = [r for r in recs if r.status == "ok"]
        chars = sum(r.n_chars for r in recs)
        no_refs = sum(chars_without_references(r) for r in recs)
        per_doc = q5([r.n_chars for r in ok])
        per_block = q5([b.n_chars for r in ok for b in r.blocks])
        rows.append({
            "folder": folder,
            "role": role,
            "documents": len(recs),
            "with_text": len(ok),
            "empty": sum(1 for r in recs if r.status == "empty"),
            "error": sum(1 for r in recs if r.status == "error"),
            "blocks": sum(r.n_blocks for r in recs),
            "chars": chars,
            "chars_excluding_references": no_refs,
            "reference_chars_share_pct": pct(chars - no_refs, chars),
            "chars_per_doc_median": per_doc["median"],
            "chars_per_doc_p25": per_doc["p25"],
            "chars_per_doc_p75": per_doc["p75"],
            "chars_per_block_median": per_block["median"],
            "share_of_main_chars_pct": pct(chars, total_main_chars) if role == "main" else "",
        })
    return rows


def outcomes_table(records: Sequence[Record]) -> list[dict]:
    by: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    for r in records:
        by[(r.folder, r.format, r.converter)][r.status] += 1
    return [{"folder": f, "format": fmt, "converter": conv,
             "ok": c["ok"], "empty": c["empty"], "error": c["error"],
             "skipped": c["skipped"]}
            for (f, fmt, conv), c in sorted(by.items())]


def block_types_table(records: Sequence[Record]) -> list[dict]:
    by: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for r in records:
        if r.role != "main":
            continue
        for b in r.blocks:
            c = by[(r.folder, b.type)]
            c["blocks"] += 1
            c["chars"] += b.n_chars
    return [{"folder": f, "block_type": t, "blocks": c["blocks"], "chars": c["chars"]}
            for (f, t), c in sorted(by.items())]


def retrieval_table(rows: Sequence[dict[str, str]]) -> list[dict]:
    """Retrieval outcome by open-access status, from the allow-listed columns."""
    def outcome(r: dict[str, str]) -> str:
        if r["fulltext_kind"]:
            return f"full_text_{r['fulltext_kind']}"
        return "abstract_only" if r["status"] == "abstract_only" else "not_retrieved"

    by: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by[r["oa_status"] or "(blank)"][outcome(r)] += 1
    outcomes = sorted({k for c in by.values() for k in c})
    return [{"oa_status": oa, **{o: by[oa][o] for o in outcomes},
             "total": sum(by[oa].values())} for oa in sorted(by)]


def slides_table(records: Sequence[Record]) -> list[dict]:
    meta = [r.meta for r in records if r.converter == "slides_pptx" and r.status != "error"]
    keys = ["n_slides", "slides_with_text", "slides_empty", "slides_with_notes",
            "notes_parts_present", "notes_parts_empty", "media_total",
            "media_files_in_archive", "media_files_any_extension", "tables", "groups",
            "shapes_without_position"]
    row = {"decks": len(meta)}
    row.update({k: sum(m.get(k, 0) or 0 for m in meta) for k in keys})
    per = q5([m.get("n_slides", 0) for m in meta])
    row.update({"slides_per_deck_median": per["median"],
                "slides_per_deck_min": per["min"], "slides_per_deck_max": per["max"]})
    return [row]


def sds_table(records: Sequence[Record]) -> tuple[list[dict], list[dict]]:
    pdfs = [r for r in records if r.converter == "sds_pdf"]
    meta = [r.meta for r in pdfs if r.status != "error"]

    def bucket(n: int) -> str:
        return "0" if n == 0 else "1-15" if n < 16 else "16" if n == 16 else ">16"

    buckets = Counter(bucket(m.get("sections_detected", 0)) for m in meta)
    schemes = Counter(m.get("section_scheme", "?") for m in meta)
    pages = q5([m.get("n_pages", 0) for m in meta])
    chars = q5([r.n_chars for r in pdfs if r.status == "ok"])
    bundled = [m for m in meta if m.get("sheets_in_file", 0) > 1]
    profile = [{
        "pdfs": len(pdfs),
        "ok": sum(1 for r in pdfs if r.status == "ok"),
        "empty": sum(1 for r in pdfs if r.status == "empty"),
        "error": sum(1 for r in pdfs if r.status == "error"),
        "likely_scanned": sum(1 for m in meta if m.get("likely_scanned")),
        "encrypted": sum(1 for m in meta if m.get("encrypted")),
        "encrypted_and_readable": sum(1 for m in meta if m.get("encrypted_and_readable")),
        "sections_0": buckets["0"], "sections_1_15": buckets["1-15"],
        "sections_16": buckets["16"], "sections_over_16": buckets[">16"],
        "bundled_files": len(bundled),
        "sheets_in_bundled_files": sum(m["sheets_in_file"] for m in bundled),
        "pages_median": pages["median"], "pages_p25": pages["p25"],
        "pages_p75": pages["p75"], "pages_max": pages["max"],
        "chars_median": chars["median"], "chars_p25": chars["p25"],
        "chars_p75": chars["p75"], "chars_max": chars["max"],
        "furniture_lines_removed": sum(m.get("furniture_lines_removed", 0) for m in meta),
    }]
    scheme_rows = [{"scheme": s, "sheets": n} for s, n in sorted(schemes.items())]
    return profile, scheme_rows


def publications_table(records: Sequence[Record]) -> list[dict]:
    pdfs = [r.meta for r in records if r.converter == "imm_pdf" and r.status != "error"]
    xmls = [r.meta for r in records if r.converter == "imm_xml" and r.status != "error"]
    return [{
        "pdf_documents": len(pdfs),
        "pdf_pages": sum(m.get("n_pages", 0) for m in pdfs),
        "pdf_pages_two_column": sum(m.get("pages_two_column", 0) for m in pdfs),
        "pdf_furniture_lines_removed": sum(m.get("furniture_lines_removed", 0) for m in pdfs),
        "pdf_references_heading_found": sum(1 for m in pdfs if m.get("references_heading_page")),
        "xml_documents": len(xmls),
        "xml_references": sum(m.get("references_in_file", 0) for m in xmls),
        "xml_tables": sum(m.get("tables", 0) for m in xmls),
        "xml_captions": sum(m.get("captions", 0) for m in xmls),
    }]


def language_tables(docs: Sequence[dict[str, Any]], min_chars: int
                    ) -> tuple[list[dict], list[dict], list[dict]]:
    by_folder: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in docs:
        by_folder[d["folder"]].append(d)

    shares, dominants, agreement = [], [], []
    for folder in sorted(by_folder):
        fdocs = by_folder[folder]
        has_refs = any(b.get("ref") for d in fdocs for b in d["blocks"])
        variants = (True, False) if has_refs else (True,)
        for name in (PRIMARY, SECOND):
            for refs in variants:
                total: Counter = Counter()
                for d in fdocs:
                    blocks = [b for b in d["blocks"] if refs or not b.get("ref")]
                    total.update(char_shares({**d, "blocks": blocks}, name, min_chars))
                all_chars = sum(total.values())
                for lang, n in total.most_common():
                    shares.append({"folder": folder, "identifier": name,
                                   "references": "included" if refs else "excluded",
                                   "language": lang, "chars": n,
                                   "share_pct": pct(n, all_chars)})
            doms = Counter(dominant(d, name, min_chars) for d in fdocs if d["status"] == "ok")
            for lang, n in doms.most_common():
                dominants.append({"folder": folder, "identifier": name,
                                  "language": lang, "documents": n})

        def add(group_kind: str, group: str, p: list[tuple[str, str]]) -> None:
            k = cohens_kappa(p)
            agreement.append({
                "folder": folder, "group_kind": group_kind, "group": group,
                "units": len(p),
                "agreement_pct": pct(sum(1 for a, b in p if a == b), len(p)),
                "kappa": round(k, 3) if k is not None else "",
            })

        add("all", "all", pairs(fdocs, min_chars))
        for g, p in sorted(grouped_pairs(fdocs, min_chars, by_block_type).items()):
            add("block_type", g, p)
        for g, p in sorted(grouped_pairs(fdocs, min_chars, by_reference).items()):
            add("reference", g, p)
    return shares, dominants, agreement


# --------------------------------------------------------------------------
# provenance and checks
# --------------------------------------------------------------------------


def provenance(records: Sequence[Record]) -> dict[str, Any]:
    from .converters import registered

    conv = registered()
    tools: dict[str, set[str]] = defaultdict(set)
    versions: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        tools[r.converter].add(f"{r.tool.get('name', '?')} {r.tool.get('version', '?')}")
        versions[r.converter][str(r.meta.get("converter_version", "?"))] += 1
    return {
        "bundle_versions": dict(Counter(r.bundle_version for r in records)),
        "converters": {
            name: {
                "record_versions": dict(versions[name]),
                "current_version": conv[name].version if name in conv else "?",
                "tools": sorted(tools[name]),
            } for name in sorted(versions)
        },
    }


def run_checks(records: Sequence[Record], inventory: Sequence[Any],
               langid_docs: Sequence[dict[str, Any]],
               cfg: Any = None) -> dict[str, tuple[bool, str]]:
    from .converters import registered
    from .schema import assert_unique_doc_ids, validate_record

    conv = registered()
    stale = sum(1 for r in records
                if r.converter in conv
                and str(r.meta.get("converter_version")) != conv[r.converter].version)
    # Same version, other settings: a record converted with, say, footer
    # removal switched off is current by version and still wrong.
    fingerprints = ({name: c.settings_fingerprint(cfg) for name, c in conv.items()}
                    if cfg is not None else {})
    other_settings = sum(1 for r in records
                         if r.converter in fingerprints and r.status != "error"
                         and r.meta.get("settings_fingerprint") != fingerprints[r.converter])
    # A label computed on text that has since changed. Resuming re-labels those,
    # but only if the language step was run again after the conversion.
    current = {r.doc_id: r.content_key for r in records if r.role == "main"}
    stale_labels = sum(1 for d in langid_docs
                       if d.get("doc_id") in current
                       and d.get("record_key") != current[d["doc_id"]])
    in_scope = {r.file_id for r in inventory if r.in_scope}
    seen = {str(r.meta.get("file_id", "")) for r in records}
    main_ids = {r.doc_id for r in records if r.role == "main"}
    labelled = {d["doc_id"] for d in langid_docs}
    invalid = sum(1 for r in records if validate_record(r))
    dupes = assert_unique_doc_ids(records)
    return {
        "records_made_by_current_converters": (stale == 0, f"stale records {stale}"),
        **({"records_made_with_current_settings": (
            other_settings == 0, f"other settings {other_settings}")}
           if cfg is not None else {}),
        "language_labels_match_current_text": (
            stale_labels == 0, f"stale labels {stale_labels} (re-run the language step)"),
        "every_in_scope_file_has_a_record": (
            in_scope <= seen, f"missing {len(in_scope - seen)} of {len(in_scope)}"),
        "no_record_without_an_inventory_file": (
            seen <= in_scope | {""}, f"unexpected {len(seen - in_scope - {''})}"),
        "every_main_record_has_language_labels": (
            main_ids == labelled,
            f"unlabelled {len(main_ids - labelled)}, orphan labels {len(labelled - main_ids)}"),
        "all_records_pass_the_invariants": (invalid == 0, f"invalid {invalid}"),
        "doc_ids_unique": (not dupes, f"duplicates {len(dupes)}"),
    }


# --------------------------------------------------------------------------
# observed numbers
# --------------------------------------------------------------------------


def observed_numbers(records: Sequence[Record], inventory: Sequence[Any],
                     manifest_rows: Sequence[dict[str, str]],
                     langid_docs: Sequence[dict[str, Any]], min_chars: int) -> dict[str, Any]:
    from .ids import slugify

    obs: dict[str, Any] = dict(scope_counts(inventory))
    by_folder: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        by_folder[r.folder].append(r)
    for folder, recs in by_folder.items():
        s = slugify(folder)
        obs[f"docs.{s}"] = len(recs)
        obs[f"chars.{s}"] = sum(r.n_chars for r in recs)
    obs["docs.imm_publication.jsonl"] = sum(1 for r in records if r.converter == "imm_jsonl")
    obs["docs.total"] = len(records)
    obs["chars.imm_publication.no_refs"] = sum(
        chars_without_references(r) for r in by_folder.get("IMM_Publication", []))

    obs["with_text"] = sum(1 for r in records if r.status == "ok")
    obs["empty"] = sum(1 for r in records if r.status == "empty")
    obs["error"] = sum(1 for r in records if r.status == "error")

    sm = [r.meta for r in records if r.converter == "slides_pptx" and r.status != "error"]
    obs["slides.total"] = sum(m.get("n_slides", 0) for m in sm)
    obs["slides.with_notes"] = sum(m.get("slides_with_notes", 0) for m in sm)
    obs["slides.notes_parts"] = sum(m.get("notes_parts_present", 0) for m in sm)
    obs["slides.media_files"] = sum(m.get("media_files_in_archive", 0) for m in sm)
    obs["slides.media_objects"] = sum(m.get("media_total", 0) for m in sm)

    pdfs = [r for r in records if r.converter == "sds_pdf"]
    obs["encrypted_pdfs"] = obs["sds.encrypted_pdfs"] = sum(
        1 for r in pdfs if r.meta.get("encrypted"))
    obs["sds.pdf_empty"] = sum(1 for r in pdfs if r.status == "empty")
    obs["sds.pdf_error"] = sum(1 for r in pdfs if r.status == "error")
    obs["sds.docx_empty"] = sum(1 for r in records
                                if r.converter == "sds_docx" and r.status == "empty")

    sds_docs = [d for d in langid_docs if d["folder"] == "Data Safety Sheets"
                and d["status"] == "ok"]
    doms = Counter(dominant(d, PRIMARY, min_chars) for d in sds_docs)
    obs["sds.german"] = doms.get("de", 0)
    obs["sds.english"] = doms.get("en", 0)
    p = pairs(langid_docs, min_chars)
    obs["langid.units_compared"] = len(p)
    k = cohens_kappa(p)
    obs["langid.cohens_kappa"] = round(k, 3) if k is not None else None

    obs.update(imm_manifest.outcome_counts(list(manifest_rows)))
    return obs


# --------------------------------------------------------------------------
# build and write
# --------------------------------------------------------------------------


def build(cfg: Any) -> Stats:
    records = load_records(cfg)
    inventory = read_inventory(cfg.inventory_path) if Path(cfg.inventory_path).is_file() else []
    langid_docs = load_langid(cfg)
    manifest_rows = (imm_manifest.read_manifest(imm_manifest.manifest_path(cfg.data_root))
                     if not cfg.coverage_only else [])
    min_chars = settings_from(cfg).min_chars

    stats = Stats()
    census, formats = census_tables(inventory)
    sds_profile, sds_schemes = sds_table(records)
    shares, dominants, agreement = language_tables(langid_docs, min_chars)
    stats.tables = {
        "census_folders": census,
        "census_formats": formats,
        "corpus": corpus_table(records),
        "outcomes": outcomes_table(records),
        "block_types": block_types_table(records),
        "publications": publications_table(records),
        "retrieval_by_oa_status": retrieval_table(manifest_rows),
        "slides": slides_table(records),
        "sds_profile": sds_profile,
        "sds_section_schemes": sds_schemes,
        "language_shares": shares,
        "language_dominant": dominants,
        "language_agreement": agreement,
    }
    stats.observed = observed_numbers(records, inventory, manifest_rows,
                                      langid_docs, min_chars)
    stats.provenance = provenance(records)
    stats.provenance["langid_min_chars"] = min_chars
    stats.checks = run_checks(records, inventory, langid_docs, cfg)
    return stats


def write_table(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for r in rows:
        for k in r:
            if k not in columns:
                columns.append(k)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns or ["(empty)"], lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write(cfg: Any, stats: Stats, bundle_version: str) -> list[Path]:
    out = Path(cfg.stats_dir)
    written = []
    for name, rows in stats.tables.items():
        p = out / f"{name}.csv"
        write_table(p, rows)
        written.append(p)
    summary = out / "stats_summary.md"
    summary.write_text(render_summary(stats, bundle_version), encoding="utf-8", newline="\n")
    written.append(summary)
    return written


# --------------------------------------------------------------------------
# the summary
# --------------------------------------------------------------------------


def md_table(rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> str:
    if not rows:
        return "_(no rows)_\n"
    columns = list(columns or rows[0].keys())
    head = "| " + " | ".join(columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(f"{r.get(c, ''):,}" if isinstance(r.get(c), int)
                              and not isinstance(r.get(c), bool) else str(r.get(c, ""))
                              for c in columns) + " |" for r in rows]
    return "\n".join([head, rule, *body]) + "\n"


def render_summary(stats: Stats, bundle_version: str) -> str:
    t = stats.tables
    prov = stats.provenance
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    conv_rows = [{"converter": name,
                  "record versions": ", ".join(f"{v} ({n})" for v, n in c["record_versions"].items()),
                  "current": c["current_version"],
                  "library": "; ".join(c["tools"])}
                 for name, c in prov["converters"].items()]
    check_rows = [{"check": name, "result": "PASS" if ok else "FAIL", "detail": detail}
                  for name, (ok, detail) in stats.checks.items()]

    parts = [
        "# Data chapter statistics\n",
        f"Generated {now} by `stats.py`, version `{bundle_version}`, from the "
        "pipeline's outputs. Every number below is regenerated by one run of "
        "`the stats step`.\n",
        "## Provenance\n",
        "Bundle versions that wrote the records (resumed records keep the "
        "version that first produced them): "
        + ", ".join(f"`{v}` ({n})" for v, n in sorted(prov["bundle_versions"].items()))
        + ".\n",
        md_table(conv_rows),
        f"\nLanguage: py3langid primary, lingua second opinion, `min_chars` "
        f"{prov['langid_min_chars']}.\n",
        md_table(check_rows),
        "\n## 1. Corpus census (all nine folders)\n",
        md_table(t["census_folders"]),
        "\n## 2. The three converted folders\n",
        "Characters are normalized text with blocks joined by a blank line. "
        "\"Excluding references\" is the length without reference-list blocks. "
        "**The corpus is not deduplicated**: an abstract can also be in its "
        "full text.\n",
        md_table(t["corpus"]),
        "\n## 3. Extraction outcomes\n",
        md_table(t["outcomes"]),
        "\n## 4. Publications\n",
        md_table(t["publications"]),
        "\nRetrieval outcome by open-access status (retrieval log, allow-listed "
        "columns only):\n",
        md_table(t["retrieval_by_oa_status"]),
        "\n## 5. Lecture slides\n",
        md_table(t["slides"]),
        "\n## 6. Safety data sheets\n",
        md_table(t["sds_profile"]),
        "\nSection detection scheme:\n",
        md_table(t["sds_section_schemes"]),
        "\n## 7. Language\n",
        "Dominant language per document:\n",
        md_table(t["language_dominant"]),
        "\nBlock agreement between the identifiers. Kappa is given with "
        "agreement, never alone: it collapses where one language dominates "
        ".\n",
        md_table(t["language_agreement"]),
        "\nCharacter share per language (too_short = blocks under `min_chars`):\n",
        md_table(t["language_shares"]),
    ]
    return "\n".join(parts)
