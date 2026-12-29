"""The coverage study: of the entities GLiNER found, how many can be grounded in
an ontology?

For every mention of a target type (``ner.types``) and every ontology that type
is looked up in (``coverage.targets``), up to three methods:

**exact**
    The normalized surface is a name in the ontology's index (casefold,
    whitespace collapsed, wrapper punctuation stripped).

**general**
    Exact first, then two rewrites, in this order. The same for every entity
    type and every ontology; which rule matched is counted:

    ``variant``      plural to singular, hyphen to space and back, and generic
                     trailing words removed ("... strains", "... spp.").
    ``doc_abbrev``   the surface is a short form the same document defines,
                     "polymerase chain reaction (PCR)"; the long form is looked
                     up (Schwartz & Hearst 2003).

**abbrev** (organisms only)
    General, then ``genus_abbrev``: "S. aureus" read against each ontology's
    own two-word organism names; among several species, the one whose genus
    the document writes out in full; else the lowest id. Built identically for
    NCBI, SNOMED CT and NCIt, so it is fair between them; kept apart from
    general because nothing in procedures or antibiotics is abbreviated this
    way, and one type's extra rule would make types incomparable.

Lexical and deterministic by design.

**Coverage** is the share of mentions with at least one concept. It is reported
per mention and per distinct surface (normalized), at several recognizer
thresholds from the stored scores, and broken down by folder, format, block
type, block language and reference material.

Surfaces are read from the records in memory and never written by this
module. ``outputs/coverage/lookups/*.jsonl`` holds doc_ids, offsets, labels,
scores and concept ids; the CSVs and the report hold counts only.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .ner import load_ner, ner_dir
from .ontology import GenusAbbreviations, fit_members, kb_normalize, load_target, split_abbreviation
from .run import AUXILIARY_SUBDIR
from .schema import Record, read_jsonl

NCBI = "ncbi_taxonomy"
ORGANISM = "microorganism"

#: The rules of the general method, in the order they are tried, and the one
#: the abbrev method adds for organisms.
RULES = ("exact", "variant", "doc_abbrev")
ABBREV_RULE = "genus_abbrev"

#: Words that end a mention without naming anything more specific.
GENERIC_TAILS = ("strains", "strain", "isolates", "isolate", "spp.", "spp", "sp.", "sp",
                 "species", "infections", "infection", "cells", "cultures", "culture")


# --------------------------------------------------------------------------
# abbreviation definitions in a document (Schwartz & Hearst 2003)
# --------------------------------------------------------------------------

_PAREN = re.compile(r"\(([^()]{1,12})\)")


def _best_long_form(short: str, long: str) -> str | None:
    """The S&H matcher: walk the short form right to left through the long
    form; the first short-form character must start a word."""
    s, l = len(short) - 1, len(long) - 1
    while s >= 0:
        c = short[s].lower()
        if not c.isalnum():
            s -= 1
            continue
        while l >= 0 and (long[l].lower() != c or (s == 0 and l > 0 and long[l - 1].isalnum())):
            l -= 1
        if l < 0:
            return None
        l -= 1
        s -= 1
    start = long.rfind(" ", 0, l + 1) + 1
    return long[start:].strip() or None


def abbreviation_pairs(text: str) -> dict[str, str]:
    """normalized short form -> long form, for "long form (SF)" in ``text``.

    Conservative: the short form has 2-10 characters, at most two words,
    starts with an alphanumeric and contains a letter; the long form is
    searched within min(|SF| + 5, 2|SF|) words before the parenthesis. The
    first definition in a document wins.
    """
    out: dict[str, str] = {}
    for m in _PAREN.finditer(text):
        short = m.group(1).strip()
        if not (2 <= len(short) <= 10) or len(short.split()) > 2:
            continue
        if not short[0].isalnum() or not any(ch.isalpha() for ch in short):
            continue
        words = text[:m.start()].split()
        n = min(len(short) + 5, 2 * len(short))
        window = " ".join(words[-n:])
        if not window:
            continue
        long = _best_long_form(short, window)
        if long and len(long) > len(short) and len(long.split()) <= n:
            out.setdefault(kb_normalize(short), long)
    return out


# --------------------------------------------------------------------------
# the methods
# --------------------------------------------------------------------------


def variants(surface: str) -> list[str]:
    """Rewrites tried by the ``variant`` rule, in a fixed order, deduplicated."""
    s = " ".join(surface.split())
    out: list[str] = []
    low = s.casefold()
    for tail in GENERIC_TAILS:
        if low.endswith(" " + tail) and len(s) > len(tail) + 2:
            out.append(s[: -len(tail) - 1].rstrip())
    if low.endswith("ies") and len(s) > 4:
        out.append(s[:-3] + "y")
    if low.endswith("es") and len(s) > 4:
        out.append(s[:-2])
    if low.endswith("s") and not low.endswith("ss") and len(s) > 3:
        out.append(s[:-1])
    if "-" in s:
        out += [s.replace("-", " "), s.replace("-", "")]
    elif " " in s:
        out.append(s.replace(" ", "-"))
    seen, uniq = {kb_normalize(s)}, []
    for v in out:
        k = kb_normalize(v)
        if k and k not in seen:
            seen.add(k)
            uniq.append(v)
    return uniq


@dataclass
class Hit:
    concepts: tuple[str, ...]
    rule: str            # exact | variant | doc_abbrev | genus_abbrev | none
    #: For genus_abbrev only: "context" when the document named the genus in
    #: full, "prior" when it fell back to the lowest id. The fallback is the
    #: weakest step of the abbrev method, so how often it decides is worth
    #: counting on its own.
    how: str = ""
    #: The kind of each of the first MAX_CANDIDATES candidates, in the
    #: ontology's own vocabulary: SNOMED semantic tag, NCIt semantic type,
    #: NCBI region. Filled by :func:`fitted`.
    kinds: tuple[str, ...] = ()
    #: Whether the first candidate is of the kind the entity type asks for.
    #: None until :func:`fitted` has run.
    fits: bool | None = None
    #: How many candidates are of that kind.
    n_fitting: int = 0
    #: The string that was looked up: the surface, a variant, the document's
    #: long form. For the demonstration page (the link step); not counted.
    query: str = ""

    @property
    def covered(self) -> bool:
        return bool(self.concepts)


#: Candidates kept per match in the lookup file and shown in the review.
MAX_CANDIDATES = 5


def fitted(hit: Hit, members: set[str] | None, index: Any) -> Hit:
    """Put the candidates that fit the entity type first, and record the kind
    of each and whether the first one fits.

    This is the recognizer's label used as a tie-breaker instead of a filter.
    "Sensitivity" names a SNOMED procedure and a finding; for a mention GLiNER
    called a procedure, the procedure goes first. Nothing is dropped: a mention
    whose only candidates are of another kind stays covered, and is counted
    as such. ``members`` None: every concept fits.
    """
    if not hit.covered:
        return Hit(hit.concepts, hit.rule, hit.how, (), False, 0)
    if members is None:
        ordered, n_fit = hit.concepts, len(hit.concepts)
    else:
        fit = tuple(c for c in hit.concepts if c in members)
        ordered = fit + tuple(c for c in hit.concepts if c not in members)
        n_fit = len(fit)
    return Hit(ordered, hit.rule, hit.how,
               tuple(index.kind(c) for c in ordered[:MAX_CANDIDATES]), n_fit > 0, n_fit)


class Lookup:
    """One ontology target, all methods. ``abbrevs`` (a
    :class:`GenusAbbreviations`) is given only to organism lookups."""

    def __init__(self, name: str, index: Any, abbrevs: Any = None) -> None:
        self.name = name
        self.index = index
        self.abbrevs = abbrevs

    def exact(self, surface: str) -> Hit:
        c = tuple(self.index.lookup(surface))
        return Hit(c, "exact" if c else "none")

    def general(self, surface: str, doc_abbrevs: dict[str, str],
                members: set[str] | None = None) -> Hit:
        """Rules 1-3: exact, variant, doc_abbrev."""
        return self._first(self._attempts(surface, doc_abbrevs), members)

    def abbrev(self, surface: str, doc_abbrevs: dict[str, str], doc_genera: set[str],
               members: set[str] | None = None) -> Hit:
        """General, then the genus abbreviation."""
        return self._first(self._attempts(surface, doc_abbrevs, doc_genera), members)

    @staticmethod
    def _first(attempts: Iterable[Hit], members: set[str] | None) -> Hit:
        """The first rule that matches, in the fixed rule order.

        With ``members`` (the concepts of the kind the entity type asks for),
        the first match that holds one of them wins, and only failing that the
        first match of any kind. Without it the first match wins.

        Why the preference runs across rules: on a whole ontology an exact
        match of the wrong kind would otherwise end the search, although a
        later rule -- the singular of a plural, a document abbreviation --
        finds the right kind. The restricted indexes never had that problem,
        because they could not see the wrong kind at all. With the preference,
        a match fits exactly when the old restricted lookup would have found
        one: the fit figure is the restricted figure, for both methods.
        """
        first = None
        for hit in attempts:
            if members is None or any(c in members for c in hit.concepts):
                return hit
            if first is None:
                first = hit
        return first or Hit((), "none")

    def attempts(self, surface: str, doc_abbrevs: dict[str, str],
                 doc_genera: set[str] | None = None,
                 tried: list[Hit] | None = None) -> Iterator[Hit]:
        """Every match the rules can make, not only the first -- the linker's
        candidates (the link step) are all of them. ``tried`` collects every lookup
        made, matches or not (for the demonstration page)."""
        return self._attempts(surface, doc_abbrevs, doc_genera, tried)

    def _attempts(self, surface: str, doc_abbrevs: dict[str, str],
                  doc_genera: set[str] | None = None,
                  tried: list[Hit] | None = None) -> Iterator[Hit]:
        """Every match the rules can make, in rule order, lazily: exact, each
        variant, the document's long form and each of its variants, and -- with
        ``doc_genera`` and an abbreviation index -- the genus abbreviation."""

        def made(hit: Hit) -> Hit:
            if tried is not None:
                tried.append(hit)
            return hit

        c = tuple(self.index.lookup(surface))
        if made(Hit(c, "exact", query=surface)).concepts:
            yield Hit(c, "exact", query=surface)
        for v in variants(surface):
            c = tuple(self.index.lookup(v))
            if made(Hit(c, "variant", query=v)).concepts:
                yield Hit(c, "variant", query=v)
        long = doc_abbrevs.get(kb_normalize(surface))
        if long:
            for form in (long, *variants(long)):
                c = tuple(self.index.lookup(form))
                if made(Hit(c, "doc_abbrev", query=form)).concepts:
                    yield Hit(c, "doc_abbrev", query=form)
        if doc_genera is not None and self.abbrevs is not None and split_abbreviation(surface):
            c = tuple(self.abbrevs.abbreviation(surface))
            ctx = [t for t in c if self._genus(t) in doc_genera]
            ranked = tuple(ctx) + tuple(t for t in c if t not in ctx)
            how = "context" if len(ctx) == 1 else ("unique" if len(c) == 1 else "prior")
            if made(Hit(ranked, "genus_abbrev", how, query=surface)).concepts:
                yield Hit(ranked, "genus_abbrev", how, query=surface)

    def _genus(self, concept: str) -> str:
        name = self.index.preferred_name(concept) or ""
        return name.split()[0].casefold() if name else ""

    def genera(self, surfaces: Iterable[str]) -> set[str]:
        """Genera named unambiguously in a document -- the context for
        ``genus_abbrev``. Gathered from exact hits only, so guesses never
        feed the evidence for other guesses."""
        out = set()
        for s in surfaces:
            c = self.index.lookup(s)
            if len(c) == 1:
                g = self._genus(c[0])
                if g:
                    out.add(g)
        return out


# --------------------------------------------------------------------------
# joining mentions to their context
# --------------------------------------------------------------------------


def load_records_by_id(cfg: Any) -> dict[str, Record]:
    rdir = Path(cfg.records_dir)
    out: dict[str, Record] = {}
    for p in sorted(rdir.glob("*.jsonl")) + sorted((rdir / AUXILIARY_SUBDIR).glob("*.jsonl")):
        for r in read_jsonl(p):
            out[r.doc_id] = r
    return out


def load_block_languages(cfg: Any) -> dict[str, dict[int, str]]:
    """doc_id -> block id -> py3langid label (``too_short`` under min_chars,
    ``unlabelled`` when the language step has not run for that document)."""
    min_chars = int(cfg.get("langid", "min_chars"))
    out: dict[str, dict[int, str]] = {}
    for p in sorted((Path(cfg.work_root) / "outputs" / "langid").glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                out[d["doc_id"]] = {
                    b["i"]: ("too_short" if b["n"] < min_chars or not b.get("py3langid")
                             else b["py3langid"])
                    for b in d["blocks"]}
    return out


def is_reference(locator: dict[str, Any]) -> bool:
    return bool(locator.get("after_references")) or locator.get("section") == "references"


# --------------------------------------------------------------------------
# the stage
# --------------------------------------------------------------------------


@dataclass
class Row:
    """One looked-up mention. No text."""
    doc_id: str
    block: int
    start: int
    end: int
    label: str
    etype: str
    score: float
    key: str                      # normalized surface -- memory only, never written
    dims: dict[str, str]
    hits: dict[tuple[str, str], Hit] = field(default_factory=dict)   # (ontology, method)


def coverage_dir(cfg: Any) -> Path:
    return Path(cfg.work_root) / "outputs" / "coverage"


def organism_lookups(cfg: Any, lookups: dict[str, Lookup],
                     fits: dict[tuple[str, str], set[str] | None],
                     targets: dict[str, list[str]] | None = None) -> dict[str, Lookup]:
    """The lookup each organism ontology uses for the abbrev method.

    Every organism ontology -- NCBI included -- gets an abbreviation index
    built the same way from its own organism names. The plain lookups used
    for exact and general stay without one.
    """
    targets = targets or cfg.get("coverage", "targets")
    return {ont: Lookup(ont, lookups[ont].index,
                        GenusAbbreviations.from_index(lookups[ont].index,
                                                      fits.get((ORGANISM, ont))))
            for ont in targets.get(ORGANISM, [])}


def abbreviation_lines(org: dict[str, Lookup]) -> list[str]:
    """How many abbreviated binomials each organism ontology can read."""
    if not org:
        return []
    return (["genus abbreviations ('G. species'), each built from its own ontology's organism"
             " names:"]
            + [f"  {ont:<14} {lk.abbrevs.n_abbrev:>10,} abbreviated forms"
               for ont, lk in sorted(org.items())])


def build_rows(cfg: Any, lookups: dict[str, Lookup],
               targets: dict[str, list[str]] | None = None,
               fits: dict[tuple[str, str], set[str] | None] | None = None,
               org: dict[str, Lookup] | None = None,
               ) -> tuple[list[Row], Counter]:
    """Look up every target-type mention. Returns rows and the per-label
    counts of all mentions, competitors included."""
    types = cfg.get("ner", "types")
    targets = targets or cfg.get("coverage", "targets")
    if fits is None:
        fits = load_fits(cfg, lookups, targets)
    if org is None:
        org = organism_lookups(cfg, lookups, fits, targets)
    records = load_records_by_id(cfg)
    langs = load_block_languages(cfg)
    rows: list[Row] = []
    all_labels: Counter = Counter()

    for doc in load_ner(cfg):
        rec = records.get(doc["doc_id"])
        if rec is None:
            all_labels["(record missing)"] += len(doc["mentions"])
            continue
        blocks = {b.id: b for b in rec.blocks}
        doc_langs = langs.get(rec.doc_id, {})
        abbrevs = abbreviation_pairs(rec.text)
        surfaces = {i: rec.text[m[1]:m[2]] for i, m in enumerate(doc["mentions"])}
        # The genera the document names in full, per ontology and from that
        # ontology's own exact matches: the context for "S. aureus".
        organism_surfaces = [surfaces[i] for i, m in enumerate(doc["mentions"])
                             if types.get(m[3]) == ORGANISM]
        genera = {ont: lk.genera(organism_surfaces) for ont, lk in org.items()}
        for i, (block_id, start, end, label, score) in enumerate(doc["mentions"]):
            all_labels[label] += 1
            etype = types.get(label)
            if etype is None:
                continue
            b = blocks.get(block_id)
            surface = surfaces[i]
            row = Row(rec.doc_id, block_id, start, end, label, etype, float(score),
                      kb_normalize(surface),
                      dims={"folder": rec.folder + (" (auxiliary)" if rec.role == "auxiliary" else ""),
                            # main / auxiliary as its own breakdown: the
                            # auxiliary stock lists are dense with substance
                            # names, so they move the overall antibiotic
                            # figure a long way while not being corpus
                            # documents at all.
                            "role": rec.role,
                            "format": rec.format,
                            "block_type": b.type if b else "?",
                            "language": doc_langs.get(block_id, "unlabelled"),
                            "references": "references" if b and is_reference(b.locator) else "body"})
            # Folder crossed with language and with reference material: the two
            # are confounded in this corpus (German safety data sheets), and
            # only the crossed cells hold one of them constant.
            row.dims["folder x language"] = f"{rec.folder} / {row.dims['language']}"
            row.dims["folder x references"] = f"{rec.folder} / {row.dims['references']}"
            for ont in targets.get(etype, []):
                lk = lookups[ont]
                members = fits.get((etype, ont))
                row.hits[(ont, "exact")] = fitted(lk.exact(surface), members, lk.index)
                row.hits[(ont, "general")] = fitted(
                    lk.general(surface, abbrevs, members), members, lk.index)
                if etype == ORGANISM and ont in org:
                    row.hits[(ont, "abbrev")] = fitted(
                        org[ont].abbrev(surface, abbrevs, genera[ont], members),
                        members, lk.index)
            rows.append(row)
    return rows, all_labels


#: Dimensions whose cells keep a count per kind (kinds.csv). Not all of them:
#: kinds per language value would be a long table of noise.
KIND_DIMS = ("all", "role", "folder")


def aggregate(rows: Sequence[Row], cfg: Any) -> list[dict[str, Any]]:
    """The coverage table: one row per (threshold, entity type, ontology,
    method, dimension, value).

    ``covered`` counts a match to any concept; ``covered_fitting`` one whose
    first candidate is of the kind the entity type asks for. The
    ``_kinds`` key is not a column: :func:`write_table` puts it in kinds.csv.
    """
    thresholds = [float(t) for t in cfg.get("coverage", "thresholds")]
    methods = cfg.get("coverage", "methods")
    cells: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        for t in thresholds:
            if r.score < t:
                continue
            for (ont, method), hit in r.hits.items():
                if method not in methods:
                    continue
                for dim, val in [("all", "all"), ("label", r.label), *r.dims.items()]:
                    key = (t, r.etype, ont, method, dim, val)
                    c = cells.setdefault(key, {"mentions": 0, "covered": 0, "surfaces": set(),
                                               "covered_surfaces": set(), "ambiguous": 0,
                                               "rules": Counter(), "how": Counter(),
                                               "covered_fitting": 0, "fit_decided": 0,
                                               "kinds": Counter()})
                    c["mentions"] += 1
                    c["surfaces"].add(r.key)
                    if hit.covered:
                        c["covered"] += 1
                        c["covered_surfaces"].add(r.key)
                        c["rules"][hit.rule] += 1
                        if hit.how:
                            c["how"][hit.how] += 1
                        if len(hit.concepts) > 1:
                            c["ambiguous"] += 1
                            # several candidates, exactly one of the right
                            # kind: the label settled it
                            if hit.n_fitting == 1:
                                c["fit_decided"] += 1
                        if hit.fits:
                            c["covered_fitting"] += 1
                        if dim in KIND_DIMS:
                            c["kinds"][hit.kinds[0] if hit.kinds else "?"] += 1
    min_cell = int(cfg.get("coverage", "min_cell"))
    out = []
    for (t, etype, ont, method, dim, val), c in sorted(cells.items(), key=lambda kv: tuple(map(str, kv[0]))):
        n, ns = c["mentions"], len(c["surfaces"])
        out.append({
            "threshold": t, "entity_type": etype, "ontology": ont, "method": method,
            "dimension": dim, "value": val,
            "mentions": n, "covered": c["covered"],
            "mention_coverage_pct": round(100 * c["covered"] / n, 1) if n else 0.0,
            "covered_fitting": c["covered_fitting"],
            "fitting_coverage_pct": round(100 * c["covered_fitting"] / n, 1) if n else 0.0,
            "surfaces": ns, "covered_surfaces": len(c["covered_surfaces"]),
            "surface_coverage_pct": round(100 * len(c["covered_surfaces"]) / ns, 1) if ns else 0.0,
            "ambiguous": c["ambiguous"],
            "fit_decided": c["fit_decided"],
            "small_cell": n < min_cell,
            **{f"rule_{k}": c["rules"].get(k, 0) for k in (*RULES, ABBREV_RULE)},
            **{f"genus_by_{k}": c["how"].get(k, 0) for k in ("context", "prior", "unique")},
            "_kinds": dict(c["kinds"]),
        })
    return out


def write_lookups(cfg: Any, rows: Sequence[Row]) -> Path:
    """Per-mention results. Offsets and ids only; no surface."""
    d = coverage_dir(cfg) / "lookups"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "mentions.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps({
                "doc_id": r.doc_id, "block": r.block, "start": r.start, "end": r.end,
                "label": r.label, "type": r.etype, "score": r.score, **r.dims,
                # Concept ids and kinds, never names: the review looks the
                # names up in the ontology itself.
                "hits": {f"{o}|{m}": {"rule": h.rule,
                                      "concepts": list(h.concepts[:MAX_CANDIDATES]),
                                      "kinds": list(h.kinds), "n": len(h.concepts),
                                      "fits": h.fits, "n_fitting": h.n_fitting}
                         for (o, m), h in sorted(r.hits.items())},
            }) + "\n")
    return path


def write_table(cfg: Any, table: Sequence[dict[str, Any]], all_labels: Counter) -> list[Path]:
    d = coverage_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    p = d / "coverage.csv"
    fields = [k for k in table[0] if not k.startswith("_")] if table else ["empty"]
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(table)
    paths.append(p)
    p = d / "kinds.csv"
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["threshold", "entity_type", "ontology", "method", "dimension", "value",
                    "kind", "covered_mentions"])
        for r in table:
            for kind, n in sorted((r.get("_kinds") or {}).items(), key=lambda kv: (-kv[1], kv[0])):
                w.writerow([r["threshold"], r["entity_type"], r["ontology"], r["method"],
                            r["dimension"], r["value"], kind, n])
    paths.append(p)
    p = d / "labels.csv"
    types = cfg.get("ner", "types")
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["label", "entity_type", "mentions"])
        for label in cfg.get("ner", "labels"):
            w.writerow([label, types.get(label, "competitor"), all_labels.get(label, 0)])
    paths.append(p)
    return paths


#: ontology -> the config key that says where its files are.
ONTOLOGY_FILES = {"ncbi_taxonomy": "ncbi_names", "snomed_ct": "snomed_release",
                  "ncit": "ncit_thesaurus"}


def available_targets(cfg: Any) -> tuple[dict[str, list[str]], list[str]]:
    """(targets whose ontology is on disk, names of the ones skipped).

    Only used with ``--skip-missing``. Dropping an ontology silently would
    produce a report that looks complete and is not, so the skipped names are
    returned for the report to print.
    """
    targets, skipped = {}, []
    for etype, onts in cfg.get("coverage", "targets").items():
        keep = []
        for ont in onts:
            path = cfg.kb_path(ONTOLOGY_FILES.get(ont, ""))
            (keep if path and path.exists() else skipped).append(ont)
        if keep:
            targets[etype] = keep
    return targets, skipped


def load_lookups(cfg: Any, targets: dict[str, list[str]] | None = None) -> dict[str, Lookup]:
    """Every ontology any target needs, loaded once. SNOMED CT serves both
    antibiotics and procedures from one index."""
    names = sorted({o for onts in (targets or cfg.get("coverage", "targets")).values()
                    for o in onts})
    out = {}
    for name in names:
        out[name] = Lookup(name, load_target(name, cfg))
    return out


def load_fits(cfg: Any, lookups: dict[str, Lookup],
              targets: dict[str, list[str]] | None = None,
              ) -> dict[tuple[str, str], set[str] | None]:
    """(entity type, ontology) -> the concepts of the fitting kind, or None
    when every concept fits."""
    targets = targets or cfg.get("coverage", "targets")
    spec = cfg.get("coverage", "fit") or {}
    return {(etype, ont): fit_members(ont, (spec.get(etype) or {}).get(ont, "all"),
                                      lookups[ont].index, cfg)
            for etype, onts in targets.items() for ont in onts}


def fit_lines(cfg: Any, lookups: dict[str, Lookup],
              fits: dict[tuple[str, str], set[str] | None]) -> list[str]:
    """What counts as the fitting kind, with the resolved root names, so the
    report shows that "branch:C25218" meant Intervention or Procedure."""
    spec = cfg.get("coverage", "fit") or {}
    lines = ["fitting kind per entity type and ontology (a match outside it still counts"
             " as covered):"]
    for (etype, ont), members in sorted(fits.items()):
        s = (spec.get(etype) or {}).get(ont, "all")
        how, _, arg = s.partition(":")
        roots = ", ".join(f"{c} {lookups[ont].index.preferred_name(c) or '?'}"
                          for c in arg.split("+") if c)
        size = "every concept" if members is None else f"{len(members):,} concepts"
        lines.append(f"  {etype:<13} {ont:<14} {how} {roots}".rstrip() + f"  -> {size}")
    return lines


def ontology_lines(lookups: dict[str, Lookup]) -> list[str]:
    lines = []
    for name, lk in sorted(lookups.items()):
        s = lk.index.summary()
        lines.append(f"{name:<18} {s['version']}  restriction: {s['restriction']}"
                     f" ({s['restriction_id'] or '-'})  concepts {s['concepts']:,}"
                     f"  names {s['names']:,}")
    return lines


#: Values printed per dimension, largest first. The language dimension has a
#: long tail of identifier noise -- py3langid labels a two-word slide heading
#: Quechua -- and printing all of it made the full-corpus report unreadable
#: and truncated the numbers that matter. Everything is in
#: outputs/coverage/coverage.csv either way.
MAX_VALUES_PER_DIM = 12


def summary_lines(table: Sequence[dict[str, Any]], dims: Sequence[str] = ("all", "folder"),
                  threshold: float | None = None,
                  max_values: int = MAX_VALUES_PER_DIM) -> list[str]:
    """The report block: mention coverage (surface coverage) per cell.

    Cells below ``coverage.min_cell`` are summarised in one line rather than
    printed: a percentage over eight mentions is not a measurement.
    """
    if not table:
        return ["(no mentions)"]
    t0 = threshold if threshold is not None else min(r["threshold"] for r in table)
    lines = []
    for dim in dims:
        sel = [r for r in table if r["threshold"] == t0 and r["dimension"] == dim]
        if not sel:
            continue
        # Rank values by the mentions they hold, so "the twelve that matter"
        # is a statement about size, not about alphabetical order.
        size: dict[str, int] = {}
        for r in sel:
            size[r["value"]] = max(size.get(r["value"], 0), r["mentions"])
        big = [v for v in sorted(size, key=lambda v: (-size[v], v))
               if not all(r["small_cell"] for r in sel if r["value"] == v)]
        kept = set(big[:max_values])
        dropped = [v for v in size if v not in kept]

        lines.append(f"by {dim} (threshold {t0}); any% = matched a concept, fit% = matched "
                     "one of the fitting kind, (surface%) n:")
        for r in sorted(sel, key=lambda r: (r["entity_type"], r["ontology"],
                                            -r["mentions"], r["value"], r["method"])):
            if r["value"] not in kept:
                continue
            star = "*" if r["small_cell"] else " "
            lines.append(f"  {r['entity_type']:<13} {r['ontology']:<18} {r['value'][:30]:<30}"
                         f" {r['method']:<10} {r['mention_coverage_pct']:>5.1f}"
                         f" {r['fitting_coverage_pct']:>5.1f}"
                         f" ({r['surface_coverage_pct']:>5.1f}) n={r['mentions']:>7,}{star}")
        if dropped:
            rest = sum(r["mentions"] for r in sel if r["value"] in dropped
                       and r["method"] == sel[0]["method"])
            lines.append(f"  ... {len(dropped)} further {dim} value(s) not shown, "
                         f"{rest:,} mentions in total: each is below min_cell or "
                         f"outside the largest {max_values}. All of them are in "
                         "outputs/coverage/coverage.csv")
    return lines


def threshold_lines(table: Sequence[dict[str, Any]]) -> list[str]:
    """Coverage as the recognizer threshold rises, overall. A steep climb means
    recognition is the limit; flat and low means the ontology is."""
    sel = [r for r in table if r["dimension"] == "all"]
    by: dict[tuple, dict[float, dict]] = defaultdict(dict)
    for r in sel:
        by[(r["entity_type"], r["ontology"], r["method"])][r["threshold"]] = r
    ths = sorted({r["threshold"] for r in sel})
    lines = ["threshold sweep (mention coverage %, n):"]
    lines.append("  " + " " * 44 + "".join(f"{t:>16}" for t in ths))
    for key in sorted(by):
        cells = "".join(
            f"{by[key][t]['mention_coverage_pct']:>7.1f} {by[key][t]['mentions']:>8,}"
            if t in by[key] else f"{'-':>16}" for t in ths)
        lines.append(f"  {key[0]:<13} {key[1]:<18} {key[2]:<11}{cells}")
    return lines


def rule_lines(table: Sequence[dict[str, Any]]) -> list[str]:
    """What each rule contributes, overall at the lowest threshold: the three
    general rules for every type, and the genus abbreviation for organisms."""
    t0 = min((r["threshold"] for r in table), default=0)
    sel = [r for r in table if r["threshold"] == t0 and r["dimension"] == "all"
           and r["method"] in ("general", "abbrev")]
    lines = ["rules (covered mentions by the rule that matched):"]
    for r in sorted(sel, key=lambda r: (r["entity_type"], r["ontology"], r["method"] != "general")):
        rules = RULES if r["method"] == "general" else (*RULES, ABBREV_RULE)
        parts = "  ".join(f"{k}={r['rule_' + k]:,}" for k in rules)
        lines.append(f"  {r['entity_type']:<13} {r['ontology']:<14} {r['method']:<8} {parts}"
                     f"  ambiguous={r['ambiguous']:,} (settled by the type: "
                     f"{r['fit_decided']:,})")
        if r["method"] == "abbrev" and r["rule_genus_abbrev"]:
            lines.append(f"  {'':<13} {'':<14} {'':<8} of those genus_abbrev: "
                         f"one candidate only={r['genus_by_unique']:,}  "
                         f"document named the genus={r['genus_by_context']:,}  "
                         f"lowest-id fallback={r['genus_by_prior']:,}")
    return lines


#: Kinds printed per entity type and ontology; the rest are summed. All of
#: them are in outputs/coverage/kinds.csv.
MAX_KINDS = 8


def kind_lines(table: Sequence[dict[str, Any]], max_kinds: int = MAX_KINDS) -> list[str]:
    """What the covered mentions were matched to, by kind.

    The first candidate's kind -- the one a linker would take. For SNOMED CT
    the semantic tag, for NCIt the semantic type, for NCBI the region of the
    tree of life. Fixed ontology vocabulary, so it can leave the data machine;
    the concept ids themselves stay in the lookup file and the review.
    """
    t0 = min((r["threshold"] for r in table), default=0)
    sel = [r for r in table if r["threshold"] == t0 and r["dimension"] == "all"
           and r["method"] == "general" and r.get("_kinds")]
    if not sel:
        return []
    lines = ["what the covered mentions were matched to, by kind (general, first candidate):"]
    for r in sorted(sel, key=lambda r: (r["entity_type"], r["ontology"])):
        kinds = r["_kinds"]
        total = sum(kinds.values())
        lines.append(f"  {r['entity_type']} / {r['ontology']}: {total:,} covered, "
                     f"{100 * r['covered_fitting'] / total:.1f}% of the fitting kind")
        ranked = sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0]))
        for kind, n in ranked[:max_kinds]:
            lines.append(f"      {kind[:44]:<44} {n:>8,}  {100 * n / total:5.1f}%")
        rest = sum(n for _, n in ranked[max_kinds:])
        if rest:
            lines.append(f"      {f'({len(ranked) - max_kinds} other kinds)':<44} {rest:>8,}"
                         f"  {100 * rest / total:5.1f}%")
        if r["ontology"] == NCBI:
            lines.append("      (other_eukaryota holds the protozoan parasites -- Plasmodium,"
                         " Toxoplasma, Leishmania -- and any plant or animal taken for a microbe)")
    return lines


def ner_present(cfg: Any) -> bool:
    return any(ner_dir(cfg).glob("*.jsonl"))
