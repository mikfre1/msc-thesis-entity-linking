"""Link the whole corpus, chunk by chunk.

Every main record is cut into chunks exactly as the gold chunks are
(``gold.pages_of``: consecutive slides, or about 500 words of a document,
reference lists left out). Every mention the recognizer found on a chunk, of
the three types and from ``link.ner_floor`` on, gets the answers of the four
approaches without an encoder (``link.approaches``); one model call gives all
four. Per chunk that gives, for each approach, which concepts occur, how
often, and how many mentions are unlinkable. Each mention also keeps its best
candidates with their scores, for the representations of RQ3. The retrieval
experiment reads this run.

Output: ``outputs/link/corpus/<records file>.jsonl``, one line per document:

    {"doc_id", "folder", "record_key", "ner_settings", "settings",
     "pages": [{"page", "start", "end", "unit", "words", "mentions",
                "simple_dictionary": {"concepts": {type: {concept: n}}, "unlinkable": {type: n}},
                "simple_glinker": {...}, "enhanced_dictionary": {...},
                "enhanced_glinker": {...}}],
     "mentions": [[page, start, end, type, <the four answers in the order of ANSWER_KEYS>,
                   score_simple, score_enhanced,
                   [[concept, score, fits, source, similarity], ...]], ...],
     "outside": <mentions not on any chunk: reference lists, stubs>}

``score_simple`` and ``score_enhanced`` are GLinker's best score in the
deciding group of the simple and the enhanced candidates (None without
candidates): with them, another NIL threshold can be applied later without
running the model again. The last field holds the mention's ``TOP_K``
best-scored candidates, for "a mention carries its best k concepts" (RQ3).

Speed. GLinker's label encoder is most of the time of a call, so each
candidate's text is encoded once and kept (``link.label_cache``), and
mentions with the very same candidates -- the same name, again and again --
are scored together (``link.context_batch``), a chunk of documents at a time.
The scores are those of one mention at a time, but for a rounding of the
fourth decimal in about 1% of mentions.

Resuming: a document is linked again only when its record, its recognized
mentions or the settings changed; every finished document is appended to a
``.partial`` file at once, so a stopped run keeps the work done.

Output holds doc_ids, offsets, types and NCIt ids -- no text. Reports hold
counts, folders and NCIt concept names (the ontology's words).
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from . import gold as G
from . import link as L
from .coverage import abbreviation_pairs
from .ner import _read_lines, ner_dir
from .schema import Record, read_jsonl

#: The answers, as stored, in the order of ``link.approaches``.
ANSWER_KEYS = ("simple_dictionary", "simple_glinker", "enhanced_dictionary", "enhanced_glinker")

#: Candidates kept per mention, best score first (RQ3: 1, 3 or 5 per mention).
TOP_K = 5


def corpus_dir(cfg: Any) -> Path:
    return L.link_dir(cfg) / "corpus"


def fingerprint(cfg: Any) -> str:
    """Everything that changes a line: the linker's settings, its NIL
    threshold (the page sets are made at it) and how pages are cut."""
    s = L.settings_from(cfg)
    g = G.settings_from(cfg)
    payload = json.dumps(["four approaches, top 5", s.fingerprint(), s.nil_threshold,
                          L.CASCADE, g.target_words, g.max_words,
                          g.min_words_document, g.min_words_slide, g.exclude_references,
                          s.ner_floor])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _ner_lines(cfg: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(ner_dir(cfg).glob("*.jsonl")):
        out.update(_read_lines(p))
    return out


@dataclass
class Doc:
    """One document on its way through the stage."""
    rec: Record
    ner: dict[str, Any]
    pages: list[G.Page]
    page_input: L.PageInput
    #: (page index, Prepared) for every mention on a page
    prepared: list[tuple[int, L.Prepared]] = field(default_factory=list)
    outside: int = 0


def prepare_doc(rec: Record, ner_line: dict[str, Any], cfg: Any, gen: L.Candidates,
                s: L.LinkSettings) -> Doc:
    """Pages, and every mention on them prepared for the model."""
    types = cfg.get("ner", "types")
    floor = s.ner_floor
    pages = G.pages_of(rec, G.settings_from(cfg))
    mentions = sorted((a, z, types[label]) for _b, a, z, label, score in ner_line["mentions"]
                      if types.get(label) in G.TYPES and score >= floor)
    organisms = [rec.text[a:z] for a, z, t in mentions if t == L.ORGANISM]
    page_input = L.PageInput(rec.doc_id, rec.doc_id, rec.folder, "", rec.text, 0, len(rec.text),
                             sorted((b.start, b.end) for b in rec.blocks), [], [], organisms)
    doc = Doc(rec, ner_line, pages, page_input)
    abbrevs = abbreviation_pairs(rec.text)
    genera = gen.target.organisms.genera(organisms)
    memo: dict[tuple[str, str], tuple] = {}
    for a, z, etype in mentions:
        k = next((i for i, p in enumerate(pages) if p.start <= a and z <= p.end), None)
        if k is None:
            doc.outside += 1
            continue
        key = (rec.text[a:z], etype)
        if key in memo:                       # the same name again: the same candidates
            cands, labels = memo[key]
            lo, hi = L._bounds(page_input, a)
            ctx, ca, cz = L.context(rec.text, a, z, lo, hi, s.context_words)
            prep = L.Prepared(a, z, etype, cands, ctx, ca, cz, labels)
        else:
            prep = L.prepare_one(page_input, a, z, etype, gen, s, abbrevs, genera)
            memo[key] = (prep.cands, prep.labels)
        doc.prepared.append((k, prep))
    return doc


def finish_doc(doc: Doc, scores: Sequence[list[float] | None], cfg: Any,
               s: L.LinkSettings) -> dict[str, Any]:
    """The document's line: per page each answer's concept set, and the
    mentions."""
    t = s.nil_threshold
    per_page: dict[int, list[tuple[str, ...]]] = defaultdict(list)
    rows = []
    for (k, prep), sc in zip(doc.prepared, scores):
        row = L.finish_one(doc.page_input, prep, sc)
        answers = [f(row, t) for _name, f in L.approaches()]
        best = []
        for groups in (L.simple_groups, L.enhanced_groups):
            pool = L.deciding(groups(row))
            best.append(pool[0][3] if pool and pool[0][3] is not None else None)
        top = [[c[0], c[3], bool(c[2]), c[1], c[4]] for c in row["candidates"][:TOP_K]]
        per_page[k].append((prep.etype, *answers))
        rows.append([k, prep.start, prep.end, prep.etype, *answers, *best, top])
    pages = []
    for k, p in enumerate(doc.pages):
        ms = per_page.get(k, [])
        entry = {"page": k, "start": p.start, "end": p.end, "unit": p.unit, "words": p.words,
                 "mentions": len(ms)}
        for i, approach in enumerate(ANSWER_KEYS, 1):
            entry[approach] = G.page_concepts_json([{"type": m[0], "concept_id": m[i]} for m in ms])
        pages.append(entry)
    return {"doc_id": doc.rec.doc_id, "folder": doc.rec.folder,
            "record_key": doc.rec.content_key, "ner_settings": doc.ner.get("settings"),
            "settings": fingerprint(cfg), "pages": pages, "mentions": rows,
            "outside": doc.outside}


def score_docs(docs: Sequence[Doc], scorer: L.Scorer) -> list[list[list[float] | None]]:
    """Every prepared mention of a chunk of documents scored in one go, so
    the same names across documents share calls."""
    items = [(p.ctx, p.a, p.z, p.labels) for d in docs for _, p in d.prepared]
    batch = getattr(scorer, "batch", None)
    flat = batch(items) if batch else [scorer(*it) if it[3] else [] for it in items]
    out, i = [], 0
    for d in docs:
        out.append(flat[i:i + len(d.prepared)])
        i += len(d.prepared)
    return out


@dataclass
class CorpusResult:
    documents: int = 0
    run: int = 0
    resumed: int = 0
    no_ner: int = 0
    seconds: float = 0.0
    mentions_run: int = 0
    lines: list[dict[str, Any]] = field(default_factory=list)
    info: dict[str, str] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)


def _records_files(cfg: Any) -> list[Path]:
    return sorted(Path(cfg.records_dir).glob("*.jsonl"))


def _sample(recs: list[Record], n: int, seed: int) -> list[Record]:
    if len(recs) <= n:
        return recs
    return sorted(random.Random(seed).sample(recs, n), key=lambda r: r.doc_id)


def run_corpus(cfg: Any, mode: str = "sample", scorer: L.Scorer | None = None,
               target: G.Target | None = None, force: bool = False,
               progress: bool = True) -> CorpusResult:
    """Link every main record's pages (``mode="full"``), or a few per file
    (``"sample"``, ``link_corpus.sample_docs``). ``scorer`` None loads
    GLinker's model; pass a function for tests."""
    started = time.monotonic()
    s = L.settings_from(cfg)
    fp = fingerprint(cfg)
    result = CorpusResult()
    if scorer is None:
        scorer, result.info = L.load_scorer(cfg)
    target = target or G.load_ontology(cfg)
    gen = L.Candidates(target, s.max_candidates, s.subspans, s.fuzzy, s.fuzzy_min, dict(s.kinds))
    ner = _ner_lines(cfg)
    chunk = max(1, int(cfg.get("link_corpus", "docs_per_chunk")))
    out_dir = corpus_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    plan: list[tuple[Path, list[Record]]] = []
    for rf in _records_files(cfg):
        recs = [r for r in read_jsonl(rf) if r.role == "main" and r.status == "ok" and r.blocks]
        if mode == "sample":
            recs = _sample(recs, int(cfg.get("link_corpus", "sample_docs")),
                           int(cfg.get("sample", "seed")))
        plan.append((rf, recs))
    total = sum(len(r) for _, r in plan)
    done, last = 0, time.monotonic()

    for rf, recs in plan:
        out = out_dir / f"{rf.stem}.jsonl"
        partial = out.with_suffix(".partial")
        prior = {} if force else {**_read_lines(out), **_read_lines(partial)}
        finished: dict[str, dict[str, Any]] = {}
        todo: list[Record] = []
        for rec in recs:
            line = ner.get(rec.doc_id)
            old = prior.get(rec.doc_id)
            if line is None or line.get("record_key") != rec.content_key:
                result.no_ner += 1
                done += 1
            elif (old and old.get("record_key") == rec.content_key and old.get("settings") == fp
                  and old.get("ner_settings") == line.get("settings")):
                finished[rec.doc_id] = old
                result.resumed += 1
                done += 1
            else:
                todo.append(rec)
        with open(partial, "a", encoding="utf-8", newline="\n") as ph:
            for i in range(0, len(todo), chunk):
                docs = [prepare_doc(r, ner[r.doc_id], cfg, gen, s) for r in todo[i:i + chunk]]
                for d, scores in zip(docs, score_docs(docs, scorer)):
                    line = finish_doc(d, scores, cfg, s)
                    ph.write(json.dumps(line) + "\n")
                    finished[d.rec.doc_id] = line
                    result.run += 1
                    result.mentions_run += len(d.prepared)
                ph.flush()
                done += len(docs)
                if progress and (time.monotonic() - last > 30 or done == total):
                    last = time.monotonic()
                    el = last - started
                    left = (total - done) / (result.run / el) if result.run and el else 0.0
                    print(f"  link-corpus {done}/{total} docs  run={result.run} "
                          f"resumed={result.resumed}  {result.mentions_run:,} mentions  "
                          f"{el / 60:.1f} min  {result.mentions_run / el:.1f} mentions/s"
                          f"  about {left / 60:.0f} min left", file=sys.stderr, flush=True)
        keep = {k: v for k, v in _read_lines(out).items() if k not in finished}
        keep.update(finished)
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            for doc_id in sorted(keep):
                fh.write(json.dumps(keep[doc_id]) + "\n")
        partial.unlink(missing_ok=True)
        result.lines.extend(finished.values())
        result.documents += len(recs)
    result.seconds = time.monotonic() - started
    index = target.lookup.index
    ids = {c for line in result.lines for p in line["pages"] for approach in ANSWER_KEYS
           for cs in p[approach]["concepts"].values() for c in cs}
    result.names = {c: index.preferred_name(c) or "" for c in ids}
    return result


def load_corpus_links(cfg: Any) -> list[dict[str, Any]]:
    """Every finished document line of the corpus run, all folders."""
    out: list[dict[str, Any]] = []
    for p in sorted(corpus_dir(cfg).glob("*.jsonl")):
        out.extend(_read_lines(p).values())
    return out


# --------------------------------------------------------------------------
# report: counts, folders and NCIt names only
# --------------------------------------------------------------------------


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:5.1f}%" if n else "    -"


def report_lines(result: CorpusResult, top: int = 12) -> list[str]:
    lines = [f"documents {result.documents}  linked now {result.run}  resumed {result.resumed}"
             f"  without recognizer mentions (or stale) {result.no_ner}",
             f"  {result.mentions_run:,} mentions linked now in {result.seconds / 60:.1f} min"
             + (f" ({result.mentions_run / result.seconds:.1f}/s)" if result.seconds else "")]
    docs = result.lines
    if not docs:
        return lines + ["  nothing linked"]
    main = ANSWER_KEYS
    short = {"simple_dictionary": "simple dict", "simple_glinker": "simple GLinker",
             "enhanced_dictionary": "enh. dict", "enhanced_glinker": "enh. GLinker"}
    col = {approach: 4 + i for i, approach in enumerate(ANSWER_KEYS)}     # the answer's place in a mention row
    head = "".join(f"{short[a]:>15}" for a in main)
    by_folder: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        by_folder[d["folder"]].append(d)
    lines.append("per folder: documents, pages, mentions on pages (outside pages); "
                 f"answered NIL:{head}")
    for f, ds in sorted(by_folder.items()):
        ms = [m for d in ds for m in d["mentions"]]
        lines.append(
            f"  {f:<20}{len(ds):>6}{sum(len(d['pages']) for d in ds):>8}{len(ms):>10,}"
            f" ({sum(d['outside'] for d in ds):,})" + "".join(
                f"{_pct(sum(m[col[a]] == G.NIL for m in ms), len(ms)):>15}" for a in main))
    ms = [m for d in docs for m in d["mentions"]]
    sysc, base, enhd = col["enhanced_glinker"], col["simple_dictionary"], col["enhanced_dictionary"]
    lines.append(f"  enhanced GLinker agrees with the baseline (simple dictionary) on "
                 f"{_pct(sum(m[sysc] == m[base] for m in ms), len(ms)).strip()} of the mentions, "
                 f"with the enhanced dictionary on {_pct(sum(m[sysc] == m[enhd] for m in ms), len(ms)).strip()}")
    lines.append(f"per type: mentions; linked by{head}")
    for t in G.TYPES:
        mt = [m for m in ms if m[3] == t]
        lines.append(f"  {t:<15}{len(mt):>10,}   " + "".join(
            f"{_pct(sum(m[col[a]] != G.NIL for m in mt), len(mt)):>15}" for a in main))
    lines.append(f"per type: distinct concepts{head}")
    for t in G.TYPES:
        mt = [m for m in ms if m[3] == t]
        lines.append(f"  {t:<15}{'':>13}" + "".join(
            f"{len({m[col[a]] for m in mt} - {G.NIL}):>15,}" for a in main))
    pages = [p for d in docs for p in d["pages"]]
    for approach in ANSWER_KEYS:
        n = [sum(len(cs) for cs in p[approach]["concepts"].values()) for p in pages]
        lines.append(f"page level, {short[approach]}: {len(pages):,} pages, {sum(n) / max(len(n), 1):.1f} "
                     f"concepts per page, {sum(1 for x in n if x == 0):,} pages without any")
    lines.append("most frequent concepts (pages with the concept, enhanced GLinker; the baseline's count, "
                 "simple dictionary, in brackets):")
    for t in G.TYPES:
        cnt = {approach: Counter(c for p in pages for c in p[approach]["concepts"].get(t, {}))
               for approach in ("enhanced_glinker", "simple_dictionary")}
        lines.append(f"  {t}:")
        for c, n in cnt["enhanced_glinker"].most_common(top):
            lines.append(f"    {c:<9} {result.names.get(c, '')[:44]:<44} {n:>7,}  "
                         f"({cnt['simple_dictionary'][c]:,})")
    return lines
