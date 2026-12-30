"""SapBERT and BioLORD in the linking: four approaches more.

The four approaches of ``link`` gain two encoders, each in two roles:

- **enhanced GLinker + SapBERT** and **enhanced GLinker + BioLORD**: the
  encoder's nearest NCIt concepts are one more source of candidates, the last
  group of the cascade, and GLinker's model chooses among them;
- **simple SapBERT** and **simple BioLORD**, an encoder alone: the encoder's
  nearest concept is the answer, NIL below a cosine of ``ALONE_THRESHOLD`` =
  0.9.

How:

- every name of every NCIt concept that fits the mention's type (the type's
  region or an accepted semantic type, ``link.Candidates.fits``) is encoded
  once per encoder; a concept's similarity to a mention is the cosine of its
  closest name;
- the mention is encoded as written, without its sentence;
- the ``NEAREST`` = 10 nearest concepts are the new group. It comes after the
  spelled-alike names and is only reached when every group of enhanced
  GLinker's cascade is empty, so enhanced GLinker's answer never changes where
  the rules found a candidate. There the model scores the ten with enhanced
  GLinker's template, context and NIL threshold;
- an encoder alone answers NIL below a cosine of 0.9. That threshold was
  chosen on the development chunks, by the rule of ``chosen_threshold``,
  after a first test run without one; the report gives both.

**Nothing of the ``link`` step is linked again.** The rows of its runs are
read back (``link.stored_result``): the four approaches without an encoder
come from them, and only the mentions whose cascade is empty are scored by
the model, for the ten new candidates alone. The model scores every
candidate on its own, so these scores are what a run with the new candidates
among the old ones would give.

**One run** on all gold chunks, the dev and the test split together: the
test split needs ``final=True``, and runs once -- refused when
``link_test_encoders.jsonl`` exists; a finished run is read back
(``stored_encoder_links``).

``outputs/link/link_<split>_encoders.jsonl`` holds chunk ids, offsets, types,
concept ids, similarities and scores -- no text. The report holds counts and
scores only; it lists no single chunk or mention. The name vectors are made
from NCIt's words, not the documents', and are not kept.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from . import encoders as E
from . import link as L
from .gold import NIL, Target, load_ontology

#: The nearest concepts each encoder adds as candidates.
NEAREST = 10

#: Mentions compared with all names at once: bounds the memory of one product.
BLOCK = 256

#: The answers that read stored rows and new candidates: (name, answer at a threshold).
Answer = Callable[[dict, float], str]


# --------------------------------------------------------------------------
# the names of the fitting concepts
# --------------------------------------------------------------------------


@dataclass
class NameTable:
    """The names of the concepts that fit one entity type, concept by concept.
    ``names`` index the list of distinct names shared by all types; the names
    of ``concepts[i]`` run from ``starts[i]`` to the next start."""
    concepts: list[str]
    starts: Any
    names: Any


def fitting_concepts(target: Target, s: L.LinkSettings, etype: str) -> list[str]:
    """Every concept of the ontology that fits the type, as for the other
    candidates: in the type's region or of an accepted semantic type."""
    gen = L.Candidates(target, s.max_candidates, s.subspans, s.fuzzy, s.fuzzy_min, dict(s.kinds))
    return sorted(c for c in target.lookup.index.preferred if gen.fits(c, etype))


def name_tables(target: Target, s: L.LinkSettings, types: Sequence[str]
                ) -> tuple[list[str], dict[str, NameTable]]:
    """(the distinct names, one table per type). A name shared by two
    concepts, or two types, is encoded once."""
    import numpy as np

    index = target.lookup.index
    distinct: dict[str, int] = {}
    tables = {}
    for etype in types:
        concepts, starts, names = [], [], []
        for c in fitting_concepts(target, s, etype):
            own = [n for n in (index.names(c) if hasattr(index, "names") else []) if n.strip()]
            own = own or [x for x in [index.preferred_name(c) or ""] if x.strip()]
            if not own:
                continue
            concepts.append(c)
            starts.append(len(names))
            for n in own:
                names.append(distinct.setdefault(n, len(distinct)))
        tables[etype] = NameTable(concepts, np.asarray(starts, dtype=np.int64),
                                  np.asarray(names, dtype=np.int64))
    return list(distinct), tables


def nearest(name_vectors: Any, table: NameTable, queries: Any, k: int = NEAREST
            ) -> list[list[tuple[str, float]]]:
    """Per query vector, the ``k`` concepts of the table with the closest
    name, closest first, as (concept, cosine). Unit vectors, so the dot
    product is the cosine. Equal similarities keep the concepts' code order."""
    import numpy as np

    if not table.concepts:
        return [[] for _ in range(len(queries))]
    v = np.asarray(name_vectors, dtype=np.float32)[table.names]
    q = np.asarray(queries, dtype=np.float32)
    out = []
    for b in range(0, len(q), BLOCK):
        sims = q[b:b + BLOCK] @ v.T
        per_concept = np.maximum.reduceat(sims, table.starts, axis=1)
        order = np.argsort(-per_concept, axis=1, kind="stable")[:, :k]
        for i, row in enumerate(order):
            out.append([(table.concepts[j], float(per_concept[i, j])) for j in row])
    return out


# --------------------------------------------------------------------------
# the four new answers
# --------------------------------------------------------------------------


def short_name(m: E.Model) -> str:
    """"SapBERT", "BioLORD": the model's name without its year."""
    return m.name.split("-")[0]


def reaches_new(row: dict[str, Any]) -> bool:
    """Whether the mention reaches the new group: every group of enhanced
    GLinker's cascade is empty."""
    return not any(g for _name, g in L.enhanced_groups(row))


def best_new(row: dict[str, Any], key: str, threshold: float) -> str:
    """GLinker's choice among an encoder's nearest concepts: the best score,
    the nearer of two equal ones, NIL below the threshold."""
    scored = [c for c in row["nearest"].get(key, []) if c[2] is not None]
    if not scored:
        return NIL
    best = max(scored, key=lambda c: c[2])               # max keeps the first of equal scores
    return best[0] if best[2] >= threshold else NIL


def plus(key: str) -> Answer:
    """Enhanced GLinker with the encoder's candidates as the last group."""
    return lambda r, t: (best_new(r, key, t) if reaches_new(r)
                         else L.answer(L.ENHANCED_GLINKER, r, t))


def nearest_only(key: str) -> Answer:
    """The encoder on its own as first run: its nearest concept, no NIL
    threshold. Reported only as the first run, beside the correction."""
    return lambda r, t: (r["nearest"].get(key) or [[NIL]])[0][0]


#: The similarity thresholds swept for an encoder alone: its nearest
#: concept is the answer when the cosine reaches the threshold, else NIL.
SIM_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
SHORT_SOURCE = {"gold spans": "linking alone", "recognized": "recognition + linking"}

#: An encoder alone answers NIL below this cosine: the threshold the
#: development chunks chose for both encoders by the rule of ``chosen_threshold``.
ALONE_THRESHOLD = 0.9


def alone_at(key: str, threshold: float) -> Answer:
    """The encoder on its own with a NIL threshold on the cosine."""
    def answer(r: dict[str, Any], _t: float) -> str:
        near = r["nearest"].get(key) or []
        return near[0][0] if near and near[0][1] >= threshold else NIL
    return answer


def alone(key: str) -> Answer:
    """The encoder on its own, as reported: its nearest concept, NIL
    below a cosine of ``ALONE_THRESHOLD``."""
    return alone_at(key, ALONE_THRESHOLD)


def approaches(s: L.LinkSettings, models: Sequence[E.Model]) -> list[tuple[str, Answer]]:
    """The eight approaches, in the order of the reports: the four approaches,
    then each encoder with enhanced GLinker, then each on its own."""
    return (L.approaches()
            + [(f"{L.ENHANCED_GLINKER} + {short_name(m)}", plus(m.key)) for m in models]
            + [(f"simple {short_name(m)}", alone(m.key)) for m in models])


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------


class EncoderLinksDone(RuntimeError):
    """The test split has been run for the new approaches (once only)."""


def out_path(cfg: Any, split: str) -> Path:
    return L.link_dir(cfg) / f"link_{split}_encoders.jsonl"


def fingerprint(s: L.LinkSettings, models: Sequence[E.Model], commits: dict[str, str]) -> str:
    """Everything that changes an answer here: the link step's settings (its rows
    are read back), the encoders with the commits loaded, and ``NEAREST``."""
    payload = json.dumps(["link encoders, the last cascade group", s.fingerprint(),
                          NEAREST, [m.__dict__ for m in models], sorted(commits.items())])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _rows(result: L.LinkResult) -> list[tuple[str, int, dict[str, Any]]]:
    return ([("gold", i, r) for i, r in enumerate(result.rows)]
            + [("recognized", i, r) for i, r in enumerate(result.recognized)])


def add_encoder_candidates(rows: Sequence[dict[str, Any]], pages: dict[str, L.PageInput],
                           target: Target, s: L.LinkSettings, es: E.Settings,
                           loader: E.Loader | None,
                           scorer_loader: Callable[[], tuple[L.Scorer, dict[str, str]]],
                           progress: bool = True,
                           reaches: Callable[[dict[str, Any]], bool] | None = None,
                           trim: bool = False) -> tuple[dict[str, str], dict[str, str]]:
    """Give every linked row ``nearest``: per encoder its ``NEAREST`` concepts
    as [concept, cosine, GLinker's score], the score only where the row
    reaches the new group. Each encoder is loaded once and freed before the
    next; GLinker's model is loaded after them (``scorer_loader``), so the two
    never share the GPU. Returns (the commits loaded, what was loaded). Used on
    the gold chunks and by the corpus run.

    ``reaches`` says whether a row reaches the new group (``reaches_new`` on
    a row with all its candidates; ``corpus_reaches`` on a stored corpus
    row). ``trim`` keeps only the nearest concept of a row that does not
    reach it -- all an encoder alone needs -- so that the corpus's
    mentions fit in memory."""
    import numpy as np

    t0 = time.monotonic()
    reaches = reaches or reaches_new
    texts = {pid: p.text for pid, p in pages.items()}
    types = sorted({r["type"] for r in rows})
    distinct, tables = name_tables(target, s, types)
    if progress:
        print(f"  {len(rows):,} mentions; {len(distinct):,} distinct NCIt names of "
              + ", ".join(f"{len(tables[t].concepts):,} {t} concepts" for t in types),
              file=sys.stderr, flush=True)
    full = [reaches(r) for r in rows]
    for r in rows:
        r["nearest"] = {}
    commits: dict[str, str] = {}
    info: dict[str, str] = {}
    loader = loader or (lambda m, st: E.load_encoder(m, st, progress))
    for m in es.models:
        enc = loader(m, es)
        commits[m.key] = enc.commit
        info[f"encoder {m.key}"] = ", ".join(f"{k} {v}" for k, v in enc.info.items())
        names = enc.encode(enc.tokenize(distinct)) if distinct else np.zeros((0, 1))
        for etype in types:
            on = [(r, f) for r, f in zip(rows, full) if r["type"] == etype]
            surfaces = sorted({texts[r["page_id"]][r["start"]:r["end"]] for r, _f in on})
            q = enc.encode(enc.tokenize(surfaces)) if surfaces else np.zeros((0, 1))
            near = dict(zip(surfaces, nearest(names, tables[etype], q)))
            for r, f in on:
                found = near[texts[r["page_id"]][r["start"]:r["end"]]]
                r["nearest"][m.key] = [[c, sim, None] for c, sim in
                                       (found if f or not trim else found[:1])]
        del enc, names
        E._free_memory()
        if progress:
            print(f"  {m.key}: names and mentions encoded ({time.monotonic() - t0:.0f}s)",
                  file=sys.stderr, flush=True)
    reached = [r for r, f in zip(rows, full) if f]
    if not reached:
        return commits, info
    scorer, more = scorer_loader()
    info.update(more)
    index = target.lookup.index
    items, owners = [], []
    for r in reached:
        concepts = list(dict.fromkeys(c[0] for key in r["nearest"] for c in r["nearest"][key]))
        if not concepts:
            continue
        page = pages[r["page_id"]]
        lo, hi = L._bounds(page, r["start"])
        ctx, a, z = L.context(page.text, r["start"], r["end"], lo, hi, s.context_words)
        items.append((ctx, a, z, L.labels_for(index, concepts, s.template)))
        owners.append((r, concepts))
    # many mentions per call where the model offers it (the corpus run's batch, the
    # same scores as one at a time), a block at a time for the progress line
    batch = getattr(scorer, "batch", None)
    step = 2000 if batch else 200
    for k in range(0, len(items), step):
        part = items[k:k + step]
        scored = batch(part) if batch else [scorer(*it) for it in part]
        for (r, concepts), scores in zip(owners[k:k + step], scored):
            by_concept = dict(zip(concepts, scores)) if scores is not None else {}
            for key in r["nearest"]:
                for c in r["nearest"][key]:
                    c[2] = by_concept.get(c[0])
        if progress:
            print(f"  scored {min(k + step, len(items)):,} of {len(items):,} mentions that reach "
                  f"the new group ({time.monotonic() - t0:.0f}s)", file=sys.stderr, flush=True)
    return commits, info
    scorer, more = scorer_loader()
    info.update(more)
    index = target.lookup.index
    for k, r in enumerate(reached, 1):
        concepts = list(dict.fromkeys(c[0] for key in r["nearest"] for c in r["nearest"][key]))
        if not concepts:
            continue
        page = pages[r["page_id"]]
        lo, hi = L._bounds(page, r["start"])
        ctx, a, z = L.context(page.text, r["start"], r["end"], lo, hi, s.context_words)
        scores = scorer(ctx, a, z, L.labels_for(index, concepts, s.template))
        by_concept = dict(zip(concepts, scores)) if scores is not None else {}
        for key in r["nearest"]:
            for c in r["nearest"][key]:
                c[2] = by_concept.get(c[0])
        if progress and (k % 200 == 0 or k == len(reached)):
            print(f"  scored {k:,} of {len(reached):,} mentions that reach the new group "
                  f"({time.monotonic() - t0:.0f}s)", file=sys.stderr, flush=True)
    return commits, info


def run_encoder_links(cfg: Any, splits: Sequence[str] = ("dev",), final: bool = False,
                      loader: E.Loader | None = None, scorer: L.Scorer | None = None,
                      target: Target | None = None, progress: bool = True
                      ) -> dict[str, L.LinkResult]:
    """The eight approaches on the stored link-step runs of ``splits``. Each
    encoder is loaded once, encodes the names of the fitting concepts and
    every mention; then GLinker's model scores the new candidates of the
    mentions that reach the new group. ``loader`` and ``scorer`` None load
    the models (a GPU); tests pass fakes. The test split needs
    ``final=True`` and runs once."""
    s = L.settings_from(cfg)
    es = E.settings_from(cfg)
    if "test" in splits:
        if not final:
            raise L.TestSplitLocked("the test split runs once for the new approaches, together "
                                    "with dev: final=True")
        if out_path(cfg, "test").exists():
            raise EncoderLinksDone("the test split has been run for the new approaches already "
                                   f"({out_path(cfg, 'test').name}): once only")
        if L.frozen_problems(s):
            raise L.NotFrozen("enhanced GLinker must be the frozen one: "
                              + "; ".join(L.frozen_problems(s)))
    target = target or load_ontology(cfg)
    results = {sp: L.stored_result(cfg, sp, target=target, final=final) for sp in splits}
    pages = {p.page_id: p for sp in splits for p in L.gold_pages(cfg, sp, with_recognized=False)}
    rows = [r for sp in splits for _kind, _i, r in _rows(results[sp])]
    if scorer is None:
        def scorer_loader():
            sc, glinker = L.load_scorer(cfg)
            return sc, {f"GLinker {k}": v for k, v in glinker.items()}
    else:
        def scorer_loader():
            return scorer, {}
    commits, info = add_encoder_candidates(rows, pages, target, s, es, loader, scorer_loader,
                                           progress)
    fp = fingerprint(s, es.models, commits)
    for sp in splits:
        results[sp].info = {**info, "encoders fingerprint": fp}
    return results


def write_encoder_links(cfg: Any, results: dict[str, L.LinkResult]) -> list[Path]:
    """``link_<split>_encoders.jsonl``: per mention its place in the stored
    rows, page id, offsets, type, and per encoder the nearest concepts with
    their similarity and GLinker's score -- ids and numbers only."""
    paths = []
    for sp, result in results.items():
        path = out_path(cfg, sp)
        path.parent.mkdir(parents=True, exist_ok=True)
        fp = result.info.get("encoders fingerprint", "")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for kind, i, r in _rows(result):
                fh.write(json.dumps({"kind": kind, "i": i, "page_id": r["page_id"],
                                     "start": r["start"], "end": r["end"], "type": r["type"],
                                     "nearest": r["nearest"], "settings": fp}) + "\n")
        paths.append(path)
    return paths


def stored_encoder_links(cfg: Any, split: str = "dev", final: bool = False,
                         target: Target | None = None) -> L.LinkResult:
    """A finished run read back: the stored link-step rows with the new
    candidates attached, no model. Refused when the link-step rows changed
    since (another row count or another mention at a place)."""
    result = L.stored_result(cfg, split, target=target, final=final)
    path = out_path(cfg, split)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found: run the link-encoders step first")
    stored = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = _rows(result)
    if len(stored) != len(rows):
        raise L.NotFrozen(f"{path.name} has {len(stored)} mentions, the link-step run "
                          f"{len(rows)}: the link step ran again since")
    for d, (kind, i, r) in zip(stored, rows):
        if (d["kind"], d["i"], d["page_id"], d["start"], d["end"], d["type"]) != \
                (kind, i, r["page_id"], r["start"], r["end"], r["type"]):
            raise L.NotFrozen(f"{path.name} does not match the link-step rows: the link step ran "
                              "again since")
        r["nearest"] = d["nearest"]
    result.info = {"encoders fingerprint": stored[0]["settings"] if stored else ""}
    result.source += f"; new candidates read back from {path.name}"
    return result


# --------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------


def combined(results: dict[str, L.LinkResult]) -> L.LinkResult:
    """The splits as one set of chunks: all gold chunks."""
    first = next(iter(results.values()))
    out = L.LinkResult("all", [], [], {}, first.settings)
    for r in results.values():
        out.rows += r.rows
        out.recognized += r.recognized
        out.gold_by_page.update(r.gold_by_page)
        out.pages.update(r.pages)
    return out


def scores_of(result: L.LinkResult, answers: Sequence[tuple[str, Answer]], source: str,
              types: Sequence[str] | None = None) -> dict[str, list[L.PageCounts]]:
    """approach -> one PageCounts per chunk, as ``link.page_scores``; with
    ``types``, the concepts of those types only."""
    t = result.settings.nil_threshold
    rows = result.rows if source == "gold spans" else result.recognized
    gold = L.gold_sets(result)
    out = {}
    for name, f in answers:
        pred = L.page_sets(result, rows, lambda r, f=f: f(r, t))
        out[name] = [L.compare(gold[pid][0], pred[pid][0], types) for pid in result.gold_by_page]
    return out


def _table(result: L.LinkResult, answers: Sequence[tuple[str, Answer]], source: str,
           width: int = 30) -> tuple[list[str], dict[str, float], dict[str, tuple[float, float]]]:
    """(lines, F1 per approach, the interval of each difference to enhanced
    GLinker)."""
    per = scores_of(result, answers, source)
    ci, diffs = L.bootstrap(per)
    lines = [f"  {L.PAGE_SOURCES[source]}:",
             f"    {'approach':<{width}}{'P':>6}{'R':>6}{'F1':>6}{'F1 95% interval':>17}"
             f"{'F1 - enh. GLinker':>19}{'95% interval':>17}"]
    f1s, against = {}, {}
    base = L._f1(L._total(per[L.ENHANCED_GLINKER]))
    for name, counts in per.items():
        tot = L._total(counts)
        f1s[name] = L._f1(tot)
        lo, hi = ci[name]
        cell = ""
        if (name, L.ENHANCED_GLINKER) in diffs:
            dlo, dhi = diffs[(name, L.ENHANCED_GLINKER)]
            against[name] = (dlo, dhi)
            cell = f"{100 * (f1s[name] - base):+19.1f}{f'[{100 * dlo:+.1f}, {100 * dhi:+.1f}]':>17}"
        lines.append(f"    {name:<{width}}{L._cells(tot)}{f'[{100 * lo:.1f}, {100 * hi:.1f}]':>17}{cell}")
    return lines, f1s, against


def split_lines(result: L.LinkResult, answers: Sequence[tuple[str, Answer]],
                models: Sequence[E.Model], title: str
                ) -> tuple[list[str], dict[str, float], dict[str, tuple[float, float]]]:
    t = result.settings.nil_threshold
    lines = ["", f"== {title}: {len(result.gold_by_page)} chunks, {len(result.rows)} gold "
                 f"mentions, {len(result.recognized)} recognized =="]
    gold_lines, f1s, against = _table(result, answers, "gold spans")
    lines += gold_lines
    if result.recognized:
        lines += _table(result, answers, "recognized")[0]
    lines.append("  mention level, the gold spans: right answers (NIL right when the gold is NIL)")
    for name, f in answers:
        k, n = L._acc(result.rows, lambda r, f=f: f(r, t))
        lines.append(f"    {name:<30}{k:>5} of {n:<5}{L._pct(k, n)}")
    reach = [r for r in result.rows if reaches_new(r)]
    linkable = [r for r in reach if r["gold"] != NIL]
    lines.append(f"  the new group: {len(reach)} of {len(result.rows)} gold mentions reach it "
                 f"(no candidate in enhanced GLinker's cascade), {len(linkable)} of them linkable")
    for m in models:
        among = sum(1 for r in linkable if r["gold"] in {c[0] for c in r["nearest"].get(m.key, [])})
        answered = sum(1 for r in reach if best_new(r, m.key, t) != NIL)
        right = sum(1 for r in reach if best_new(r, m.key, t) == r["gold"] != NIL)
        first = sum(1 for r in result.rows if r["gold"] != NIL
                    and (r["nearest"].get(m.key) or [[NIL]])[0][0] == r["gold"])
        n_link = sum(1 for r in result.rows if r["gold"] != NIL)
        lines.append(f"    {short_name(m)}: gold among the {NEAREST} nearest for {among} of "
                     f"{len(linkable)}; GLinker links {answered} of {len(reach)}, {right} right; "
                     f"nearest concept = gold for {first} of {n_link} linkable gold mentions")
    return lines, f1s, against


def group_lines(result: L.LinkResult, answers: Sequence[tuple[str, Answer]]) -> list[str]:
    """The eight approaches broken down as the thesis breaks down the four
    without an encoder, all read off the stored rows: the chunks
    exactly right; per entity type the concept sets of the type, pooled over
    the chunks, with the interval, the mentions right and each approach minus
    enhanced GLinker; per type with the recognizer's mentions; and per
    document type the F1 of its chunks, or what an approach added where the
    gold set has no concept. The four without an encoder must give the same
    figures as the link step's report: that is the check that nothing moved."""
    t = result.settings.nil_threshold
    gold = L.gold_sets(result)
    pids = list(result.gold_by_page)
    sources = ["gold spans"] + (["recognized"] if result.recognized else [])
    per_source = {src: scores_of(result, answers, src) for src in sources}
    names = [n for n, _f in answers]
    lines = ["  chunks exactly right (the chunk's concept set equals the gold set's):"]
    for src in sources:
        lines.append(f"    {L.PAGE_SOURCES[src]}:")
        lines += [f"      {name:<30}{sum(c.exact for c in counts):>4} of {len(counts)}"
                  for name, counts in per_source[src].items()]

    lines.append("  by entity type, linking alone (the concept sets of the type, pooled over "
                 "the chunks):")
    for ty in L.TYPES:
        n = sum(1 for g in gold.values() for k in g[0] if k[0] == ty)
        if not n:
            continue
        sub = scores_of(result, answers, "gold spans", types=[ty])
        ci, diffs = L.bootstrap(sub)
        base = L._f1(L._total(sub[L.ENHANCED_GLINKER]))
        rows_of_type = [r for r in result.rows if r["type"] == ty]
        lines.append(f"    {ty} ({n} gold concepts):")
        lines.append(f"      {'approach':<30}{'P':>6}{'R':>6}{'F1':>6}{'F1 95% interval':>17}"
                     f"{'mentions right':>17}{'F1 - enh. GLinker':>19}{'95% interval':>17}")
        for name, f in answers:
            tot = L._total(sub[name])
            lo, hi = ci[name]
            k, m = L._acc(rows_of_type, lambda r, f=f: f(r, t))
            cell = ""
            if (name, L.ENHANCED_GLINKER) in diffs:
                dlo, dhi = diffs[(name, L.ENHANCED_GLINKER)]
                cell = (f"{100 * (L._f1(tot) - base):+19.1f}"
                        f"{f'[{100 * dlo:+.1f}, {100 * dhi:+.1f}]':>17}")
            lines.append(f"      {name:<30}{L._cells(tot)}"
                         f"{f'[{100 * lo:.1f}, {100 * hi:.1f}]':>17}"
                         f"{f'{k} of {m} {L._pct(k, m)}':>17}{cell}")
    # the approaches as rows, so that a line stays short enough to paste back
    typed = [ty for ty in L.TYPES if any(k[0] == ty for g in gold.values() for k in g[0])]
    if result.recognized and typed:
        lines.append("  by entity type, recognition + linking: F1 of the concept sets of the type")
        subs = {ty: scores_of(result, answers, "recognized", types=[ty]) for ty in typed}
        lines.append(f"    {'approach':<30}" + "".join(f"{ty:>16}" for ty in typed))
        for name in names:
            lines.append(f"    {name:<30}" + "".join(
                f"{100 * L._f1(L._total(subs[ty][name])):16.1f}" for ty in typed))

    folders = sorted({str(result.pages.get(pid, {}).get("folder", "")) for pid in pids})
    members = {v: [i for i, pid in enumerate(pids)
                   if str(result.pages.get(pid, {}).get("folder", "")) == v] for v in folders}
    lines.append("  by document type: F1 of the concept sets of its chunks, or, where the "
                 "gold set has no concept, the concepts an approach added")
    for j, v in enumerate(folders):
        n = sum(len(gold[pids[i]][0]) for i in members[v])
        lines.append(f"    ({j + 1}) {v or '(none)'}: {len(members[v])} chunks, {n} gold concepts")
    for src in sources:
        lines.append(f"    {L.PAGE_SOURCES[src]}:")
        lines.append(f"      {'approach':<30}" + "".join(f"{f'({j + 1})':>15}"
                                                       for j in range(len(folders))))
        for name in names:
            lines.append(f"      {name:<30}" + "".join(
                L._group_cell(L._total(per_source[src][name][i] for i in members[v]))
                for v in folders))
    return lines


def thresholded(models: Sequence[E.Model]) -> list[tuple[str, str, Callable[[float], Answer]]]:
    """The approaches with a NIL threshold, for the sweep: (name,
    what the threshold cuts, the answer at a threshold). The two GLinkers on
    the model's score, each encoder alone on the cosine of its nearest
    concept. One rule for all four, so that none is favoured."""
    def glinker(name: str) -> Callable[[float], Answer]:
        return lambda t: (lambda r, _t: L.answer(name, r, t))
    return ([(L.SIMPLE_GLINKER, "GLinker's score", glinker(L.SIMPLE_GLINKER)),
             (L.ENHANCED_GLINKER, "GLinker's score", glinker(L.ENHANCED_GLINKER))]
            + [(f"simple {short_name(m)}", "cosine", lambda t, k=m.key: alone_at(k, t))
               for m in models])


def chosen_threshold(result: L.LinkResult, at: Callable[[float], Answer]) -> float:
    """The rule, fixed before the test split was read: the threshold
    of ``SIM_THRESHOLDS`` with the best chunk-level F1 of recognition and
    linking on the development chunks; of equal ones the lowest."""
    best, best_f1 = SIM_THRESHOLDS[0], -1.0
    for t in SIM_THRESHOLDS:
        per = scores_of(result, [("x", at(t))], "recognized")
        f1 = L._f1(L._total(per["x"]))
        if f1 > best_f1 + 1e-12:
            best, best_f1 = t, f1
    return best


def sweep_lines(results: dict[str, L.LinkResult], models: Sequence[E.Model]) -> list[str]:
    """Every approach with a NIL threshold, swept over ``SIM_THRESHOLDS``
    with one rule for all: per split the sweep, as a description;
    then, where the development chunks are there, the threshold each chooses
    there, applied once to the test chunks, beside the approaches as run.
    The encoders alone are reported at the threshold chosen here
    (``ALONE_THRESHOLD``) and their first run, with none, is the comparison;
    the GLinkers keep 0.5 and their chosen thresholds are a check. Read from
    the stored rows: nothing is linked or encoded again."""
    s = next(iter(results.values())).settings
    approaches_t = thresholded(models)
    lines = ["", "== the NIL threshold, one rule for every approach that has one ==",
             "  the two GLinkers cut on the model's score, an encoder alone on the cosine of its "
             f"nearest concept; reported: GLinker {s.nil_threshold}, the encoders "
             f"{ALONE_THRESHOLD} (none in their first run)"]
    for sp, r in results.items():
        sources = ["gold spans"] + (["recognized"] if r.recognized else [])
        lines.append(f"  split {sp}: chunk-level P / R / F1, mention accuracy and NIL answers "
                     "on the gold spans")
        for name, cut, at in approaches_t:
            lines.append(f"    {name}, cut on {cut}:")
            lines.append(f"      {'threshold':<10}" + "".join(f"{SHORT_SOURCE[src]:>26}" for src in sources)
                         + f"{'mention acc.':>14}{'NIL':>6}")
            grid = ((None,) if cut == "cosine" else ()) + SIM_THRESHOLDS
            for t in grid:
                f = (dict((f"simple {short_name(m)}", nearest_only(m.key)) for m in models)[name]
                     if t is None else at(t))
                cells = ""
                for src in sources:
                    tot = L._total(scores_of(r, [("x", f)], src)["x"])
                    prf = (f"{100 * L._rate(tot.tp, tot.tp + tot.fp):.1f} / "
                           f"{100 * L._rate(tot.tp, tot.tp + tot.fn):.1f} / {100 * L._f1(tot):.1f}")
                    cells += f"{prf:>26}"
                k, n = L._acc(r.rows, lambda row, f=f: f(row, s.nil_threshold))
                nil = sum(1 for row in r.rows if f(row, s.nil_threshold) == NIL)
                label = "none" if t is None else f"{t:.2f}"
                reported = ALONE_THRESHOLD if cut == "cosine" else s.nil_threshold
                mark = ("  <- first run" if t is None
                        else "  <- reported" if abs(t - reported) < 1e-9 else "")
                lines.append(f"      {label:<10}{cells}{L._pct(k, n):>14}{nil:>6}{mark}")
        # how the nearest concept's cosine separates right from wrong answers
        for m in models:
            right = sorted(row["nearest"][m.key][0][1] for row in r.rows
                           if row["nearest"].get(m.key) and row["nearest"][m.key][0][0] == row["gold"])
            wrong = sorted(row["nearest"][m.key][0][1] for row in r.rows
                           if row["nearest"].get(m.key) and row["nearest"][m.key][0][0] != row["gold"])
            med = lambda v: f"{v[len(v) // 2]:.2f}" if v else "-"
            lines.append(f"    {short_name(m)}, gold spans: cosine of the nearest concept, median "
                         f"{med(right)} where it is right ({len(right)}), {med(wrong)} where it "
                         f"is wrong ({len(wrong)})")
    if "dev" in results and "test" in results:
        dev, test = results["dev"], results["test"]
        chosen = {name: chosen_threshold(dev, at) for name, _cut, at in approaches_t}
        lines.append("  the threshold each approach chooses on the development chunks (best F1 of "
                     "recognition and linking, the lowest of equal ones): "
                     + ", ".join(f"{name} {t:.2f}" for name, t in chosen.items()))
        for m in models:
            name = f"simple {short_name(m)}"
            if abs(chosen[name] - ALONE_THRESHOLD) > 1e-9:
                lines.append(f"  PROBLEM: {name} chooses {chosen[name]:.2f} on the development "
                             f"chunks, but is reported at {ALONE_THRESHOLD}")
        reported = dict(approaches(s, models))
        firsts = {f"simple {short_name(m)}": nearest_only(m.key) for m in models}
        answers = []
        for name, _cut, at in approaches_t:
            answers.append((f"{name}, reported", reported[name]))
            if name in firsts:
                answers.append((f"{name}, first run (no NIL)", firsts[name]))
            else:
                answers.append((f"{name}, NIL < {chosen[name]:.2f}", at(chosen[name])))
        # enhanced GLinker as reported first, as the approach the others are set against
        answers.insert(0, answers.pop(2))
        renamed = [(L.ENHANCED_GLINKER if n == f"{L.ENHANCED_GLINKER}, reported" else n, f)
                   for n, f in answers]
        lines.append("  the test chunks, each approach as reported and the other way: the GLinkers "
                     "with the threshold chosen on development, the encoders alone as first run "
                     "(the difference to enhanced GLinker as reported):")
        for src in ["gold spans"] + (["recognized"] if test.recognized else []):
            lines += ["  " + ln for ln in _table(test, renamed, src, width=40)[0]]
        lines.append("    mention level, the gold spans:")
        for name, f in renamed:
            k, n = L._acc(test.rows, lambda row, f=f: f(row, s.nil_threshold))
            lines.append(f"      {name:<40}{k:>5} of {n:<5}{L._pct(k, n)}")
    return lines


def header_lines(results: dict[str, L.LinkResult]) -> list[str]:
    first = next(iter(results.values()))
    s = first.settings
    lines = [f"splits: {', '.join(results)}   link-step settings {s.fingerprint()}   "
             f"encoders {first.info.get('encoders fingerprint', '')}",
             f"  new candidates: the {NEAREST} NCIt concepts of a fitting kind nearest "
             "to the mention as written (the cosine of the closest name), the last group of "
             f"enhanced GLinker's cascade; GLinker chooses, NIL below {s.nil_threshold}",
             f"  simple SapBERT and simple BioLORD, an encoder alone: its nearest concept, NIL below "
             f"a cosine of {ALONE_THRESHOLD}"]
    lines += [f"  {k}: {v}" for k, v in first.info.items() if k != "encoders fingerprint"]
    for r in results.values():
        if r.source:
            lines.append(f"  {r.split}: {r.source}")
    problems = L.frozen_problems(s)
    lines.append("  enhanced GLinker frozen: " + ("yes" if not problems
                                                         else "NO -- " + "; ".join(problems)))
    return lines


def report_lines(results: dict[str, L.LinkResult], models: Sequence[E.Model]) -> list[str]:
    """The eight approaches per split and on all chunks together, and each
    new one against enhanced GLinker on all chunks."""
    lines = header_lines(results)
    s = next(iter(results.values())).settings
    answers = approaches(s, models)
    for sp, r in results.items():
        lines += split_lines(r, answers, models, f"split {sp}")[0]
        lines += ["", f"== split {sp}: the eight approaches by entity type and by document "
                      "type =="]
        lines += group_lines(r, answers)
    if len(results) > 1:
        more, f1s, against = split_lines(combined(results), answers, models,
                                         "all gold chunks together")
        lines += more
        lines += ["", "== against enhanced GLinker on all gold chunks (for the choice of an "
                      "RQ2 condition) =="]
        for name, _f in answers[4:]:
            lo, _hi = against.get(name, (0.0, 0.0))
            lines.append(f"  {name:<30}F1 {100 * f1s[name]:.1f} against "
                         f"{100 * f1s[L.ENHANCED_GLINKER]:.1f}: "
                         f"{'higher' if f1s[name] > f1s[L.ENHANCED_GLINKER] else 'not higher'}; "
                         f"interval of the difference {'above 0' if lo > 0 else 'includes 0 or below'}")
    lines += sweep_lines(results, models)
    return lines


# --------------------------------------------------------------------------
# the whole corpus: the four new approaches on the corpus run
# --------------------------------------------------------------------------

#: Per corpus mention the four new answers are stored in this order: enhanced
#: GLinker + each encoder, then each encoder alone (the order of the models).

#: A stored mention of the corpus run: [page, start, end, type, the four
#: answers of ``link_corpus.ANSWER_KEYS``, score_simple, score_enhanced, top candidates].
_EG, _SCORE_ENHANCED, _TOP = 4 + 3, 4 + 4 + 1, 4 + 4 + 2


def corpus_reaches(row: dict[str, Any]) -> bool:
    """Whether a stored corpus mention reaches the new group. The corpus run keeps
    enhanced GLinker's best score in its deciding group (None without a
    candidate there) and the five best-scored candidates, not every
    candidate: so a mention reaches the group when the score is None and no
    kept candidate belongs to a group of the cascade (of a fitting kind, and
    a spelled-alike one similar enough). The second condition only matters
    for a span the model could not score at all, whose candidates carry no
    score."""
    if row["score_enhanced"] is not None:
        return False
    return not any(fits and (source != "fuzzy" or (sim or 0) >= L.CASCADE_FUZZY_MIN)
                   for _c, _sc, fits, source, sim in row["top"])


def corpus_out(cfg: Any) -> Path:
    return L.link_dir(cfg) / "corpus_encoders.jsonl"


@dataclass
class CorpusEncoders:
    #: the corpus run's document lines, as read back
    docs: list[dict[str, Any]]
    #: doc_id -> the four new answers per stored mention, in its order
    answers: dict[str, list[list[str]]]
    #: per stored mention, whether it reached the new group
    reached: dict[str, list[bool]]
    names: dict[str, str]
    info: dict[str, str]
    models: tuple[E.Model, ...]
    problems: list[str]


def run_corpus_encoders(cfg: Any, loader: E.Loader | None = None,
                        scorer: L.Scorer | None = None, target: Target | None = None,
                        progress: bool = True) -> CorpusEncoders:
    """The four new approaches on every mention of the corpus run, read
    back: nothing of the corpus run is linked again. The settings are those
    of the gold chunks; an encoder alone answers with its nearest concept, NIL below a
    cosine of ``ALONE_THRESHOLD``, enhanced
    GLinker with an encoder keeps enhanced GLinker's answer unless its
    cascade was empty (``corpus_reaches``), where GLinker's model chooses
    among the encoder's ten nearest concepts. ``loader`` and ``scorer`` None
    load the models (a GPU); tests pass fakes. No gold set is involved, so
    there is no split and nothing to protect: the numbers describe the
    corpus."""
    from . import link_corpus as C
    from .coverage import load_records_by_id

    s = L.settings_from(cfg)
    es = E.settings_from(cfg)
    target = target or load_ontology(cfg)
    docs = C.load_corpus_links(cfg)
    if not docs:
        raise FileNotFoundError("no corpus run found: run the link-corpus step first")
    problems = []
    stale = sum(1 for d in docs if d.get("settings") != C.fingerprint(cfg))
    if stale:
        problems.append(f"{stale} documents of the corpus run were linked with other settings than "
                        "those in force: they are read as they are")
    records = load_records_by_id(cfg)
    pages: dict[str, L.PageInput] = {}
    rows: list[dict[str, Any]] = []
    for d in docs:
        rec = records.get(d["doc_id"])
        if rec is None:
            problems.append("a document of the corpus run has no record now: left out")
            continue
        pages[d["doc_id"]] = L.PageInput(d["doc_id"], d["doc_id"], d["folder"], "", rec.text, 0,
                                         len(rec.text), sorted((b.start, b.end) for b in rec.blocks),
                                         [])
        for m in d["mentions"]:
            rows.append({"page_id": d["doc_id"], "start": m[1], "end": m[2], "type": m[3],
                         "eg": m[_EG], "score_enhanced": m[_SCORE_ENHANCED], "top": m[_TOP]})
    if scorer is None:
        def scorer_loader():
            sc, glinker = L.load_scorer(cfg)
            return sc, {f"GLinker {k}": v for k, v in glinker.items()}
    else:
        def scorer_loader():
            return scorer, {}
    commits, info = add_encoder_candidates(rows, pages, target, s, es, loader, scorer_loader,
                                           progress, reaches=corpus_reaches, trim=True)
    t = s.nil_threshold
    keys = [m.key for m in es.models]
    answers: dict[str, list[list[str]]] = {pid: [] for pid in pages}
    reached: dict[str, list[bool]] = {pid: [] for pid in pages}
    for r in rows:
        hit = corpus_reaches(r)
        plus_answers = [best_new(r, k, t) if hit else r["eg"] for k in keys]
        alone_answers = [alone(k)(r, t) for k in keys]
        answers[r["page_id"]].append(plus_answers + alone_answers)
        reached[r["page_id"]].append(hit)
    index = target.lookup.index
    ids = {c for per in answers.values() for a in per for c in a if c != NIL}
    info["encoders fingerprint"] = fingerprint(s, es.models, commits)
    info["the corpus run settings"] = C.fingerprint(cfg)
    info["alone threshold"] = str(ALONE_THRESHOLD)
    return CorpusEncoders([d for d in docs if d["doc_id"] in pages], answers, reached,
                          {c: index.preferred_name(c) or "" for c in ids}, info, es.models,
                          problems)


def write_corpus_encoders(cfg: Any, result: CorpusEncoders) -> Path:
    """``corpus_encoders.jsonl``: per document, per stored mention of the
    corpus run in its order, the four new answers and whether the mention reached
    the new group -- ids only."""
    path = corpus_out(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for d in result.docs:
            fh.write(json.dumps({"doc_id": d["doc_id"], "folder": d["folder"],
                                 "settings": result.info["the corpus run settings"],
                                 "encoders": result.info["encoders fingerprint"],
                                 "alone threshold": ALONE_THRESHOLD,
                                 "answers": result.answers[d["doc_id"]],
                                 "reached": result.reached[d["doc_id"]]}) + "\n")
    return path


def stored_corpus_encoders(cfg: Any, target: Target | None = None) -> CorpusEncoders:
    """A finished corpus run read back, no model. Refused when the corpus run
    ran again since (another number of mentions in a document), or when the
    encoders alone answered with another threshold."""
    from . import link_corpus as C

    path = corpus_out(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found: run the corpus-encoders step first")
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    docs = {d["doc_id"]: d for d in C.load_corpus_links(cfg)}
    for line in lines:
        d = docs.get(line["doc_id"])
        if d is None or len(d["mentions"]) != len(line["answers"]):
            raise L.NotFrozen(f"{path.name} does not match the corpus run: it ran again since")
        if line.get("alone threshold") != ALONE_THRESHOLD:
            raise L.NotFrozen(f"{path.name} was run with the encoders alone at another threshold "
                              f"than {ALONE_THRESHOLD}: run the corpus-encoders step again")
    target = target or load_ontology(cfg)
    index = target.lookup.index
    ids = {c for line in lines for a in line["answers"] for c in a if c != NIL}
    es = E.settings_from(cfg)
    return CorpusEncoders([docs[x["doc_id"]] for x in lines],
                          {x["doc_id"]: x["answers"] for x in lines},
                          {x["doc_id"]: x["reached"] for x in lines},
                          {c: index.preferred_name(c) or "" for c in ids},
                          {"encoders fingerprint": lines[0]["encoders"] if lines else "",
                           "the corpus run settings": lines[0]["settings"] if lines else "",
                           "alone threshold": str(ALONE_THRESHOLD), "read back": path.name},
                          es.models, [])


def corpus_report_lines(result: CorpusEncoders) -> list[str]:
    """The eight approaches over the whole corpus, as the thesis's corpus
    tables give the first four: the share answered NIL per folder, the share
    linked and the distinct concepts per type, the concepts per chunk, how
    many mentions reach the new group, and how often each new approach
    agrees with enhanced GLinker. Counts and shares only."""
    from . import link_corpus as C

    short = [short_name(m) for m in result.models]
    names = (["simple dictionary", "simple GLinker", "enhanced dictionary", "enhanced GLinker"]
             + [f"enhanced GLinker + {x}" for x in short] + [f"simple {x}" for x in short])
    #: per mention: type, page, and the eight answers
    rows: list[tuple[str, str, int, str, list[str]]] = []
    for d in result.docs:
        for m, new in zip(d["mentions"], result.answers[d["doc_id"]]):
            rows.append((d["folder"], d["doc_id"], m[0], m[3], list(m[4:8]) + list(new)))
    n_reached = sum(sum(v) for v in result.reached.values())
    lines = [f"documents {len(result.docs):,}   mentions {len(rows):,}   "
             f"the corpus run settings {result.info.get('the corpus run settings', '')}   "
             f"encoders {result.info.get('encoders fingerprint', '')}",
             "  the four new approaches read the corpus run back: enhanced GLinker with an "
             "encoder keeps enhanced GLinker's answer unless its cascade was empty; an encoder "
             f"alone answers with its nearest concept, NIL below a cosine of {ALONE_THRESHOLD} "
             "",
             f"  mentions that reach the new group: {n_reached:,} ({C._pct(n_reached, len(rows)).strip()})"]
    lines += [f"  {k}: {v}" for k, v in result.info.items()
              if k not in ("encoders fingerprint", "the corpus run settings")]
    lines += [f"  PROBLEM: {p}" for p in result.problems]
    folders = sorted({r[0] for r in rows})
    types = sorted({r[3] for r in rows})
    by_folder = {f: [r for r in rows if r[0] == f] for f in folders}
    by_type = {t: [r for r in rows if r[3] == t] for t in types}
    per_page: dict[tuple[str, int], list] = {}
    for r in rows:
        per_page.setdefault((r[1], r[2]), []).append(r)
    n_pages = sum(len(d["pages"]) for d in result.docs)
    w = 26

    def table(title: str, cols: list[str], cell) -> list[str]:
        out = ["", title, f"  {'approach':<{w}}" + "".join(f"{c[:19]:>20}" for c in cols)]
        for i, name in enumerate(names):
            out.append(f"  {name:<{w}}" + "".join(f"{cell(i, c):>20}" for c in cols))
        return out

    lines += ["", "folders: " + ", ".join(
        f"{f} {len({r[1] for r in by_folder[f]}):,} documents, {len(by_folder[f]):,} mentions"
        for f in folders),
        "types: " + ", ".join(f"{t} {len(by_type[t]):,} mentions" for t in types)]
    lines += table("answered NIL, per folder:", folders,
                   lambda i, f: C._pct(sum(r[4][i] == NIL for r in by_folder[f]), len(by_folder[f])))
    lines += table("linked to a concept, per type:", types,
                   lambda i, t: C._pct(sum(r[4][i] != NIL for r in by_type[t]), len(by_type[t])))
    lines += table("distinct concepts, per type:", types,
                   lambda i, t: f"{len({r[4][i] for r in by_type[t]} - {NIL}):,}")
    lines += table(f"per chunk ({n_pages:,} chunks): concepts on average; agreement with enhanced "
                   "GLinker per mention:", ["concepts/chunk", "agrees w. EG"],
                   lambda i, c: (f"{sum(len({(r[3], r[4][i]) for r in rs if r[4][i] != NIL}) for rs in per_page.values()) / max(n_pages, 1):.1f}"
                                 if c == "concepts/chunk"
                                 else C._pct(sum(r[4][i] == r[4][3] for r in rows), len(rows))))
    return lines
