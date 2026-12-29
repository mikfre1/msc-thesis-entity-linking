"""Exploratory analysis of the gold chunks and the linked corpus.

Not only totals, but which entities occur, how often, how they are counted,
and how they sit in NCIt -- for the gold chunks and for the whole linked
corpus. A *chunk* is the unit of about 500 words the code calls a page.

**Four ways of counting**, named the same everywhere:

- *mentions*: every occurrence of a name in the text;
- *concepts per chunk*: each concept once per chunk -- what the evaluation
  counts;
- *document frequency*: on how many chunks a concept occurs;
- *distinct concepts*: how many different concepts there are at all.

Three parts:

1. **The gold chunks**: mentions and concepts per chunk by folder and type,
   the most frequent concepts, the long tail, NIL, how many different
   spellings one concept has, abbreviations, the concepts' place in NCIt, and
   which recognizer label each gold mention received.
2. **The recognizer's labels**: how many mentions each of the 13 labels got,
   and which type it maps to.
3. **The linked corpus**: the same measures at scale for the baseline
   (simple dictionary) and enhanced GLinker: concepts per chunk, document
   frequency and its long tail, the most frequent concepts, spellings per
   concept, names linked to several concepts, agreement, languages.

Output: ``outputs/explore/*.csv`` -- counts, ids and NCIt names -- and the
report lines. The report and the CSVs never hold the documents' words.
"""

from __future__ import annotations

import csv
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import gold as G
from . import link as L
from . import link_corpus as C
from .coverage import load_block_languages, load_records_by_id
from .ner import load_ner
from .ontology import kb_normalize, split_abbreviation

#: The two answers the corpus part compares: the baseline and enhanced GLinker.
CORPUS_ANSWERS = (("simple_dictionary", L.SIMPLE_DICTIONARY), ("enhanced_glinker", L.ENHANCED_GLINKER))

#: A concept on more than this share of the corpus chunks is listed as frequent.
FREQUENT_SHARE = 0.02

_ACRONYM = re.compile(r"[A-Z0-9][A-Z0-9\-]{1,9}")


def explore_dir(cfg: Any) -> Path:
    return Path(cfg.work_root) / "outputs" / "explore"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def _dist(values: Sequence[float]) -> str:
    """min / median / mean / max, for a line of the report."""
    if not values:
        return "-"
    return (f"min {min(values):g}, median {statistics.median(values):g}, "
            f"mean {statistics.mean(values):.1f}, max {max(values):g}")


def surface_form(surface: str) -> str:
    """How a name is written: a genus abbreviation (*S. aureus*), an acronym
    (*MRSA*, *PCR*), or a full name."""
    s = " ".join(surface.split())
    if split_abbreviation(s):
        return "genus abbreviation"
    if _ACRONYM.fullmatch(s) and any(ch.isalpha() for ch in s):
        return "acronym"
    return "full name"


def parents_of(index: Any) -> dict[str, list[str]]:
    """Every concept's direct parents in NCIt (the flat file lists children's
    parents; the index keeps them the other way round)."""
    out: dict[str, list[str]] = defaultdict(list)
    for parent, kids in getattr(index, "children", {}).items():
        for k in kids:
            out[k].append(parent)
    return out


def category(concept: str, etype: str, target: G.Target, parents: dict[str, list[str]]) -> str:
    """Where a concept sits in NCIt, one level up: for a microorganism its
    semantic type (Bacterium, Fungus, Virus ...), otherwise its first direct
    parent inside the type's NCIt branch (an antibiotic's class, a
    procedure's kind), else its first parent at all."""
    index = target.lookup.index
    if concept == G.NIL:
        return "NIL"
    if etype == L.ORGANISM:
        return index.kind(concept)
    members = target.fits.get(etype)
    ps = parents.get(concept, [])
    inside = [p for p in ps if members is None or p in members]
    p = (inside or ps or [""])[0]
    return (index.preferred_name(p) or p) if p else "(no parent)"


def genus(concept: str, target: G.Target) -> str:
    name = target.lookup.index.preferred_name(concept) or ""
    return name.split()[0] if name else ""


# --------------------------------------------------------------------------
# 1. the gold chunks
# --------------------------------------------------------------------------


def gold_part(cfg: Any, target: G.Target, out: Path) -> tuple[list[str], list[Path]]:
    index = target.lookup.index
    parents = parents_of(index)
    words = {p.page_id: p.words for p in G.read_pages(cfg)}
    chunks, missing = [], []
    for split in G.SPLITS:
        try:
            chunks += [(split, p) for p in L.gold_pages(cfg, split, with_recognized=False)]
        except FileNotFoundError:
            missing.append(split)
    lines = ["== THE GOLD CHUNKS (chunks of about 500 words, annotated by hand) ==",
             "counting: mentions = every occurrence; concepts per chunk = each concept once "
             "per chunk (what the evaluation counts); chunks = document frequency"]
    if missing:
        lines.append(f"  no gold set for {', '.join(missing)}: run the gold files with that split")
    files = []

    # per split and folder
    lines.append(f"  {'split':<6}{'folder':<20}{'chunks':>7}{'words':>8}{'mentions':>9}"
                 f"{'micro':>7}{'anti':>6}{'proc':>6}{'NIL':>5}{'concepts on chunks':>19}"
                 f"{'distinct':>9}{'chunks with a mention':>22}")
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for split, p in chunks:
        groups[(split, p.folder)].append(p)
        groups[("all", p.folder)].append(p)
        groups[("all", "(all)")].append(p)
    for (split, folder), ps in sorted(groups.items(), key=lambda kv: (kv[0][0] != "all", kv[0])):
        ms = [m for p in ps for m in p.gold]
        by_type = Counter(m["type"] for m in ms)
        pairs = {(p.page_id, m["type"], m["concept_id"]) for p in ps for m in p.gold
                 if m["concept_id"] != G.NIL}
        distinct = {(t, c) for _pid, t, c in pairs}
        lines.append(f"  {split:<6}{folder:<20}{len(ps):>7}{sum(words.get(p.page_id, 0) for p in ps):>8,}"
                     f"{len(ms):>9}{by_type[L.ORGANISM]:>7}{by_type['antibiotic']:>6}"
                     f"{by_type['procedure']:>6}{sum(m['concept_id'] == G.NIL for m in ms):>5}"
                     f"{len(pairs):>19}{len(distinct):>9}{sum(1 for p in ps if p.gold):>22}")

    # per chunk, for the distributions (and a CSV for the figures)
    rows = []
    for split, p in chunks:
        ms = p.gold
        by_type = Counter(m["type"] for m in ms)
        concepts = {(m["type"], m["concept_id"]) for m in ms if m["concept_id"] != G.NIL}
        rows.append([p.page_id, split, p.folder, p.language, words.get(p.page_id, 0), len(ms),
                     by_type[L.ORGANISM], by_type["antibiotic"], by_type["procedure"],
                     sum(m["concept_id"] == G.NIL for m in ms), len(concepts)])
    files.append(_write_csv(out / "gold_chunks.csv",
                            ["chunk", "split", "folder", "language", "words", "mentions",
                             "microorganism", "antibiotic", "procedure", "nil", "concepts"], rows))
    lines.append("  per chunk, by folder: mentions | concepts (once per chunk)")
    for folder in sorted({r[2] for r in rows}):
        sub = [r for r in rows if r[2] == folder]
        lines.append(f"    {folder:<20} mentions: {_dist([r[5] for r in sub])} | "
                     f"concepts: {_dist([r[10] for r in sub])}")
    langs = Counter(r[3] for r in rows)
    lines.append("  chunks by language: " + ", ".join(f"{k} {v}" for k, v in langs.most_common()))

    # the concepts: mentions, chunks, spellings, how written, where in NCIt
    stats: dict[tuple[str, str], dict[str, Any]] = {}
    forms_by_type: dict[str, Counter] = defaultdict(Counter)
    for _split, p in chunks:
        for m in p.gold:
            surface = p.text[m["start"]:m["end"]]
            forms_by_type[m["type"]][surface_form(surface)] += 1
            if m["concept_id"] == G.NIL:
                continue
            st = stats.setdefault((m["type"], m["concept_id"]),
                                  {"mentions": 0, "chunks": set(), "spellings": Counter()})
            st["mentions"] += 1
            st["chunks"].add(p.page_id)
            st["spellings"][kb_normalize(surface)] += 1
    crow = []
    for (t, c), st in stats.items():
        crow.append([c, index.preferred_name(c) or "", t, index.kind(c), category(c, t, target, parents),
                     st["mentions"], len(st["chunks"]), len(st["spellings"])])
    crow.sort(key=lambda r: (-r[6], -r[5], r[0]))
    files.append(_write_csv(out / "gold_concepts.csv",
                            ["concept", "name", "type", "kind", "category", "mentions", "chunks",
                             "spellings"], crow))
    lines.append(f"  distinct concepts: {len(crow)} (" + ", ".join(
        f"{t} {sum(1 for r in crow if r[2] == t)}" for t in G.TYPES) + ")")
    once = [r for r in crow if r[6] == 1]
    lines.append(f"  long tail: {len(once)} of {len(crow)} concepts occur on one chunk only; they "
                 f"hold {sum(r[5] for r in once)} of {sum(r[5] for r in crow)} mentions with a concept")
    for t in G.TYPES:
        top = [r for r in crow if r[2] == t][:10]
        lines.append(f"  most frequent {t} concepts (chunks, mentions, spellings):")
        lines += [f"    {r[0]:<9} {r[1][:46]:<46}{r[6]:>4}{r[5]:>5}{r[7]:>4}" for r in top]
    spell = Counter(min(r[7], 4) for r in crow)
    lines.append("  spellings per concept: " + ", ".join(
        f"{'4 or more' if k == 4 else k}: {spell[k]}" for k in sorted(spell)) + " concepts")
    lines.append("  how the mentions are written (genus abbreviation / acronym / full name):")
    for t in G.TYPES:
        f = forms_by_type[t]
        lines.append(f"    {t:<15}" + "  ".join(f"{k} {f[k]}" for k in
                                                ("genus abbreviation", "acronym", "full name")))
    lines.append("  where the gold concepts sit in NCIt (distinct concepts, mentions):")
    for t in G.TYPES:
        cat = defaultdict(lambda: [0, 0])
        for r in crow:
            if r[2] == t:
                cat[r[4]][0] += 1
                cat[r[4]][1] += r[5]
        lines.append(f"    {t}:")
        lines += [f"      {k[:50]:<50}{v[0]:>5}{v[1]:>6}"
                  for k, v in sorted(cat.items(), key=lambda kv: (-kv[1][1], kv[0]))[:10]]

    # which recognizer label each gold mention received (the recognizer, every score kept)
    lines += _gold_labels(cfg, chunks, out, files)
    return lines, files


def _gold_labels(cfg: Any, chunks: Sequence[tuple[str, L.PageInput]], out: Path,
                 files: list[Path]) -> list[str]:
    wanted = {p.doc_id for _s, p in chunks}
    ner = {d["doc_id"]: d["mentions"] for d in load_ner(cfg) if d["doc_id"] in wanted}
    labels = list(cfg.get("ner", "labels"))
    table: dict[str, Counter] = defaultdict(Counter)
    for _s, p in chunks:
        spans = ner.get(p.doc_id, [])
        for m in p.gold:
            exact = [s for s in spans if s[1] == m["start"] and s[2] == m["end"]]
            over = [s for s in spans if s[1] < m["end"] and s[2] > m["start"]]
            hit = max(exact or over, key=lambda s: s[4], default=None)
            table[m["type"]][(hit[3] if hit else "(not found)") + ("" if exact or not hit else " ~")] += 1
    cols = labels + ["(not found)"]
    rows = []
    for t in G.TYPES:
        rows.append([t] + [table[t][c] for c in cols] + [sum(v for k, v in table[t].items() if k.endswith(" ~"))])
    files.append(_write_csv(out / "gold_labels.csv", ["gold type"] + cols + ["overlapping only"], rows))
    lines = ["  which recognizer label the gold mentions received (exact span; '~' = an "
             "overlapping span only):"]
    for t in G.TYPES:
        lines.append(f"    {t:<15}" + ", ".join(f"{k} {v}" for k, v in table[t].most_common()))
    return lines


# --------------------------------------------------------------------------
# 2. the recognizer's labels
# --------------------------------------------------------------------------


def labels_part(cfg: Any, out: Path) -> tuple[list[str], list[Path]]:
    types = cfg.get("ner", "types")
    floor = L.settings_from(cfg).ner_floor
    count, kept, score = Counter(), Counter(), defaultdict(float)
    for d in load_ner(cfg):
        for _b, _a, _z, label, sc in d["mentions"]:
            count[label] += 1
            score[label] += float(sc)
            kept[label] += float(sc) >= floor
    rows = [[lab, types.get(lab, "competitor"), count[lab], kept[lab],
             round(score[lab] / count[lab], 3) if count[lab] else 0]
            for lab in cfg.get("ner", "labels")]
    path = _write_csv(out / "ner_labels.csv",
                      ["label", "type", "mentions", f"mentions from {floor}", "mean score"], rows)
    lines = ["== THE RECOGNIZER'S 13 LABELS (the recognizer, the whole collection) ==",
             f"  {'label':<22}{'maps to':<15}{'mentions':>10}{f'from {floor}':>12}{'mean score':>12}"]
    lines += [f"  {r[0]:<22}{r[1]:<15}{r[2]:>10,}{r[3]:>12,}{r[4]:>12.3f}" for r in rows]
    by_type = Counter()
    for r in rows:
        by_type[r[1]] += r[3]
    lines.append(f"  from {floor}, by type: " + ", ".join(f"{k} {v:,}" for k, v in by_type.most_common())
                 + " (competitor mentions are never linked)")
    return lines, [path]


# --------------------------------------------------------------------------
# 3. the linked corpus
# --------------------------------------------------------------------------


def corpus_part(cfg: Any, target: G.Target, out: Path) -> tuple[list[str], list[Path]]:
    docs = C.load_corpus_links(cfg)
    if not docs:
        return ["== THE LINKED CORPUS ==", "  no corpus run output: run the link-corpus step first"], []
    first = next((d["pages"][0] for d in docs if d["pages"]), None)
    if first is None or not all(approach in first for approach, _n in CORPUS_ANSWERS):
        return ["== THE LINKED CORPUS ==",
                "  the corpus run output does not hold the four approaches: run the "
                "link-corpus step again"], []
    index = target.lookup.index
    parents = parents_of(index)
    records = load_records_by_id(cfg)
    langs = load_block_languages(cfg)
    gs = G.settings_from(cfg)
    col = {approach: 4 + i for i, approach in enumerate(C.ANSWER_KEYS)}
    lines = ["== THE LINKED CORPUS (the corpus run, every chunk of every main document) ==",
             "counting as for the gold chunks; the baseline = simple dictionary"]
    files = []

    # per chunk
    chunk_rows = []
    df: dict[str, Counter] = {approach: Counter() for approach, _n in CORPUS_ANSWERS}
    mentions_of: dict[str, Counter] = {approach: Counter() for approach, _n in CORPUS_ANSWERS}
    spell: dict[tuple[str, str], Counter] = defaultdict(Counter)       # system concept -> spellings
    concepts_of_surface: dict[str, Counter] = defaultdict(Counter)    # spelling -> system concepts
    agree = Counter()
    for d in docs:
        rec = records.get(d["doc_id"])
        if rec is None:
            continue
        pages = G.pages_of(rec, gs)
        labels = langs.get(d["doc_id"], {})
        for entry in d["pages"]:
            k = entry["page"]
            lang = G.page_language(pages[k], rec, labels) if k < len(pages) else "unlabelled"
            row = [d["folder"], lang, entry["words"], entry["mentions"]]
            for approach, _n in CORPUS_ANSWERS:
                cs = entry[approach]["concepts"]
                row.append(sum(len(v) for v in cs.values()))
                for t, by in cs.items():
                    for c, n in by.items():
                        df[approach][(t, c)] += 1
                        mentions_of[approach][(t, c)] += n
            chunk_rows.append(row)
        for m in d["mentions"]:
            t, base, system = m[3], m[col["simple_dictionary"]], m[col["enhanced_glinker"]]
            agree[(t, base == system)] += 1
            if system != G.NIL:
                key = kb_normalize(rec.text[m[1]:m[2]])
                spell[(t, system)][key] += 1
                concepts_of_surface[key][(t, system)] += 1
    n_chunks = len(chunk_rows)
    files.append(_write_csv(out / "corpus_chunks.csv",
                            ["folder", "language", "words", "mentions"]
                            + [f"concepts {name}" for _a, name in CORPUS_ANSWERS], chunk_rows))

    lines.append(f"  {n_chunks:,} chunks; per chunk, by folder: mentions | concepts (baseline) | "
                 f"concepts (enhanced GLinker)")
    for folder in sorted({r[0] for r in chunk_rows}):
        sub = [r for r in chunk_rows if r[0] == folder]
        lines.append(f"    {folder:<20}{len(sub):>6} chunks  mentions: {_dist([r[3] for r in sub])}")
        lines.append(f"    {'':<26}baseline: {_dist([r[4] for r in sub])}")
        lines.append(f"    {'':<26}enh. GLinker:{_dist([r[5] for r in sub])}")
    by_lang = Counter(r[1] for r in chunk_rows)
    lines.append("  chunks by language: " + ", ".join(f"{k} {v:,}" for k, v in by_lang.most_common()))
    for approach, name in CORPUS_ANSWERS:
        no = sum(1 for r in chunk_rows if r[4 + [a for a, _n in CORPUS_ANSWERS].index(approach)] == 0)
        lines.append(f"  {name}: {len(df[approach]):,} distinct concepts ("
                     + ", ".join(f"{t} {sum(1 for (tt, _c) in df[approach] if tt == t):,}" for t in G.TYPES)
                     + f"); {no:,} chunks without any concept")
    lines.append("  agreement baseline / enhanced GLinker, by type: " + ", ".join(
        f"{t} {L._pct(agree[(t, True)], agree[(t, True)] + agree[(t, False)]).strip()}" for t in G.TYPES))

    # the concepts, with their document frequency
    crow = []
    for (t, c) in set(df["simple_dictionary"]) | set(df["enhanced_glinker"]):
        crow.append([c, index.preferred_name(c) or "", t, index.kind(c), category(c, t, target, parents),
                     df["enhanced_glinker"][(t, c)], mentions_of["enhanced_glinker"][(t, c)],
                     df["simple_dictionary"][(t, c)], mentions_of["simple_dictionary"][(t, c)],
                     len(spell.get((t, c), ()))])
    crow.sort(key=lambda r: (-r[5], -r[7], r[0]))
    files.append(_write_csv(out / "corpus_concepts.csv",
                            ["concept", "name", "type", "kind", "category", "chunks system",
                             "mentions system", "chunks baseline", "mentions baseline",
                             "spellings system"], crow))
    rank = []
    for approach, name in CORPUS_ANSWERS:
        for i, n in enumerate(sorted(df[approach].values(), reverse=True), 1):
            rank.append([name, i, n])
    files.append(_write_csv(out / "corpus_rank_frequency.csv", ["answer", "rank", "chunks"], rank))
    for approach, name in CORPUS_ANSWERS:
        values = sorted(df[approach].values(), reverse=True)
        total = sum(mentions_of[approach].values())
        top10 = sum(mentions_of[approach][k] for k, _v in df[approach].most_common(10))
        lines.append(f"  {name}: document frequency {_dist(values)}; concepts on one chunk only "
                     f"{sum(1 for v in values if v == 1):,}; the 10 most frequent concepts hold "
                     f"{L._pct(top10, total).strip()} of the linked mentions")
    lines.append(f"  concepts on more than {100 * FREQUENT_SHARE:g}% of the chunks, enhanced GLinker "
                 f"(chunks; the baseline's in brackets):")
    lines += [f"    {r[0]:<9} {r[1][:44]:<44}{r[2][:5]:<6}{r[5]:>7,} ({r[7]:,})"
              for r in crow if r[5] > FREQUENT_SHARE * n_chunks]
    for t in G.TYPES:
        top = [r for r in crow if r[2] == t][:15]
        lines.append(f"  most frequent {t} concepts, enhanced GLinker (chunks, mentions, spellings; "
                     f"baseline chunks in brackets):")
        lines += [f"    {r[0]:<9} {r[1][:44]:<44}{r[5]:>7,}{r[6]:>8,}{r[9]:>5} ({r[7]:,})" for r in top]
    lines.append("  where enhanced GLinker's concepts sit in NCIt (distinct concepts, chunks):")
    for t in G.TYPES:
        cat = defaultdict(lambda: [0, 0])
        for r in crow:
            if r[2] == t and r[5]:
                cat[r[4]][0] += 1
                cat[r[4]][1] += r[5]
        lines.append(f"    {t}:")
        lines += [f"      {k[:50]:<50}{v[0]:>6,}{v[1]:>9,}"
                  for k, v in sorted(cat.items(), key=lambda kv: (-kv[1][1], kv[0]))[:10]]

    # spellings and ambiguity, enhanced GLinker
    per = Counter(min(len(v), 10) for v in spell.values())
    lines.append("  spellings per concept, enhanced GLinker: " + ", ".join(
        f"{'10 or more' if k == 10 else k}: {per[k]:,}" for k in sorted(per)) + " concepts")
    amb = {s: cs for s, cs in concepts_of_surface.items() if len(cs) > 1}
    n_amb = sum(sum(cs.values()) for cs in amb.values())
    n_all = sum(sum(cs.values()) for cs in concepts_of_surface.values())
    lines.append(f"  spellings enhanced GLinker links to more than one concept: {len(amb):,} of "
                 f"{len(concepts_of_surface):,}, with {L._pct(n_amb, n_all).strip()} of the linked "
                 f"mentions")
    return lines, files


# --------------------------------------------------------------------------
# the stage
# --------------------------------------------------------------------------


def run_explore(cfg: Any, target: G.Target | None = None) -> tuple[list[str], list[Path]]:
    """All three parts; (report lines, files written)."""
    target = target or G.load_ontology(cfg)
    out = explore_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    lines, files = [], []
    for part in (lambda: gold_part(cfg, target, out), lambda: labels_part(cfg, out),
                 lambda: corpus_part(cfg, target, out)):
        ls, fs = part()
        lines += ls + [""]
        files += fs
    return lines, files
