"""How the linked concepts are represented for retrieval (RQ3).

Condition E of the retrieval experiment puts enhanced GLinker's concepts as
NCIt codes on the chunks and on the question, once per mention, and ranks
with BM25. Each variant here changes one thing about E and keeps everything
else -- the same questions, both wordings, the same BM25 settings, the chunk
length in text words, the same measures:

    K3, K5  candidates per mention: enhanced GLinker's answer, then the
            mention's other stored candidates by score, up to 3 or 5; only
            for mentions it links; the same k on chunk and question
    DOC     the document: each chunk carries the codes of its whole document
    QN      the question side only: the question expanded with all NCIt
            names of its concepts; the chunks are text only
    CN      the chunk side only: the NCIt preferred names of a chunk's
            concepts written into it; the question is text only
    R       concepts removed: E without the concepts listed in
            ``retrieval.rq3_removed`` (the 17 generic concepts of the thesis)

R runs only when ``retrieval.rq3_removed`` is set.

Nothing is linked again. The questions, their links and the source chunks
are those of the retrieval run of the same split, read back; the chunk side
is the corpus run's stored answers and candidates. E is ranked again here
and must equal the stored run, which checks that the variants start from it.

The test questions run once for RQ3, apart from RQ2's run: ``final=True``,
refused when ``test_rq3_ranks.jsonl`` exists.

Outputs and the report hold question ids, chunk ids, ranks, scores and NCIt
ids -- no text.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import gold as G
from . import retrieval as R

#: The answer the variants start from: condition E's.
ANSWER = "enhanced_glinker"

#: Where a question mention's answer and candidates stand (``QuestionLinker``).
_Q_ANSWER_AT = 3 + list(R.ANSWERS).index(ANSWER)


@dataclass(frozen=True)
class Variant:
    """One representation. ``key`` and ``name`` as a retrieval condition has
    them, so the tables and differences of the retrieval report read it alike."""
    key: str
    name: str
    #: what changes, in one line, for the report
    what: str
    retriever: str = "bm25"


D = Variant(R.ENHANCED_GLINKER, "enhanced GLinker (as in RQ2)", "codes on chunk and question, the best "
            "candidate per mention, per chunk")
VARIANTS = (
    Variant("K3", "best 3 candidates per mention", "the answer, then the other stored "
            "candidates by score, up to 3, on chunk and question"),
    Variant("K5", "best 5 candidates per mention", "the same, up to 5"),
    Variant("DOC", "the document's codes", "each chunk carries the codes of its whole document"),
    Variant("QN", "the question side only", "the question expanded with all NCIt names of its "
            "concepts; the chunks text only"),
    Variant("CN", "the chunk side only", "the NCIt preferred names of a chunk's concepts written "
            "into it; the question text only"),
    Variant("R", "listed concepts removed", f"{R.ENHANCED_GLINKER} without the concepts of retrieval.rq3_removed"),
)

def removed(cfg: Any) -> tuple[str, ...]:
    """The concepts variant R removes, sorted; empty while the list is open."""
    return tuple(sorted(str(c) for c in (cfg.get("retrieval", "rq3_removed") or [])))


def variants_run(cfg: Any) -> tuple[Variant, ...]:
    """E first, then every variant -- R only when its list is given."""
    return tuple([D] + [v for v in VARIANTS if v.key != "R" or removed(cfg)])


def fingerprint(cfg: Any) -> str:
    """Everything that changes an RQ3 rank: the retrieval settings, the
    variants and the concepts removed."""
    s = R.settings_from(cfg)
    payload = json.dumps(["rq3", s.fingerprint(), [v.__dict__ for v in variants_run(cfg)],
                          removed(cfg), R.TOKEN_RULE])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------
# the two sides of each variant
# --------------------------------------------------------------------------


def codes(c: Counter) -> Counter:
    return R.code_words(c)


def question_ranked(links: R.QuestionLinks) -> list[list[str]]:
    """Per question mention the proposed approach links: its answer, then the
    other stored candidates by score."""
    out = []
    for m in links.mentions:
        r = R.ranked_concepts(m[_Q_ANSWER_AT], m[-1])
        if r:
            out.append(r)
    return out


def top_k(ranked: list[list[str]], k: int) -> Counter:
    return Counter(R.code_token(c) for r in ranked for c in r[:k])


class Names:
    """NCIt's words for a concept: the preferred name, and all its names."""

    def __init__(self, index: Any) -> None:
        self.index = index
        self._all: dict[str, list[str]] = {}

    def preferred(self, concept: str) -> list[str]:
        return R.words_of(self.index.preferred_name(concept) or "")

    def every(self, concept: str) -> list[str]:
        """The words of all NCIt names of the concept, each name once (names
        alike but for case and punctuation count once)."""
        if concept not in self._all:
            seen, words = set(), []
            pref = self.index.preferred_name(concept) or ""
            for n in [pref] + [x for x in self.index.names(concept) if x != pref]:
                key = R._norm(n)
                if n and key not in seen:
                    seen.add(key)
                    words += R.words_of(n)
            self._all[concept] = words
        return self._all[concept]


def per_mention(c: Counter, words: Callable[[str], list[str]]) -> Counter:
    """The words for each concept, once per mention of it."""
    out: Counter = Counter()
    for concept, n in c.items():
        for w in words(concept):
            out[w] += n
    return out


def _without(c: Counter, gone: frozenset[str]) -> Counter:
    return Counter({k: n for k, n in c.items() if k not in gone})


def chunk_side(v: Variant, chunk: R.Chunk, doc_codes: dict[str, Counter], names: Names,
               gone: dict[str, frozenset[str]]) -> Counter:
    """What the variant adds to a chunk's words. ``gone``: variant key -> the
    concepts it removes."""
    mine = chunk.codes[ANSWER]
    if v.key == D.key:
        return codes(mine)
    if v.key in ("K3", "K5"):
        return top_k(chunk.ranked, int(v.key[1]))
    if v.key == "DOC":
        return codes(doc_codes[chunk.doc_id])
    if v.key == "QN":
        return Counter()
    if v.key == "CN":
        return per_mention(mine, names.preferred)
    if v.key in gone:
        return codes(_without(mine, gone[v.key]))
    raise ValueError(v.key)


def question_side(v: Variant, links: R.QuestionLinks, names: Names,
                  gone: dict[str, frozenset[str]]) -> list[str]:
    """What the variant adds to a question's words."""
    mine = links.codes[ANSWER]
    if v.key in (D.key, "DOC"):
        return list(codes(mine).elements())
    if v.key in ("K3", "K5"):
        return list(top_k(question_ranked(links), int(v.key[1])).elements())
    if v.key == "QN":
        return list(per_mention(mine, names.every).elements())
    if v.key == "CN":
        return []
    if v.key in gone:
        return list(codes(_without(mine, gone[v.key])).elements())
    raise ValueError(v.key)


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------


class RepresentationTestDone(RuntimeError):
    """The test questions have been run for RQ3 (once, apart from RQ2)."""


def run_representation(cfg: Any, split: str = "dev", final: bool = False, target: Any = None,
                       corpus: R.Corpus | None = None, progress: bool = True) -> R.RetrievalResult:
    """Rank the corpus for every question of ``split`` under E and every
    variant, both wordings, from the retrieval-step run of the split read back.
    The test split needs ``final=True`` and runs once."""
    t0 = time.monotonic()
    out_dir = R.retrieval_dir(cfg)
    if split == "test":
        if not final:
            raise RepresentationTestDone("the test questions run once for RQ3, at the end: final=True")
        if (out_dir / "test_rq3_ranks.jsonl").exists():
            raise RepresentationTestDone("the test questions have been run for RQ3 already "
                                         "(outputs/retrieval/test_rq3_ranks.jsonl): once only")
    target = target or G.load_ontology(cfg)
    base = R.stored_result(cfg, split, final=final, target=target, corpus=corpus)
    s = base.settings
    chunks = base.corpus.chunks
    index_of = {c.id: i for i, c in enumerate(chunks)}
    names = Names(target.lookup.index)
    gone = {"R": frozenset(removed(cfg))} if removed(cfg) else {}
    doc_codes: dict[str, Counter] = defaultdict(Counter)
    for c in chunks:
        doc_codes[c.doc_id].update(c.codes[ANSWER])
    words = [Counter(R.words_of(c.text)) for c in chunks]
    lengths = [sum(w.values()) for w in words]
    problems = list(base.problems)
    off = sum(1 for c in chunks if Counter(r[0] for r in c.ranked) != c.codes[ANSWER])
    if off:
        problems.append(f"{off} chunks whose stored candidates do not give their codes: "
                        "the corpus run and the chunks disagree")

    ranks, tops = {}, {}
    variants = variants_run(cfg)
    for v in variants:
        bags = []
        for c, w in zip(chunks, words):
            bag = Counter(w)
            bag.update(chunk_side(v, c, doc_codes, names, gone))
            bags.append(bag)
        bm = R.BM25(bags, s.k1, s.b, lengths)
        for q in base.questions:
            targets = [index_of[c] for c in base.relevant[q.id]]
            for wd in R.WORDINGS:
                query = R.words_of(q.text[wd]) + question_side(v, base.links[(q.id, wd)], names, gone)
                sc = bm.scores(query)
                ranks[(q.id, wd, v.key)] = min(R.rank_of(sc, t) for t in targets)
                tops[(q.id, wd, v.key)] = [(chunks[i].id, round(x, 4))
                                           for i, x in R.top(sc, R.TOP_LISTED, len(chunks))]
        if progress:
            print(f"  representation: {v.key} ({time.monotonic() - t0:.0f}s)", file=sys.stderr,
                  flush=True)
    stored_d = {k: r for k, r in base.ranks.items() if k[2] == D.key}
    if stored_d and any(ranks[k] != r for k, r in stored_d.items()):
        problems.append(f"{D.key} ranked here differs from the stored retrieval-step run: the variants "
                        f"do not start from RQ2's {D.key}")
    info = {"from": base.info.get("read back", ""), "rq3 fingerprint": fingerprint(cfg),
            "removed concepts": ", ".join(f"{k} {len(v)}" for k, v in gone.items())
            or "none set: R not run"}
    result = R.RetrievalResult(split, s, base.corpus, base.questions, base.sources, base.relevant,
                               base.links, ranks, tops, time.monotonic() - t0, info, problems,
                               base.names, variants)
    write_outputs(cfg, result)
    return result


def write_outputs(cfg: Any, result: R.RetrievalResult) -> list[Path]:
    """``<split>_rq3_ranks.jsonl`` (per question the ranks and top chunks of
    E and every variant, both wordings) and ``<split>_rq3_run.json``."""
    out_dir = R.retrieval_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(cfg)
    keys = [v.key for v in result.conditions]
    path = out_dir / f"{result.split}_rq3_ranks.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for q in result.questions:
            fh.write(json.dumps({
                "id": q.id, "source": result.sources[q.id], "settings": fp,
                "ranks": {w: {k: result.ranks[(q.id, w, k)] for k in keys} for w in R.WORDINGS},
                "top": {w: {k: result.tops[(q.id, w, k)] for k in keys} for w in R.WORDINGS}})
                     + "\n")
    run = out_dir / f"{result.split}_rq3_run.json"
    run.write_text(json.dumps({"settings": fp, "seconds": result.seconds, "info": result.info,
                               "problems": result.problems}, indent=1),
                   encoding="utf-8", newline="\n")
    return [path, run]


def stored_representation(cfg: Any, split: str = "dev", final: bool = False, target: Any = None,
                          corpus: R.Corpus | None = None) -> R.RetrievalResult:
    """The last RQ3 run of a split read back from its files -- nothing ranked
    again, as for the retrieval step. The test split needs ``final=True``."""
    if split == "test" and not final:
        raise RepresentationTestDone("reading the RQ3 test run back is part of the final "
                                     "analysis: final=True")
    out_dir = R.retrieval_dir(cfg)
    path = out_dir / f"{split}_rq3_ranks.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found: run the representation step with "
                                f"--split {split} first")
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    made = {r.get("settings") for r in rows}
    if made != {fingerprint(cfg)}:
        raise ValueError(f"the stored RQ3 ranks were made with the settings {sorted(map(str, made))}, "
                         f"not the ones in force ({fingerprint(cfg)})")
    base = R.stored_result(cfg, split, final=final, target=target, corpus=corpus)
    by_key = {v.key: v for v in variants_run(cfg)}
    ran = list(rows[0]["ranks"]["1"]) if rows else []
    ranks, tops = {}, {}
    for r in rows:
        for w in R.WORDINGS:
            for k in ran:
                ranks[(r["id"], w, k)] = r["ranks"][w][k]
                tops[(r["id"], w, k)] = [(cid, x) for cid, x in r["top"][w][k]]
    run_path = out_dir / f"{split}_rq3_run.json"
    run = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else {}
    info = {**run.get("info", {}), "read back": f"{path.name}, nothing ranked again"}
    return R.RetrievalResult(split, base.settings, base.corpus, base.questions, base.sources,
                             base.relevant, base.links, ranks, tops, float(run.get("seconds", 0.0)),
                             info, list(run.get("problems", [])), base.names,
                             tuple(by_key[k] for k in ran))


# --------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------


def report_lines(result: R.RetrievalResult) -> list[str]:
    s = result.settings
    ids = [q.id for q in result.questions]
    out = [f"representation (RQ3), {result.split} questions: {len(ids)}, over "
           f"{len(result.corpus.chunks):,} chunks ({result.seconds / 60:.1f} min)",
           f"  BM25 k1 {s.k1}, b {s.b}; chunk length in text words; the retrieval step settings "
           f"{s.fingerprint()}",
           f"  each variant changes one thing about {D.key}:"]
    out += [f"    {v.key:<4}{v.name:<36}{v.what}" for v in result.conditions]
    for p in result.problems:
        out.append(f"  PROBLEM {p}")
    pairs = [(v.key, D.key, v.what) for v in result.conditions if v.key != D.key]
    for w, title in (("1", "wording 1 (as written)"), ("2", "wording 2 (NCIt names swapped)")):
        out += ["", f"  == {title} =="] + R.condition_table(result, w, ids)
        out += [f"  each variant against {D.key} (95% intervals: source chunks resampled {s.bootstrap} "
                "times, with their questions; paired):"]
        out += R.difference_lines(result, ids, w, w, pairs)
        out += R.type_lines(result, w)
    return out
