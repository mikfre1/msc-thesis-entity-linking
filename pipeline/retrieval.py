"""Retrieval over the linked corpus (RQ2): does linking help find the chunk
a question was written from?

Each question of the question file is the query; the chunks of the whole
corpus -- cut and linked by the corpus run (``link_corpus``) -- are ranked,
and what is measured is where the question's source chunk lands. The BM25
conditions differ only in the NCIt codes that are added, as extra words, to
the chunks and to the question:

    A  text only            no codes
    B  simple dictionary    its codes on the chunks and on the question
    C  simple GLinker       the same, its codes
    D  enhanced dictionary  the same, its codes
    E  enhanced GLinker     the same, its codes
    F  gold question        the chunks with enhanced GLinker's codes, the
                            question with the gold concepts it names: a
                            ceiling for the question side only

A code is added once per mention, so a chunk that names a concept three
times carries its code three times, exactly as its words count. The length
BM25 normalizes by is the chunk's text words alone, so that a chunk is not
marked down for holding many concepts. The question is recognized and linked
by the same recognizer and the same approaches as the corpus
(``QuestionLinker``).

Then an embedding model (BGE-M3, ``retrieval.dense``), for whether a model
that reads meaning already does what linking does:

    G  embeddings           chunk and question as text
    H  embeddings + names   the NCIt names of enhanced GLinker's concepts
                            appended to the chunk and to the question (codes
                            mean nothing to such a model)

The chunks' vectors are kept on disk, so the test run only encodes its
questions. Two biomedical encoders, S and L, are added in ``encoders``.

Two wordings: (1) as written; (2) every named entity swapped between its
standard name and its short form (``second_wording``), both in the question
file.

Relevant: the source chunk, and every other chunk that holds the question's
evidence word for word (a publication's abstract can be in the corpus
twice). Measured: recall@1, @5, @10 and MRR, the mean of 1/rank of the first
relevant chunk; paired differences with 95% intervals, resampling the source
chunks with all their questions, as the questions of one chunk are not
independent.

Splits as in RQ1: the development questions to build and check, the test
questions once (``final=True``; a second test run is refused).

Outputs and the report hold question ids, chunk ids (doc_id and chunk
number), ranks, scores and NCIt ids -- no text.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from . import gold as G
from . import link as L
from . import link_corpus as LC
from .coverage import abbreviation_pairs, load_records_by_id
from .ner import merge, windows

#: The answers retrieval uses: the corpus run's key -> the linker's name.
ANSWERS = {"simple_dictionary": L.SIMPLE_DICTIONARY,
           "simple_glinker": L.SIMPLE_GLINKER,
           "enhanced_dictionary": L.ENHANCED_DICTIONARY,
           "enhanced_glinker": L.ENHANCED_GLINKER}

#: The question side of condition GOLD_QUESTION: the gold concepts the question names.
GOLD = "gold"


@dataclass(frozen=True)
class Condition:
    key: str
    name: str
    #: the corpus run's answer whose codes the chunks carry; None: text only
    chunks: str | None
    #: the answer whose codes the question carries; GOLD: its gold concepts
    question: str | None
    #: "bm25" (the concepts as codes) or "dense" (the concepts as NCIt names)
    retriever: str = "bm25"


#: The letters of the conditions, each written here only.
TEXT = "A"
BASELINE = "B"
SIMPLE_GLINKER = "C"
ENHANCED_DICTIONARY = "D"
ENHANCED_GLINKER = "E"
GOLD_QUESTION = "F"
DENSE_TEXT = "G"
DENSE_NAMES = "H"


BM25_CONDITIONS = (
    Condition(TEXT, "text only", None, None),
    Condition(BASELINE, "+ simple dictionary", "simple_dictionary", "simple_dictionary"),
    Condition(SIMPLE_GLINKER, "+ simple GLinker", "simple_glinker", "simple_glinker"),
    Condition(ENHANCED_DICTIONARY, "+ enhanced dictionary", "enhanced_dictionary",
              "enhanced_dictionary"),
    Condition(ENHANCED_GLINKER, "+ enhanced GLinker", "enhanced_glinker", "enhanced_glinker"),
    Condition(GOLD_QUESTION, "+ enhanced GLinker, gold question", "enhanced_glinker", GOLD),
)
DENSE_CONDITIONS = (
    Condition(DENSE_TEXT, "embeddings, text only", None, None, "dense"),
    Condition(DENSE_NAMES, "embeddings + enhanced GLinker's names", "enhanced_glinker",
              "enhanced_glinker", "dense"),
)
CONDITIONS = BM25_CONDITIONS + DENSE_CONDITIONS

#: Width of the condition names in the report tables: the longest, so that a
#: row reads the same in every report that shows it.
NAME_WIDTH = max(len(c.name) for c in CONDITIONS) + 1

#: The differences reported with intervals: (later, earlier, what it measures).
#: The four steps between the simple and the enhanced approaches follow RQ1's
#: table of differences.
PAIRS = ((ENHANCED_GLINKER, TEXT, "enhanced GLinker's concepts against no linking"),
         (BASELINE, TEXT, "the baseline's concepts against no linking"),
         (ENHANCED_DICTIONARY, TEXT, "the enhanced dictionary's concepts against no linking"),
         (ENHANCED_GLINKER, BASELINE, "enhanced GLinker against the baseline"),
         (SIMPLE_GLINKER, BASELINE, "GLinker's model, simple candidates"),
         (ENHANCED_GLINKER, ENHANCED_DICTIONARY, "GLinker's model, enhanced candidates"),
         (ENHANCED_DICTIONARY, BASELINE, "the enhancements, dictionary"),
         (ENHANCED_GLINKER, SIMPLE_GLINKER, "the enhancements, GLinker"),
         (GOLD_QUESTION, ENHANCED_GLINKER, "a perfectly linked question"),
         (DENSE_TEXT, TEXT, "the embedding model against BM25"),
         (ENHANCED_GLINKER, DENSE_TEXT, "BM25 with enhanced GLinker's codes against the embedding model"),
         (DENSE_NAMES, DENSE_TEXT, "enhanced GLinker's names for the embedding model"))

#: recall@k is reported for these k.
KS = (1, 5, 10)

#: The two wordings of a question.
WORDINGS = ("1", "2")

#: Chunks listed per question in the output, best first.
TOP_LISTED = 10


def retrieval_dir(cfg: Any) -> Path:
    return Path(cfg.work_root) / "outputs" / "retrieval"


@dataclass(frozen=True)
class Settings:
    questions: Path
    k1: float
    b: float
    min_evidence_words: int
    bootstrap: int
    dense: bool
    dense_model: str
    dense_revision: str
    dense_max_tokens: int
    dense_batch: int
    device: str

    @property
    def conditions(self) -> tuple[Condition, ...]:
        return CONDITIONS if self.dense else BM25_CONDITIONS

    def fingerprint(self) -> str:
        dense = [self.dense_model, self.dense_revision, self.dense_max_tokens] if self.dense else []
        payload = json.dumps(["bm25, codes once per mention, length in text words",
                              [c.__dict__ for c in self.conditions],
                              self.k1, self.b, self.min_evidence_words, TOKEN_RULE, dense])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def settings_from(cfg: Any) -> Settings:
    def g(key: str) -> Any:
        return cfg.get("retrieval", key)

    q = Path(g("questions"))
    return Settings(q if q.is_absolute() else Path(cfg.work_root) / q, float(g("k1")), float(g("b")),
                    int(g("min_evidence_words")), int(g("bootstrap")),
                    bool(g("dense")), str(g("dense_model")), str(g("dense_revision") or ""),
                    int(g("dense_max_tokens")), int(g("dense_batch")), str(g("device")))


# --------------------------------------------------------------------------
# words and codes
# --------------------------------------------------------------------------

_WORD = re.compile(r"\w+")
TOKEN_RULE = r"\w+, casefolded; codes as ncit_<code>"


def words_of(text: str) -> list[str]:
    """The words BM25 sees: runs of letters and digits, casefolded. No
    stemming, no stop words."""
    return [w.casefold() for w in _WORD.findall(text)]


def code_token(concept: str) -> str:
    """A code as a word no text can contain (``\\w`` never makes ``ncit_``
    out of running text that does not spell it)."""
    return "ncit_" + concept.casefold()


def code_words(codes: Counter) -> Counter:
    return Counter({code_token(c): n for c, n in codes.items()})


# --------------------------------------------------------------------------
# BM25
# --------------------------------------------------------------------------


class BM25:
    """Okapi BM25 over bags of words, with Lucene's idf
    ``log(1 + (N - df + 0.5) / (df + 0.5))``. A word repeated in the query
    counts again, as in Lucene. ``lengths`` None: a document is as long as
    its bag; given, the length normalized by (the text words only)."""

    def __init__(self, docs: Sequence[Counter], k1: float, b: float,
                 lengths: Sequence[int] | None = None) -> None:
        self.k1 = k1
        self.n = len(docs)
        if lengths is None:
            lengths = [sum(d.values()) for d in docs]
        elif len(lengths) != self.n:
            raise ValueError(f"{len(lengths)} lengths for {self.n} documents")
        avg = (sum(lengths) / self.n) if self.n else 0.0
        self.norm = [k1 * (1 - b + b * (n / avg if avg else 0.0)) for n in lengths]
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for w, f in d.items():
                postings[w].append((i, f))
        self.postings = dict(postings)
        self.idf = {w: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5))
                    for w, p in self.postings.items()}

    def scores(self, query: Iterable[str]) -> dict[int, float]:
        """Score of every document that shares a word with the query; the
        others score 0."""
        out: dict[int, float] = defaultdict(float)
        k1 = self.k1
        for w in query:
            p = self.postings.get(w)
            if not p:
                continue
            idf = self.idf[w]
            for i, f in p:
                out[i] += idf * f * (k1 + 1) / (f + self.norm[i])
        return dict(out)


def rank_of(scores: dict[int, float], doc: int) -> int:
    """1-based rank of ``doc``: higher scores first, equal scores in corpus
    order. Documents without a shared word score 0."""
    s = scores.get(doc, 0.0)
    if s > 0:
        return 1 + sum(1 for i, v in scores.items() if v > s or (v == s and i < doc))
    return 1 + len(scores) + doc - sum(1 for i in scores if i < doc)


def top(scores: dict[int, float], n: int, total: int) -> list[tuple[int, float]]:
    best = sorted(scores.items(), key=lambda iv: (-iv[1], iv[0]))[:n]
    i = 0
    while len(best) < n and i < total:          # fewer matches than n: zeros in corpus order
        if i not in scores:
            best.append((i, 0.0))
        i += 1
    return best


# --------------------------------------------------------------------------
# the embedding model (F, G)
# --------------------------------------------------------------------------

#: texts -> an (n, dim) array of unit vectors; ``.stats["cut"]`` counts the
#: texts longer than the model reads.
Encoder = Callable[[Sequence[str]], Any]


def load_encoder(s: Settings) -> tuple[Encoder, dict[str, str]]:
    """BGE-M3's dense vectors: the first token of the last layer, normalized,
    as its authors use them. Texts are encoded shortest first, in batches."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = L.resolve_device(s.device)
    kwargs = {"revision": s.dense_revision} if s.dense_revision else {}
    tok = AutoTokenizer.from_pretrained(s.dense_model, **kwargs)
    model = AutoModel.from_pretrained(
        s.dense_model, dtype=torch.float16 if device != "cpu" else torch.float32, **kwargs)
    model.eval()
    model.to(device)
    commit = str(getattr(model.config, "_commit_hash", "") or s.dense_revision or "unknown")
    stats = {"cut": 0}

    def encode(texts: Sequence[str]) -> Any:
        texts = list(texts)
        lengths = [len(x) for x in tok(texts, add_special_tokens=True)["input_ids"]]
        stats["cut"] += sum(1 for n in lengths if n > s.dense_max_tokens)
        order = sorted(range(len(texts)), key=lambda i: lengths[i])
        out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
        for k in range(0, len(order), s.dense_batch):
            idx = order[k:k + s.dense_batch]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                      max_length=s.dense_max_tokens, return_tensors="pt")
            enc = {key: v.to(device) for key, v in enc.items()}
            with torch.no_grad():
                h = model(**enc).last_hidden_state[:, 0]
            out[idx] = torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy()
        return out

    encode.stats = stats  # type: ignore[attr-defined]
    return encode, {"dense model": s.dense_model, "dense commit": commit, "dense device": device}


def dense_text(text: str, codes: Counter | None, names: dict[str, str]) -> str:
    """The text the embedding model reads: for G, the NCIt preferred names of
    the concepts appended, the most mentioned first, each once."""
    if not codes:
        return text
    order = sorted(codes, key=lambda c: (-codes[c], c))
    ns = [names[c] for c in order if names.get(c)]
    return text + ("\n\nConcepts: " + "; ".join(ns) if ns else "")


def chunk_vectors(cfg: Any, s: Settings, chunks: Sequence[Chunk], cond: Condition,
                  names: dict[str, str], encode: Encoder, commit: str) -> tuple[Any, bool]:
    """(vectors of every chunk as condition ``cond`` sees it, read from disk).
    Kept under ``outputs/retrieval/dense_<cond>_<key>.npy``; the key covers the
    model, its commit, the length cut and every chunk's text."""
    import numpy as np

    texts = [dense_text(c.text, c.codes[cond.chunks] if cond.chunks else None, names)
             for c in chunks]
    h = hashlib.sha256()
    for c, t in zip(chunks, texts):
        h.update(c.id.encode("utf-8") + b"\0" + t.encode("utf-8") + b"\1")
    key = hashlib.sha256(json.dumps([s.dense_model, commit, s.dense_max_tokens,
                                     h.hexdigest()]).encode("utf-8")).hexdigest()[:16]
    path = retrieval_dir(cfg) / f"dense_{cond.key}_{key}.npy"
    if path.exists():
        return np.load(path).astype(np.float32), True
    vec = encode(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vec.astype(np.float16))
    return vec.astype(np.float16).astype(np.float32), False   # as a later run reads it


def dense_rank(scores: Any, doc: int) -> int:
    """1-based rank of ``doc`` by cosine: higher first, equal in corpus order."""
    s = scores[doc]
    return 1 + int((scores > s).sum()) + int((scores[:doc] == s).sum())


def dense_top(scores: Any, n: int) -> list[int]:
    import numpy as np

    return [int(i) for i in np.lexsort((np.arange(len(scores)), -scores))[:n]]


# --------------------------------------------------------------------------
# the chunks
# --------------------------------------------------------------------------


@dataclass
class Chunk:
    """One chunk of the corpus, as the corpus run cut and linked it."""
    id: str
    doc_id: str
    k: int
    folder: str
    start: int
    end: int
    text: str
    #: the corpus run's answer -> code -> mentions
    codes: dict[str, Counter]
    #: per mention enhanced GLinker links: its answer, then the mention's other
    #: stored candidates by score (the corpus run keeps ``TOP_K``), for RQ3
    ranked: list[list[str]] = field(default_factory=list)


@dataclass
class Corpus:
    chunks: list[Chunk]
    documents: int
    #: the corpus run lines whose record changed since (not used)
    stale: int
    fingerprints: Counter


def load_chunks(cfg: Any) -> Corpus:
    """Every chunk of every document the corpus run linked, in doc_id order, with
    its text from the records."""
    records = load_records_by_id(cfg)
    chunks, stale, fps, docs = [], 0, Counter(), 0
    for line in sorted(LC.load_corpus_links(cfg), key=lambda x: x["doc_id"]):
        rec = records.get(line["doc_id"])
        if rec is None or rec.content_key != line.get("record_key"):
            stale += 1
            continue
        docs += 1
        fps[line.get("settings")] += 1
        ranked = mention_candidates(line)
        for p in line["pages"]:
            codes = {}
            for key in ANSWERS:
                c: Counter = Counter()
                for per_type in p[key]["concepts"].values():
                    c.update(per_type)
                codes[key] = c
            chunks.append(Chunk(f"{line['doc_id']}#{p['page']}", line["doc_id"], p["page"],
                                line["folder"], p["start"], p["end"],
                                rec.text[p["start"]:p["end"]], codes, ranked.get(p["page"], [])))
    return Corpus(chunks, docs, stale, fps)


#: Where enhanced GLinker's answer stands in a corpus-run mention row.
_ENHANCED_AT = 4 + LC.ANSWER_KEYS.index("enhanced_glinker")


def ranked_concepts(answer: str, candidates: Sequence[Sequence[Any]]) -> list[str]:
    """A mention's concepts for "a mention carries its best k" (RQ3):
    the answer first, then the other candidates in the order of their
    scores, each once. Nothing for a mention the answer leaves NIL."""
    if answer == G.NIL:
        return []
    out = [answer]
    for c in candidates:
        if c[0] not in out:
            out.append(c[0])
    return out


def mention_candidates(line: dict[str, Any]) -> dict[int, list[list[str]]]:
    """Page -> the ranked concepts of each mention enhanced GLinker linked
    there, from a corpus-run line."""
    out: dict[int, list[list[str]]] = defaultdict(list)
    for m in line.get("mentions", []):
        r = ranked_concepts(m[_ENHANCED_AT], m[-1])
        if r:
            out[m[0]].append(r)
    return out


def source_map(cfg: Any, chunks: Sequence[Chunk]) -> dict[str, str]:
    """Gold chunk id (``test-imm-07``) -> corpus chunk id. The gold chunks
    were cut exactly as the corpus run cuts, so start and end match."""
    by_span = {(c.doc_id, c.start, c.end): c.id for c in chunks}
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        by_doc[c.doc_id].append(c)
    out = {}
    for p in G.read_pages(cfg):
        cid = by_span.get((p.doc_id, p.start, p.end))
        if cid is None:                      # not cut alike: the chunk the gold one starts in
            cid = next((c.id for c in by_doc.get(p.doc_id, []) if c.start <= p.start < c.end), None)
        if cid is not None:
            out[p.page_id] = cid
    return out


# --------------------------------------------------------------------------
# the questions
# --------------------------------------------------------------------------


@dataclass
class Question:
    id: str
    chunk: str
    split: str
    #: wording -> text
    text: dict[str, str]
    #: the gold concepts the question names: type, concept, name, surface
    concepts: list[dict[str, str]]
    evidence: str

    @property
    def types(self) -> list[str]:
        return sorted({c["type"] for c in self.concepts})

    @property
    def gold_codes(self) -> Counter:
        return Counter(c["concept"] for c in self.concepts)


def read_questions(path: Path) -> list[Question]:
    """The question file, both wordings in it (the format is in the README)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: the question file (retrieval.questions "
                                "in config.yaml)")
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        missing = [k for k in ("id", "chunk", "split", "question_en", "question_w2", "concepts",
                               "evidence") if k not in d]
        if missing:
            raise ValueError(f"{path.name} line {n}: no {', '.join(missing)}")
        out.append(Question(d["id"], d["chunk"], d["split"],
                            {"1": d["question_en"], "2": d["question_w2"]},
                            d["concepts"], d["evidence"]))
    return out


# --------------------------------------------------------------------------
# the question linker: a question recognized and linked as a chunk would be
# --------------------------------------------------------------------------


def paragraphs(text: str) -> list[tuple[int, int]]:
    """(start, end) of each paragraph: blank lines separate them. A context
    never crosses one, as a context in the corpus never crosses a block."""
    out, a = [], 0
    for m in re.finditer(r"\n\s*\n", text):
        if text[a:m.start()].strip():
            out.append((a, m.start()))
        a = m.end()
    if text[a:].strip():
        out.append((a, len(text)))
    return out


@dataclass
class Linker:
    """What linking a question needs, loaded once."""
    cfg: Any
    target: Any
    settings: L.LinkSettings
    scorer: L.Scorer
    #: GLiNER-BioMed's predict function.
    recognize: Callable | None
    info: dict[str, str]


def load_linker(cfg: Any, with_recognizer: bool = True,
                   scorer: L.Scorer | None = None, recognize: Callable | None = None,
                   target: Any = None) -> "Linker":
    """NCIt, GLinker's model and (unless told not to) the recognizer, once."""
    info: dict[str, str] = {}
    target = target or G.load_ontology(cfg)
    if scorer is None:
        scorer, info = L.load_scorer(cfg)
    if recognize is None and with_recognizer:
        from .ner import load_predictor
        recognize, ner_info = load_predictor(cfg)
        info.update({f"recognizer {k}": v for k, v in ner_info.items()})
    return Linker(cfg, target, L.settings_from(cfg), scorer, recognize, info)


def recognized(ex: "Linker", text: str) -> list[list]:
    """The recognizer on one text: [paragraph, start, end, label, score],
    windows as in the corpus run, merged the same way."""
    from .ner import settings_from as ner_settings

    s = ner_settings(ex.cfg)
    jobs = [(i, a, z) for i, (pa, pz) in enumerate(paragraphs(text))
            for a, z in windows(text, pa, pz, s.window_words, s.window_overlap)]
    found = []
    if jobs:
        results = ex.recognize([text[a:z] for _, a, z in jobs], s.labels, s.threshold)
        for (i, a, _z), ents in zip(jobs, results):
            for e in ents:
                start, end = a + int(e["start"]), a + int(e["end"])
                if end > start:
                    found.append([i, start, end, str(e["label"]), round(float(e["score"]), 3)])
    return merge(found)


@dataclass
class QuestionLinks:
    #: answer -> code -> mentions
    codes: dict[str, Counter]
    #: [start, end, type, the three answers, [[concept, score], ...]]
    mentions: list[list]


class QuestionLinker:
    """A question recognized and linked exactly as a chunk of the corpus:
    the recognizer with its windows, the recognizer floor, the corpus run's
    candidates, context, model and answers. The question is one block."""

    def __init__(self, ex: Any) -> None:
        self.ex = ex
        s = ex.settings
        self.s = s
        self.gen = L.Candidates(ex.target, s.max_candidates, s.subspans, s.fuzzy, s.fuzzy_min,
                                dict(s.kinds))
        self.types = ex.cfg.get("ner", "types")
        self.answers = dict(L.approaches())

    def __call__(self, text: str) -> QuestionLinks:
        s = self.s
        found = recognized(self.ex, text)
        mentions = sorted((a, z, self.types[label]) for _b, a, z, label, score in found
                          if self.types.get(label) in G.TYPES and score >= s.ner_floor)
        organisms = [text[a:z] for a, z, t in mentions if t == L.ORGANISM]
        page = L.PageInput("question", "question", "questions", "", text, 0, len(text),
                           [(0, len(text))], [], [], organisms)
        abbrevs = abbreviation_pairs(text)
        genera = self.ex.target.organisms.genera(organisms)
        codes = {k: Counter() for k in ANSWERS}
        rows = []
        for a, z, etype in mentions:
            prep = L.prepare_one(page, a, z, etype, self.gen, s, abbrevs, genera)
            sc = self.ex.scorer(prep.ctx, prep.a, prep.z, prep.labels) if prep.labels else []
            row = L.finish_one(page, prep, sc)
            answers = [self.answers[name](row, s.nil_threshold) for name in ANSWERS.values()]
            for key, concept in zip(ANSWERS, answers):
                if concept != G.NIL:
                    codes[key][concept] += 1
            rows.append([a, z, etype, *answers,
                         [[c[0], c[3]] for c in row["candidates"][:LC.TOP_K]]])
        return QuestionLinks(codes, rows)


# --------------------------------------------------------------------------
# the second wording: another NCIt name of the same concept
# --------------------------------------------------------------------------

_NORM = re.compile(r"[^0-9a-z]+")
_GENUS_ABBREV = re.compile(r"^[A-Z][a-z]{0,5}\.\s*[a-z]")


def _norm(s: str) -> str:
    return _NORM.sub("", s.casefold())


def is_abbreviation(name: str) -> bool:
    """One word without a lower-case letter, of at most five letters or with
    a sign in it: PCR, MRSA, SDS-PAGE, LC/MS/MS -- not FIXING, an upper-case
    copy of a word."""
    letters = sum(ch.isalpha() for ch in name)
    return (len(name.split()) == 1 and letters > 0 and not any(ch.islower() for ch in name)
            and len(name) <= 10 and (letters <= 5 or not name.isalpha()))


def is_short_form(name: str) -> bool:
    """An abbreviation, or a species with its genus abbreviated (E. coli,
    Staph. aureus)."""
    return is_abbreviation(name) or bool(_GENUS_ABBREV.match(name))


def usable_name(name: str) -> bool:
    """A name a person might write: no digits (company codes, chemistry),
    no brackets or commas (inverted and qualified forms), at most six words,
    and not an upper-case copy of a longer name."""
    if any(ch.isdigit() for ch in name) or re.search(r"[()\[\],;]", name):
        return False
    if len(name.split()) > 6 or len(name) > 60:
        return False
    if not any(ch.islower() for ch in name) and not is_abbreviation(name):
        return False
    return True


def _find_words(haystack: str, needle: str) -> int:
    """Where ``needle`` stands in ``haystack`` as whole words, case-insensitive; -1 if not."""
    m = re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", haystack, re.IGNORECASE)
    return m.start() if m else -1


def swap_for(surface: str, concept: str, index: Any) -> dict[str, Any]:
    """The rule of the second wording for one named entity: it swaps between a concept's
    standard name and its short form, the variation people actually write.

    1. the *part* to replace: the longest NCIt name of the concept that
       stands in the surface as whole words (*E. coli* in *E. coli BL21*),
       else the whole surface;
    2. if the part is not NCIt's preferred name: the preferred name
       (*PCR* -> *Polymerase Chain Reaction*, *fundoscopy* -> *Ophthalmoscopy*);
    3. if it is, and it is a short form: the first usable long name
       (*ELISA* -> *Enzyme-linked Immunosorbent Assay*);
    4. if it is, and it is a long name: the first usable short form -- an
       abbreviation of at least three characters or the species with its
       genus abbreviated (*Escherichia coli* -> *E. coli*);
    5. else nothing: the name stays. Brand, chemical and other synonyms are
       never used: nobody at the institute asks for *Garamicin*.

    Names count as the same when they differ only in case, spaces and
    punctuation."""
    preferred = index.preferred_name(concept) or ""
    names = [preferred] + [n for n in index.names(concept) if n != preferred]
    inside = sorted((n for n in names if n and _find_words(surface, n) >= 0), key=len, reverse=True)
    part = surface
    if inside:
        i = _find_words(surface, inside[0])
        part = surface[i:i + len(inside[0])]
    others = [n for n in names if n and usable_name(n) and _norm(n) != _norm(part)]
    new, rule = None, "no other usable name"
    if preferred and preferred in others:
        new, rule = preferred, "preferred name"
    elif is_short_form(part):
        long = [n for n in others if not is_short_form(n)]
        if long:
            new, rule = long[0], "long form"
    else:
        short = [n for n in others if is_short_form(n) and (len(n) >= 3 or not is_abbreviation(n))]
        if short:
            new, rule = short[0], "short form"
    out = {"surface": surface, "concept": concept, "part": part, "name": new, "rule": rule}
    if new is not None:
        i = surface.find(part)
        out["new_surface"] = surface[:i] + new + surface[i + len(part):]
    return out


def second_wording(text: str, concepts: Sequence[dict[str, str]], index: Any
                   ) -> tuple[str, list[dict[str, Any]]]:
    """The question with every named entity swapped by ``swap_for``. Each
    surface is replaced where it first stands in the question (case aside:
    a sentence may start with it)."""
    swaps, edits = [], []
    taken: list[tuple[int, int]] = []
    low = text.lower()
    for c in concepts:
        sw = swap_for(c["surface"], c["concept"], index)
        swaps.append(sw)
        if sw["name"] is None:
            continue
        needle = c["surface"].lower()
        i = low.find(needle)
        while i >= 0 and any(a < i + len(needle) and i < z for a, z in taken):
            i = low.find(needle, i + 1)
        if i < 0:
            sw["rule"] += " (surface not in the question: kept)"
            continue
        taken.append((i, i + len(c["surface"])))
        edits.append((i, i + len(c["surface"]), sw["new_surface"]))
    for a, z, new in sorted(edits, reverse=True):
        text = text[:a] + new + text[z:]
    return text, swaps


# --------------------------------------------------------------------------
# relevance
# --------------------------------------------------------------------------


def evidence_pieces(evidence: str) -> list[str]:
    """A question's evidence: spans separated by `` | ``, `` ... `` skipping text."""
    return [p.strip() for span in evidence.split(" | ") for p in span.split(" ... ") if p.strip()]


def _loose(piece: str) -> re.Pattern:
    return re.compile(r"\s+".join(map(re.escape, piece.split())))


def holds_evidence(text: str, pieces: Sequence[str]) -> bool:
    return all(_loose(p).search(text) for p in pieces)


def relevant_chunks(q: Question, source: str, chunks: Sequence[Chunk], min_words: int) -> list[str]:
    """The source chunk, then every other chunk that holds the whole
    evidence word for word -- only when the evidence has at least
    ``min_words`` words, so that a short phrase cannot match by chance."""
    out = [source]
    pieces = evidence_pieces(q.evidence)
    if sum(len(p.split()) for p in pieces) < min_words:
        return out
    probes = [max(p.split(), key=len) for p in pieces]
    pats = [_loose(p) for p in pieces]
    for c in chunks:
        if c.id != source and all(w in c.text for w in probes) and all(p.search(c.text) for p in pats):
            out.append(c.id)
    return out


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------


class RetrievalTestDone(RuntimeError):
    """The test questions have been run (they run once)."""


@dataclass
class RetrievalResult:
    split: str
    settings: Settings
    corpus: Corpus
    questions: list[Question]
    #: question id -> corpus chunk id of its source chunk
    sources: dict[str, str]
    #: question id -> relevant chunk ids, the source first
    relevant: dict[str, list[str]]
    #: (question id, wording) -> links
    links: dict[tuple[str, str], QuestionLinks]
    #: (question id, wording, condition) -> rank of the first relevant chunk
    ranks: dict[tuple[str, str, str], int]
    #: (question id, wording, condition) -> [(chunk id, score)] best first
    tops: dict[tuple[str, str, str], list[tuple[str, float]]]
    seconds: float = 0.0
    info: dict[str, str] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    #: NCIt preferred names of the codes on the question side
    names: dict[str, str] = field(default_factory=dict)
    #: the conditions run, in report order
    conditions: tuple[Condition, ...] = BM25_CONDITIONS


def chunk_bag(c: Chunk, words: Counter, answer: str | None) -> Counter:
    bag = Counter(words)
    if answer is not None:
        bag.update(code_words(c.codes[answer]))
    return bag


def query_bag(q: Question, wording: str, links: QuestionLinks, side: str | None) -> list[str]:
    out = words_of(q.text[wording])
    if side == GOLD:
        out += list(code_words(q.gold_codes).elements())
    elif side is not None:
        out += list(code_words(links.codes[side]).elements())
    return out


def run_retrieval(cfg: Any, split: str = "dev", final: bool = False,
                  linker: Callable[[str], QuestionLinks] | None = None,
                  corpus: Corpus | None = None, encoder: Encoder | None = None,
                  progress: bool = True) -> RetrievalResult:
    """Rank the corpus for every question of ``split`` in every condition and
    both wordings. ``linker`` None loads the recognizer and GLinker's model,
    ``encoder`` None the embedding model (a GPU for both); pass functions for
    tests. The test split needs ``final=True`` and runs once."""
    t0 = time.monotonic()
    s = settings_from(cfg)
    out_dir = retrieval_dir(cfg)
    if split == "test":
        if not final:
            raise RetrievalTestDone("the test questions run once, at the end: final=True")
        if (out_dir / "test_ranks.jsonl").exists():
            raise RetrievalTestDone("the test questions have been run already (outputs/retrieval/"
                                    "test_ranks.jsonl): they are run once")
    stopped = stopped_run(out_dir, s) if split == "test" else None
    questions = [q for q in read_questions(s.questions) if q.split == split]
    if not questions:
        raise ValueError(f"no {split} questions in {s.questions.name}")
    info: dict[str, str] = {}
    onto = None
    if linker is None:
        ex = load_linker(cfg)
        info = dict(ex.info)
        onto = ex.target.lookup.index
        linker = QuestionLinker(ex)
    if onto is None and hasattr(linker, "ex"):        # a QuestionLinker passed in
        onto = linker.ex.target.lookup.index
    corpus = corpus or load_chunks(cfg)
    chunks = corpus.chunks
    index_of = {c.id: i for i, c in enumerate(chunks)}
    problems: list[str] = []

    gold_to_chunk = source_map(cfg, chunks)
    sources, relevant = {}, {}
    for q in questions:
        cid = gold_to_chunk.get(q.chunk)
        if cid is None:
            raise ValueError(f"{q.id}: source chunk {q.chunk} is not among the corpus chunks")
        sources[q.id] = cid
        if not holds_evidence(chunks[index_of[cid]].text, evidence_pieces(q.evidence)):
            problems.append(f"{q.id}: its evidence is not in its source chunk {q.chunk}")
        relevant[q.id] = relevant_chunks(q, cid, chunks, s.min_evidence_words)

    links = {(q.id, w): linker(q.text[w]) for q in questions for w in WORDINGS}
    if progress:
        print(f"  retrieval: {len(questions)} questions linked, both wordings "
              f"({time.monotonic() - t0:.0f}s)", file=sys.stderr, flush=True)

    words = [Counter(words_of(c.text)) for c in chunks]
    text_lengths = [sum(w.values()) for w in words]
    ranks, tops = {}, {}
    for cond in BM25_CONDITIONS:
        bm = BM25([chunk_bag(c, w, cond.chunks) for c, w in zip(chunks, words)], s.k1, s.b,
                  text_lengths)
        for q in questions:
            targets = [index_of[c] for c in relevant[q.id]]
            for w in WORDINGS:
                sc = bm.scores(query_bag(q, w, links[(q.id, w)], cond.question))
                ranks[(q.id, w, cond.key)] = min(rank_of(sc, t) for t in targets)
                tops[(q.id, w, cond.key)] = [(chunks[i].id, round(v, 4))
                                             for i, v in top(sc, TOP_LISTED, len(chunks))]
        if progress:
            print(f"  retrieval: condition {cond.key} ({time.monotonic() - t0:.0f}s)",
                  file=sys.stderr, flush=True)
    names: dict[str, str] = {}
    if onto is not None:
        codes = {c for lk in links.values() for cs in lk.codes.values() for c in cs}
        codes |= {c for q in questions for c in q.gold_codes}
        names = {c: onto.preferred_name(c) or "" for c in codes}
    if stopped is not None:
        same = all(stopped.get(q.id, {}).get(w, {}).get(c.key) == ranks[(q.id, w, c.key)]
                   for q in questions for w in WORDINGS for c in BM25_CONDITIONS)
        info["stopped test run"] = ("continued; its BM25 ranks equal this run's" if same
                                    else "continued; its BM25 ranks DIFFER from this run's")
        if not same:
            problems.append("the BM25 ranks differ from those of the stopped test run")

    if s.dense:
        # BM25 is written before the embedding model can fail
        write_outputs(cfg, RetrievalResult(split, s, corpus, questions, sources, relevant, links,
                                           ranks, tops, time.monotonic() - t0, info, problems,
                                           names, BM25_CONDITIONS), partial=True)
        if onto is None:
            raise ValueError(f"condition {DENSE_NAMES} needs NCIt's names: pass a QuestionLinker")
        commit = "test"
        if encoder is None:
            encoder, dense_info = load_encoder(s)
            info.update(dense_info)
            commit = dense_info["dense commit"]
        on_chunks = {c for ch in chunks for c in ch.codes["enhanced_glinker"]}
        all_names = {**{c: onto.preferred_name(c) or "" for c in on_chunks}, **names}
        for cond in DENSE_CONDITIONS:
            mat, cached = chunk_vectors(cfg, s, chunks, cond, all_names, encoder, commit)
            info[f"chunk vectors {cond.key}"] = "read from disk" if cached else "encoded now"
            pairs = [(q, w) for q in questions for w in WORDINGS]
            qvec = encoder([dense_text(q.text[w], links[(q.id, w)].codes[cond.question]
                                       if cond.question else None, all_names) for q, w in pairs])
            for (q, w), v in zip(pairs, qvec):
                sc = mat @ v
                targets = [index_of[c] for c in relevant[q.id]]
                ranks[(q.id, w, cond.key)] = min(dense_rank(sc, t) for t in targets)
                tops[(q.id, w, cond.key)] = [(chunks[i].id, round(float(sc[i]), 4))
                                             for i in dense_top(sc, TOP_LISTED)]
            if progress:
                print(f"  retrieval: condition {cond.key} ({time.monotonic() - t0:.0f}s)",
                      file=sys.stderr, flush=True)
        stats = getattr(encoder, "stats", None)
        if stats is not None:
            info["texts longer than the embedding model reads"] = str(stats.get("cut", 0))
    result = RetrievalResult(split, s, corpus, questions, sources, relevant, links, ranks, tops,
                             time.monotonic() - t0, info, problems, names, s.conditions)
    write_outputs(cfg, result)
    return result


def stopped_run(out_dir: Path, s: Settings) -> dict[str, dict[str, dict[str, int]]] | None:
    """The BM25 ranks of a test run that stopped after BM25, by
    question id; None if there is none. Such a run is continued only with
    the settings it ran with."""
    path = out_dir / "test_ranks.partial.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    made = {r.get("settings") for r in rows}
    if made != {s.fingerprint()}:
        raise RetrievalTestDone(f"a test run stopped after BM25 with other settings "
                                f"({sorted(map(str, made))}, now {s.fingerprint()}): it is "
                                "continued only with the same settings")
    return {r["id"]: r["ranks"] for r in rows}


def write_outputs(cfg: Any, result: RetrievalResult, partial: bool = False) -> list[Path]:
    """``<split>_ranks.jsonl`` (per question: the ranks and the top chunks of
    every condition and wording) and ``<split>_question_links.jsonl``. Ids,
    offsets and scores only. ``partial``: the same as ``.partial.jsonl``, for
    the BM25 conditions before the embedding model runs; the full
    write removes them."""
    out_dir = retrieval_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = result.settings.fingerprint()
    end = ".partial.jsonl" if partial else ".jsonl"
    ranks_path = out_dir / f"{result.split}_ranks{end}"
    links_path = out_dir / f"{result.split}_question_links{end}"
    with open(ranks_path, "w", encoding="utf-8", newline="\n") as fh:
        for q in result.questions:
            fh.write(json.dumps({
                "id": q.id, "chunk": q.chunk, "split": q.split, "types": q.types,
                "source": result.sources[q.id], "relevant": result.relevant[q.id],
                "settings": fp,
                "ranks": {w: {c.key: result.ranks[(q.id, w, c.key)] for c in result.conditions}
                          for w in WORDINGS},
                "top": {w: {c.key: result.tops[(q.id, w, c.key)] for c in result.conditions}
                        for w in WORDINGS}}) + "\n")
    with open(links_path, "w", encoding="utf-8", newline="\n") as fh:
        for q in result.questions:
            for w in WORDINGS:
                lk = result.links[(q.id, w)]
                fh.write(json.dumps({"id": q.id, "wording": w, "mentions": lk.mentions,
                                     "codes": {k: dict(v) for k, v in lk.codes.items()}}) + "\n")
    if partial:
        return [ranks_path, links_path]
    run_path = out_dir / f"{result.split}_run.json"
    run_path.write_text(json.dumps({"settings": fp, "seconds": result.seconds, "info": result.info,
                                    "problems": result.problems}, indent=1),
                        encoding="utf-8", newline="\n")
    for name in ("ranks", "question_links"):
        (out_dir / f"{result.split}_{name}.partial.jsonl").unlink(missing_ok=True)
    return [ranks_path, links_path, run_path]


def stored_result(cfg: Any, split: str = "dev", final: bool = False, target: Any = None,
                  corpus: Corpus | None = None) -> RetrievalResult:
    """The last run of a split read back from ``<split>_ranks.jsonl`` and
    ``<split>_question_links.jsonl`` -- nothing ranked or linked again.
    For the report after the run, above all after the single test run,
    which cannot be repeated. The test split needs
    ``final=True``; the stored rows must carry the settings in force."""
    s = settings_from(cfg)
    if split == "test" and not final:
        raise RetrievalTestDone("reading the test run back is part of the final analysis: "
                                "final=True")
    out_dir = retrieval_dir(cfg)

    def read(name: str) -> list[dict[str, Any]]:
        path = out_dir / name
        if not path.exists():
            raise FileNotFoundError(f"{name} not found: run the retrieval step with --split {split} first")
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

    rows, link_rows = read(f"{split}_ranks.jsonl"), read(f"{split}_question_links.jsonl")
    made = {r.get("settings") for r in rows}
    if made != {s.fingerprint()}:
        raise ValueError(f"the stored ranks were made with the settings {sorted(map(str, made))}, "
                         f"not the ones in force ({s.fingerprint()})")
    by_id = {q.id: q for q in read_questions(s.questions)}
    questions = [by_id[r["id"]] for r in rows]
    corpus = corpus or load_chunks(cfg)
    ran = set(rows[0]["ranks"]["1"]) if rows else set()
    conditions = tuple(c for c in CONDITIONS if c.key in ran)
    ranks, tops = {}, {}
    for r in rows:
        for w in WORDINGS:
            for key in ran:
                ranks[(r["id"], w, key)] = r["ranks"][w][key]
                tops[(r["id"], w, key)] = [(cid, score) for cid, score in r["top"][w][key]]
    links = {(r["id"], r["wording"]): QuestionLinks({k: Counter(v) for k, v in r["codes"].items()},
                                                    r["mentions"]) for r in link_rows}
    names: dict[str, str] = {}
    if target is not None:
        onto = target.lookup.index
        codes = {c for lk in links.values() for cs in lk.codes.values() for c in cs}
        codes |= {c for q in questions for c in q.gold_codes}
        names = {c: onto.preferred_name(c) or "" for c in codes}
    run_path = out_dir / f"{split}_run.json"
    run = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else {}
    info = {**run.get("info", {}), "read back": f"{split}_ranks.jsonl, nothing ranked again"}
    return RetrievalResult(split, s, corpus, questions, {r["id"]: r["source"] for r in rows},
                           {r["id"]: r["relevant"] for r in rows}, links, ranks, tops,
                           float(run.get("seconds", 0.0)), info, list(run.get("problems", [])),
                           names, conditions)


# --------------------------------------------------------------------------
# measures
# --------------------------------------------------------------------------


def measures(ranks: Iterable[int]) -> dict[str, float]:
    """recall@k for KS (percent) and MRR, over the given ranks."""
    r = list(ranks)
    if not r:
        return {**{f"R@{k}": float("nan") for k in KS}, "MRR": float("nan")}
    out = {f"R@{k}": 100.0 * sum(1 for x in r if x <= k) / len(r) for k in KS}
    out["MRR"] = sum(1.0 / x for x in r) / len(r)
    return out


def _bootstrap(result: RetrievalResult, ids: Sequence[str], value: Callable[[str], dict[str, float]],
               keys: Sequence[str]) -> dict[str, tuple[float, float]]:
    """95% intervals of the mean of ``value(question)[key]``: the source
    chunks drawn with replacement, each with all its questions."""
    by_chunk: dict[str, list[str]] = defaultdict(list)
    for qid in ids:
        by_chunk[result.sources[qid]].append(qid)
    clusters = sorted(by_chunk)
    vals = {qid: value(qid) for qid in ids}
    rng = random.Random(0)
    draws: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(result.settings.bootstrap):
        pick = [qid for _ in clusters for qid in by_chunk[clusters[rng.randrange(len(clusters))]]]
        for k in keys:
            draws[k].append(sum(vals[q][k] for q in pick) / len(pick))
    return {k: L._interval(v) for k, v in draws.items()}


def _per_question(rank: int) -> dict[str, float]:
    return {**{f"R@{k}": 100.0 * (rank <= k) for k in KS}, "MRR": 1.0 / rank}


def _fmt(m: dict[str, float]) -> str:
    return "  ".join(f"{m[f'R@{k}']:5.1f}" for k in KS) + f"  {m['MRR']:6.3f}"


def condition_table(result: RetrievalResult, wording: str, ids: Sequence[str]) -> list[str]:
    w = NAME_WIDTH
    head = f"    {'condition':<{w + 2}}" + "  ".join(f"R@{k:<3}" for k in KS) + "   MRR"
    out = [head]
    for c in result.conditions:
        m = measures(result.ranks[(q, wording, c.key)] for q in ids)
        out.append(f"    {c.key} {c.name:<{w}}" + _fmt(m))
    return out


def difference_lines(result: RetrievalResult, ids: Sequence[str], wa: str, wb: str,
                     pairs: Sequence[tuple[str, str, str]]) -> list[str]:
    """Paired differences ``(later, wording wb) - (earlier, wording wa)``
    with intervals, for MRR and R@10. Pairs with a condition not run are
    left out."""
    out = []
    run = {c.key for c in result.conditions}
    for later, earlier, what in pairs:
        if later not in run or earlier not in run:
            continue

        def value(qid: str, later=later, earlier=earlier) -> dict[str, float]:
            a = _per_question(result.ranks[(qid, wb, later)])
            b = _per_question(result.ranks[(qid, wa, earlier)])
            return {k: a[k] - b[k] for k in ("MRR", "R@10")}

        mean = {k: sum(value(q)[k] for q in ids) / len(ids) for k in ("MRR", "R@10")}
        iv = _bootstrap(result, ids, value, ("MRR", "R@10"))
        out.append(f"    {later} - {earlier}  MRR {mean['MRR']:+.3f} [{iv['MRR'][0]:+.3f}, "
                   f"{iv['MRR'][1]:+.3f}]   R@10 {mean['R@10']:+5.1f} [{iv['R@10'][0]:+5.1f}, "
                   f"{iv['R@10'][1]:+5.1f}]  {what}")
    return out


def type_lines(result: RetrievalResult, wording: str) -> list[str]:
    out = ["    MRR by entity type (a question counts for every type it names):",
           "      type (questions)       " + "".join(f"{c.key:>8}" for c in result.conditions)]
    for t in G.TYPES:
        ids = [q.id for q in result.questions if t in q.types]
        if not ids:
            continue
        cells = "".join(f"{measures(result.ranks[(q, wording, c.key)] for q in ids)['MRR']:8.3f}"
                        for c in result.conditions)
        out.append(f"      {t + f' ({len(ids)})':<23}{cells}")
    return out


def link_lines(result: RetrievalResult) -> list[str]:
    """How the questions were linked: what retrieval had on the question side."""
    out = ["  question linking (the recognizer from 0.6, then each answer; per question, wording 1):"]
    qs = result.questions
    n_ment = [len(result.links[(q.id, "1")].mentions) for q in qs]
    out.append(f"    recognized mentions of the three types: {sum(n_ment)} "
               f"({sum(n_ment) / len(qs):.1f} per question); gold names in the questions: "
               f"{sum(len(q.concepts) for q in qs)}")
    for key, name in ANSWERS.items():
        got = [set(result.links[(q.id, '1')].codes[key]) for q in qs]
        hit = sum(len(g & set(q.gold_codes)) for g, q in zip(got, qs))
        gold = sum(len(set(q.gold_codes)) for q in qs)
        extra = sum(len(g - set(q.gold_codes)) for g, q in zip(got, qs))
        none = sum(1 for g in got if not g)
        out.append(f"    {name:<20} gold concepts found {hit}/{gold}, other concepts {extra}, "
                   f"questions without a concept {none}")
    return out


#: Where a gold concept of the question stands under one condition:
#: a bridge when the question and the source chunk both carry its code, else
#: the side that lost it. "Not named" is not a linking error: the gold set
#: says the source chunk does not name the concept.
PATHS = (("bridge", "both"), ("question", "lost on q."), ("chunk", "lost on chunk"),
         ("not named", "chunk lacks it"), ("both", "lost on both"))

#: The questions by what their codes share with the source chunk.
SHARES = ("every concept bridged", "some bridged", "none, a wrong code shared", "nothing shared")


def chunk_gold(cfg: Any) -> dict[str, set[str]]:
    """Gold page id -> the gold concepts on it (NIL left out), both splits:
    which concepts a source chunk names, by the annotation."""
    out: dict[str, set[str]] = {}
    for split in G.SPLITS:
        path = L.gold_path(cfg, split)
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                out[d["page_id"]] = {m["concept_id"] for m in d["mentions"]
                                     if m["concept_id"] != G.NIL}
    return out


def _question_codes(result: RetrievalResult, q: Question, wording: str, cond: Condition) -> set[str]:
    if cond.question == GOLD:
        return set(q.gold_codes)
    return set(result.links[(q.id, wording)].codes[cond.question])


def concept_paths(result: RetrievalResult, gold: dict[str, set[str]], q: Question, wording: str,
                  cond: Condition, chunk: Chunk) -> tuple[Counter, set[str], set[str]]:
    """(the question's gold concepts by ``PATHS``, the wrong codes the
    question shares with its source chunk ``chunk``, the wrong codes on the
    question)."""
    on_q = _question_codes(result, q, wording, cond)
    on_c = set(chunk.codes[cond.chunks])
    named = gold.get(q.chunk, set())
    paths: Counter = Counter()
    for g in set(q.gold_codes):
        if g in on_q and g in on_c:
            paths["bridge"] += 1
        elif g in on_c:
            paths["question"] += 1
        elif g not in on_q:
            paths["both"] += 1
        else:
            paths["chunk" if g in named else "not named"] += 1
    wrong = on_q - set(q.gold_codes)
    return paths, wrong & on_c, wrong


def propagation_lines(result: RetrievalResult, gold: dict[str, set[str]]) -> list[str]:
    """Error propagation:
    where each gold concept of a question is lost -- on the question, on the
    source chunk, or on both -- under each linked condition, and what that
    does to the source chunk's rank against no linking (A). The source chunks
    are gold chunks, so the chunk side is checked against the annotation.
    Read from the stored run: nothing is linked or ranked again. Means
    without intervals, for description only: the groups are small."""
    conds = [c for c in result.conditions if c.retriever == "bm25" and c.chunks]
    qs = result.questions
    by_id = {c.id: c for c in result.corpus.chunks}
    source = {q.id: by_id[result.sources[q.id]] for q in qs}
    out = ["", "  == error propagation: where the question's gold concepts are lost, and what "
           "it costs =="]
    missing = sorted({q.chunk for q in qs if q.chunk not in gold})
    if missing:
        out.append(f"    PROBLEM {len(missing)} source chunks without gold concepts: "
                   + ", ".join(missing))
    for w in WORDINGS:
        out += [f"    wording {w}: the {sum(len(set(q.gold_codes)) for q in qs)} gold concepts of "
                f"the {len(qs)} questions",
                "      condition " + "".join(f"{label:>16}" for _k, label in PATHS)
                + f"{'wrong shared':>15}{'wrong on q.':>13}"]
        for c in conds:
            paths: Counter = Counter()
            shared = extra = 0
            for q in qs:
                p, ws, wq = concept_paths(result, gold, q, w, c, source[q.id])
                paths.update(p)
                shared += len(ws)
                extra += len(wq)
            out.append(f"      {c.key:<10}" + "".join(f"{paths[k]:>16}" for k, _l in PATHS)
                       + f"{shared:>15}{extra:>13}")
        out += [f"    wording {w}: the questions by what their codes share with the source chunk, "
                "and the mean change in 1/rank against A (n, change)",
                "      condition " + "".join(f"{s:>28}" for s in SHARES)]
        for c in conds:
            groups: dict[str, list[float]] = {s: [] for s in SHARES}
            for q in qs:
                p, ws, _wq = concept_paths(result, gold, q, w, c, source[q.id])
                n = sum(p.values())
                if n and p["bridge"] == n:
                    key = SHARES[0]
                elif p["bridge"]:
                    key = SHARES[1]
                elif ws:
                    key = SHARES[2]
                else:
                    key = SHARES[3]
                groups[key].append(1 / result.ranks[(q.id, w, c.key)] - 1 / result.ranks[(q.id, w, TEXT)])
            cells = "".join(f"{len(v):>16} {(sum(v) / len(v)) if v else float('nan'):+11.3f}"
                            for v in groups.values())
            out.append(f"      {c.key:<10}{cells}")
    out += ["    (bridge: the code on both sides; lost on q.: only the chunk carries it; lost on "
            "chunk: only the question, though the chunk names it; chunk lacks it: only the "
            "question, and the chunk does not name it; wrong shared: a code not among the "
            "question's gold concepts that the source chunk carries too -- an error both sides "
            "make alike, which still matches)"]
    return out


def report_lines(result: RetrievalResult) -> list[str]:
    s = result.settings
    qs = result.questions
    ids = [q.id for q in qs]
    corpus = result.corpus
    n_src = len({result.sources[q] for q in ids})
    extra = [len(v) - 1 for v in result.relevant.values()]
    changed = [q.id for q in qs if q.text["1"] != q.text["2"]]
    out = [f"retrieval, {result.split} questions: {len(qs)} from {n_src} source chunks "
           f"({result.seconds / 60:.1f} min)",
           f"  corpus: {len(corpus.chunks):,} chunks of {corpus.documents:,} documents "
           f"(corpus run fingerprints {dict(corpus.fingerprints)}; stale lines skipped "
           f"{corpus.stale})",
           f"  BM25 k1 {s.k1}, b {s.b}; words {TOKEN_RULE}; codes once per mention; chunk length "
           f"in text words; settings fingerprint {s.fingerprint()}",
           f"  relevant: the source chunk, plus chunks holding the whole evidence "
           f"(at least {s.min_evidence_words} words): {sum(1 for e in extra if e)} questions "
           f"have such copies ({sum(extra)} chunks)",
           f"  wording 2 differs from wording 1 in {len(changed)} of {len(qs)} questions"]
    if s.dense:
        dense = {k: v for k, v in result.info.items()
                 if k.startswith(("dense", "chunk vectors", "texts longer"))}
        out.append(f"  embedding model {s.dense_model}, at most {s.dense_max_tokens} tokens; "
                   + "; ".join(f"{k} {v}" for k, v in dense.items()))
    for p in result.problems:
        out.append(f"  PROBLEM {p}")
    out += link_lines(result)
    for w, title in (("1", "wording 1 (as written)"), ("2", "wording 2 (NCIt names swapped)")):
        out += ["", f"  == {title} =="] + condition_table(result, w, ids)
        out += ["  differences (95% intervals: source chunks resampled "
                f"{s.bootstrap} times, with their questions; paired):"]
        out += difference_lines(result, ids, w, w, PAIRS)
        out += type_lines(result, w)
    if changed:
        out += ["", f"  == wording 1 -> 2, the {len(changed)} questions whose wording changed =="]
        out += [f"    {'condition':<{NAME_WIDTH + 2}} MRR 1  MRR 2   R@10 1  R@10 2"]
        for c in result.conditions:
            m1 = measures(result.ranks[(q, "1", c.key)] for q in changed)
            m2 = measures(result.ranks[(q, "2", c.key)] for q in changed)
            out.append(f"    {c.key} {c.name:<{NAME_WIDTH}} {m1['MRR']:6.3f} {m2['MRR']:6.3f}   "
                       f"{m1['R@10']:6.1f} {m2['R@10']:6.1f}")
        out += ["  change from wording 1 to 2 (95% intervals, paired):"]
        out += difference_lines(result, changed, "1", "2",
                                [(c.key, c.key, c.name) for c in result.conditions])
        same = {c.key: sum(1 for q in changed if (result.ranks[(q, "1", c.key)] <= 10)
                           == (result.ranks[(q, "2", c.key)] <= 10)) for c in result.conditions}
        out.append("    same top-10 outcome in both wordings: "
                   + ", ".join(f"{k} {v}/{len(changed)}" for k, v in same.items()))
    out += ["", f"  per question (rank of the first relevant chunk, wording 1; {TEXT} {ENHANCED_GLINKER}):"]
    for q in qs:
        out.append(f"    {q.id:<16} {result.ranks[(q.id, '1', TEXT)]:>6} "
                   f"{result.ranks[(q.id, '1', ENHANCED_GLINKER)]:>6}   {','.join(q.types)}")
    return out
