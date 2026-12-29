"""Linking: every mention gets an NCIt concept or NIL, by each of the four
approaches without an encoder, and the answers are scored on the gold set.

A mention -- "S. aureus" on a chunk -- is linked in three steps, named after
the layers of Knowledgator's GLinker framework:

**L2 · candidates.** The rule-based NCIt lookup of ``coverage`` and
``ontology``, keeping *every* concept any rule finds: the exact name, word
variants, the abbreviations the document defines, and for organisms the genus
abbreviation. With ``link.subspans`` also the shorter pieces of the mention
("S. aureus RN4220" offers *S. aureus*), which is how a strain links to its
species; with ``link.fuzzy`` also the names spelled most alike (character
trigrams) within the type's region of NCIt. Candidates that fit the entity
type come first; at most ``link.max_candidates``.

**L3 · disambiguation.** GLinker's linking model reads the mention in its
context (``link.context_words`` either side, within its block) and scores
each candidate from its name and definition (``link.template``), as
GLinker's own L3 does: GLiNER with the candidates as labels, restricted to
the given span. Every candidate gets its own score, so the rank of the right
one is known and every threshold can be applied afterwards. A mention glued
to its neighbour ("isoniazid16") is set apart by a space first, because
GLiNER drops a span that does not start and end on a word boundary.

**L0 · decision.** Each approach chooses differently among the same scored
candidates (``approaches``):

- **simple dictionary** (the baseline): only the exact NCIt names of the
  mention, the first of the right kind in NCIt code order;
- **simple GLinker**: the same exact names, GLinker's best score;
- **enhanced dictionary**: every candidate, sorted into the groups of the
  cascade (``enhanced_groups``), the lookup's first in the deciding group;
- **enhanced GLinker**: the same groups, GLinker's best score in the
  deciding group.

The GLinkers answer NIL when the best score is below ``link.nil_threshold``.
All four come from one run of the model. SapBERT and BioLORD add four more
approaches in ``link_encoders``.

Evaluation
----------

On the gold set, at two levels. The code calls a chunk a *page*.

- **page level, the headline**: per page, which concepts occur (and how
  often). Precision, recall and F1 of the concept sets, pooled over the
  pages, with a bootstrap interval over pages. Twice: from the gold spans
  (**linking alone**) and from the recognizer's mentions (**recognition and
  linking**).
- **mention level, the diagnosis**: each gold span linked with its gold
  type; accuracy per type, what each step adds, the NIL threshold sweep and
  where wrong answers come from.

The development split can be run as often as needed; the **test** split only
with ``final=True``, and only with the settings in ``FROZEN``.

Output: ``outputs/link/link_<split>.jsonl`` and ``link_<split>_recognized.jsonl``
hold chunk ids, offsets, types, candidates and scores -- no text. The test
split's report lists no single mention or chunk.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .coverage import abbreviation_pairs, load_records_by_id
from .gold import NIL, SPLITS, TYPES, Target, gold_dir, load_ontology, page_concepts
from .ner import load_ner, resolve_device
from .ontology import kb_normalize

ORGANISM = "microorganism"

# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LinkSettings:
    model: str
    revision: str
    template: str
    label_tokens: int
    context_words: int
    max_candidates: int
    subspans: bool
    fuzzy: int
    fuzzy_min: float
    kinds: tuple[tuple[str, tuple[str, ...]], ...]
    nil_threshold: float
    thresholds: tuple[float, ...]
    #: Recognized mentions are linked from this recognizer score on.
    #: Not in the fingerprint: it changes which mentions are linked, not a link.
    ner_floor: float = 0.0

    def fingerprint(self) -> str:
        """Everything that changes a link. The threshold does not: it is
        applied to the stored scores."""
        payload = json.dumps([self.model, self.revision, self.template, self.label_tokens,
                              self.context_words, self.max_candidates, self.subspans,
                              self.fuzzy, self.fuzzy_min, self.kinds])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def settings_from(cfg: Any) -> LinkSettings:
    def g(key: str) -> Any:
        return cfg.get("link", key)

    return LinkSettings(str(g("model")), str(g("revision") or ""), str(g("template")),
                        int(g("label_tokens")), int(g("context_words")),
                        int(g("max_candidates")), bool(g("subspans")),
                        int(g("fuzzy")), float(g("fuzzy_min")),
                        tuple((t, tuple(v)) for t, v in sorted(dict(g("kinds")).items())),
                        float(g("nil_threshold")), tuple(float(t) for t in g("thresholds")),
                        max(float(g("ner_floor")), float(cfg.get("ner", "threshold"))))


# --------------------------------------------------------------------------
# L2: candidates
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    concept: str
    #: The rule that found it: exact | variant | doc_abbrev | genus_abbrev |
    #: subspan (any rule, on a shorter piece of the mention) | fuzzy.
    source: str
    #: Whether it is of the kind the entity type asks for (Candidates.fits).
    fits: bool
    #: How alike, for fuzzy (trigram Dice).
    similarity: float | None = None


#: Every search the candidate step made, for the demonstration page: (source,
#: whole|piece, the string looked up, concepts found, similarities). It holds
#: document text -- it is never written, only shown.
SearchLog = list


#: Pieces never looked up on their own: they name nothing, or only a word of
#: the construction ("strain", "serovar"), and would only add noise.
_SUBSPAN_SKIP = {"strain", "strains", "serovar", "subsp", "subsp.", "var", "var.", "and",
                 "or", "of", "the", "a", "an", "in", "with", "und", "oder", "der", "die",
                 "das", "von", "mit", "spp", "spp.", "sp", "sp."}
#: A mention with more words than this is not cut into pieces (15 pieces at 6).
_SUBSPAN_MAX_WORDS = 6


def subspans_of(surface: str) -> list[str]:
    """The shorter word sequences of ``surface``, longest first, then left to
    right. "S. aureus strain COL" -> "S. aureus strain", "aureus strain COL",
    "S. aureus", ... Pieces that are only punctuation or digits, a single short
    lowercase word, or a construction word are left out."""
    words = surface.split()
    if len(words) < 2 or len(words) > _SUBSPAN_MAX_WORDS:
        return []
    out, seen = [], set()
    for n in range(len(words) - 1, 0, -1):
        for i in range(len(words) - n + 1):
            piece = " ".join(words[i:i + n])
            key = kb_normalize(piece)
            if not key or key in seen or not any(ch.isalpha() for ch in piece):
                continue
            letters = sum(ch.isalpha() for ch in piece)
            if n == 1 and (key in _SUBSPAN_SKIP or letters < 2
                           or (letters < 3 and not piece.isupper())):
                continue        # "S." of "S. aureus" alone names nothing (it matched "S Mouse")
            if all(w.casefold() in _SUBSPAN_SKIP for w in words[i:i + n]):
                continue
            seen.add(key)
            out.append(piece)
    return out


def _trigrams(key: str) -> set[str]:
    padded = f"  {key} "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


class FuzzyNames:
    """Names that are *spelled alike*, within one entity type's region.

    For what no rule can reach: another wording of the same name
    ("antimicrobial susceptibility testing" / *Microbial Susceptibility Test*),
    a Latin plural ("enterococci"), a class written as a plural
    ("beta-lactams" / *Beta-Lactam Antibiotic*), a method without NCIt's
    "Method" ("auramine staining"). Every name of every concept in the region
    is cut into character trigrams; a mention's trigrams are compared with
    each name's by the Dice coefficient, and the best ``k`` concepts above
    ``min_similarity`` are candidates. Restricted to the region the type fits, because spelling alone says nothing about kind: a fuzzy match is
    only worth offering among concepts of the right sort.
    """

    def __init__(self, index: Any, members: Iterable[str]) -> None:
        self.keys: list[str] = []
        self.concepts: list[str] = []
        self.sizes: list[int] = []
        self.postings: dict[str, list[int]] = defaultdict(list)
        names = index.names if hasattr(index, "names") else (lambda c: [index.preferred_name(c)])
        for c in sorted(members):
            for name in names(c) or [index.preferred_name(c) or ""]:
                key = kb_normalize(name)
                if len(key) < 3:
                    continue
                grams = _trigrams(key)
                i = len(self.keys)
                self.keys.append(key)
                self.concepts.append(c)
                self.sizes.append(len(grams))
                for g in grams:
                    self.postings[g].append(i)

    def __call__(self, surface: str, k: int, min_similarity: float) -> list[tuple[str, float]]:
        key = kb_normalize(surface)
        if len(key) < 3 or k <= 0:
            return []
        grams = _trigrams(key)
        overlap: Counter = Counter()
        for g in grams:
            for i in self.postings.get(g, ()):
                overlap[i] += 1
        best: dict[str, float] = {}
        for i, n in overlap.items():
            dice = 2 * n / (len(grams) + self.sizes[i])
            if dice >= min_similarity and dice > best.get(self.concepts[i], 0.0):
                best[self.concepts[i]] = dice
        return sorted(best.items(), key=lambda cs: (-cs[1], cs[0]))[:k]


class Candidates:
    """The candidate step, over the gold set's ontology (:class:`gold.Target`)."""

    def __init__(self, target: Target, max_candidates: int, subspans: bool,
                 fuzzy: int = 0, fuzzy_min: float = 0.5,
                 kinds: dict[str, Sequence[str]] | None = None) -> None:
        self.target = target
        self.kinds = {t: set(v) for t, v in (kinds or {}).items()}
        self.max_candidates = max_candidates
        self.subspans = subspans
        self.fuzzy = fuzzy
        self.fuzzy_min = fuzzy_min
        self._fuzzy: dict[str, FuzzyNames] = {}

    def _fuzzy_index(self, etype: str) -> FuzzyNames | None:
        members = self.target.fits.get(etype)
        if members is None:
            return None
        if etype not in self._fuzzy:
            self._fuzzy[etype] = FuzzyNames(self.target.lookup.index, members)
        return self._fuzzy[etype]

    def fits(self, concept: str, etype: str) -> bool:
        """Whether a concept is of the kind the entity type asks for: in the
        type's NCIt branch (``coverage.fit``), or of one of the
        semantic types the gold guidelines accept for it (``link.kinds``,
        docs/gold_guidelines.md section 4). The branch alone misses lab
        techniques NCIt files elsewhere -- MALDI-TOF, ELISA, SDS-PAGE are
        Laboratory Procedures outside *Intervention or Procedure*."""
        members = self.target.fits.get(etype)
        if members is None or concept in members:
            return True
        accepted = self.kinds.get(etype)
        if not accepted:
            return False
        kind = self.target.lookup.index.kind(concept)
        return any(k.strip() in accepted for k in kind.split("|"))

    def _lookup(self, etype: str):
        return self.target.organisms if etype == ORGANISM else self.target.lookup

    def __call__(self, surface: str, etype: str, doc_abbrevs: dict[str, str],
                 doc_genera: set[str], log: SearchLog | None = None) -> list[Candidate]:
        """The candidates for one mention: the dictionary rules on the whole
        mention and on its pieces, and the spelled-alike names. ``log``
        collects every search made."""
        lookup = self._lookup(etype)
        genera = doc_genera if etype == ORGANISM else None
        whole: dict[str, Candidate] = {}
        pieces: dict[str, Candidate] = {}
        spelled: list[Candidate] = []
        tried: list = []
        for hit in lookup.attempts(surface, doc_abbrevs, genera, tried):
            for c in hit.concepts:
                whole.setdefault(c, Candidate(c, hit.rule, self.fits(c, etype)))
        if log is not None:
            log += [(h.rule, "whole", h.query, list(h.concepts), None) for h in tried]
        if self.subspans:
            for piece in subspans_of(surface):
                tried = []
                for hit in lookup.attempts(piece, doc_abbrevs, genera, tried):
                    for c in hit.concepts:
                        if c not in whole:
                            pieces.setdefault(c, Candidate(c, "subspan", self.fits(c, etype)))
                if log is not None:
                    log += [(h.rule, "piece", h.query, list(h.concepts), None)
                            for h in tried if h.concepts]
        index = self._fuzzy_index(etype) if self.fuzzy else None
        if index is not None:
            alike = index(surface, self.fuzzy, self.fuzzy_min)
            for c, sim in alike:
                if c not in whole and c not in pieces:
                    spelled.append(Candidate(c, "fuzzy", True, round(sim, 3)))
            if log is not None:
                log.append(("fuzzy", "whole", surface, [c for c, _ in alike],
                            [round(x, 3) for _, x in alike]))
        # Whole-mention matches, then pieces, then spelled-alike names; within
        # the first two the fitting concepts first -- the recognizer's type as
        # a tie-breaker, as in the coverage step. Stable, so rule order is kept inside
        # each group. The spelled-alike ones keep a share of the places, so a
        # mention with many lexical matches still gets them.
        lexical = (sorted(whole.values(), key=lambda c: not c.fits)
                   + sorted(pieces.values(), key=lambda c: not c.fits))
        room = max(self.max_candidates - len(spelled), self.max_candidates // 2)
        return (lexical[:room] + spelled)[:self.max_candidates]

# --------------------------------------------------------------------------
# what the model reads: the mention in context, and each candidate as text
# --------------------------------------------------------------------------

_WORD = re.compile(r"\S+")


def context(text: str, start: int, end: int, lo: int, hi: int,
            words: int) -> tuple[str, int, int]:
    """(context, mention start, mention end): up to ``words`` words either
    side of ``text[start:end]``, inside ``[lo, hi)``.

    The mention is set apart from a neighbour it is glued to -- "isoniazid16",
    "rifampicin-resistant", "PCR." -- by a space. GLiNER cuts text into words
    and keeps a span only if it starts and ends on a word boundary; a mention
    inside a longer word would get no score at all.
    """
    left = list(_WORD.finditer(text, lo, start))
    a = left[-words].start() if len(left) >= words and words > 0 else lo
    right = list(_WORD.finditer(text, end, hi))
    z = right[words - 1].end() if len(right) >= words and words > 0 else hi
    if words == 0:
        a, z = start, end
    before, mention, after = text[a:start], text[start:end], text[end:z]
    before, after = before.lstrip(), after.rstrip()
    if before and not before[-1].isspace():
        before += " "
    if after and not after[0].isspace():
        after = " " + after
    return before + mention + after, len(before), len(before) + len(mention)


_EMPTY_BRACKETS = re.compile(r"\(\s*\)|\[\s*\]")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([:;,.])")


def label_text(index: Any, concept: str, template: str, max_aliases: int = 5) -> str:
    """One candidate as the model reads it, from ``link.template``. Empty
    fields and what is left of their separators are removed, so a concept
    without a definition is just its name."""
    name = index.preferred_name(concept) or concept
    names = index.names(concept) if hasattr(index, "names") else []
    aliases = [n for n in names if n.casefold() != name.casefold()][:max_aliases]
    fields = {"label": name, "description": index.definition(concept),
              "aliases": ", ".join(aliases), "kind": index.kind(concept)}
    text = template.format(**fields)
    text = _EMPTY_BRACKETS.sub("", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", " ".join(text.split()))
    return text.strip(" :;,-") or name


def labels_for(index: Any, concepts: Sequence[str], template: str) -> list[str]:
    """Label texts, made unique: GLiNER keys its output by label text, so two
    concepts that read alike (a name without a definition, twice) would
    collapse into one. The later one gets its code appended."""
    out, seen = [], set()
    for c in concepts:
        t = label_text(index, c, template)
        if t.casefold() in seen:
            t = f"{t} ({c})"
        seen.add(t.casefold())
        out.append(t)
    return out


# --------------------------------------------------------------------------
# L3: the model
# --------------------------------------------------------------------------

#: (context, mention start, mention end, labels) -> one score per label, or
#: None when the model returned nothing for the span (it did not align).
Scorer = Callable[[str, int, int, list[str]], "list[float] | None"]


def load_scorer(cfg: Any) -> tuple[Scorer, dict[str, str]]:
    """GLinker's linking model, loaded once."""
    import os

    import torch
    from gliner import GLiNER

    s = settings_from(cfg)
    device = resolve_device(str(cfg.get("link", "device")))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(0)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:  # noqa: BLE001
        pass
    kwargs = {"revision": s.revision} if s.revision else {}
    model = GLiNER.from_pretrained(s.model, max_length=512, **kwargs)
    model.eval()
    if device != "cpu":
        model = model.to(device)
    # The bi-encoder's label tokenizer may report an unbounded length; GLinker
    # sets it too (glinker/l3/component.py). Longer definitions are cut.
    tok = getattr(getattr(model, "data_processor", None), "labels_tokenizer", None)
    if tok is not None:
        tok.model_max_length = s.label_tokens

    batch = max(1, int(cfg.get("link", "label_batch")))
    # Hand the model the one span to score. Without it, a token-level GLiNER
    # at threshold 0 treats every word as a possible start and end, builds a
    # representation for every span of the context -- quadratic in its length
    # (0.85 s at 60 words, over 2 s at 120 on a desktop GPU) -- and only then
    # keeps the requested one. With ``span_idx`` it builds just that one: the
    # same scores to three decimals, about 0.15 s at 120 words. The word
    # indices come from the model's own word splitter -- the one GLiNER maps
    # spans with (punctuation marks are words of their own).
    splitter = model.data_processor.words_splitter
    max_width = int(getattr(model.config, "max_width", 12))
    # GLiNER cuts a context after this many words. Punctuation marks are words
    # of their own, so 60 words either side can run past it in a table or a
    # formula; a mention beyond the cut cannot be scored -- its word index
    # would point past the end ("index out of bounds", which on a GPU ends
    # the process).
    max_len = int(getattr(model.config, "max_len", 512))

    def span_inputs(ctx: str, a: int, z: int) -> dict[str, Any] | None:
        """The span's word indices for the model; {} to let GLiNER map the
        span itself; None when the span lies past the model's cut."""
        first = last = None
        for i, (_tok, s, e) in enumerate(splitter(ctx)):
            if s == a:
                first = i
            if e == z:
                last = i
                break
        if last is not None and last >= max_len:
            return None          # past the cut: scored as "the model returned nothing"
        if first is None or last is None or last < first or last - first + 1 > max_width:
            return {}            # the slow way: GLiNER's own mapping decides
        return {"span_idx": torch.tensor([[[first, last]]], device=model.device),
                "span_mask": torch.ones((1, 1), dtype=torch.bool, device=model.device)}

    # A candidate's text goes through the label encoder (DeBERTa-large, up to
    # 128 tokens) -- most of the time of a call. It does not depend on the
    # mention, and across a corpus the same concepts come up again and again,
    # so each label is encoded once and kept (``link.label_cache``); the model
    # then encodes only the mention's context. Checked on the
    # synthetic examples: the same scores to four decimals.
    cached: dict[str, Any] = {}
    use_cache = bool(cfg.get("link", "label_cache"))

    def label_vectors(labels: list[str]) -> Any:
        missing = [lab for lab in dict.fromkeys(labels) if lab not in cached]
        for i in range(0, len(missing), batch):
            chunk = missing[i:i + batch]
            tok = model.data_processor.labels_tokenizer(
                chunk, return_tensors="pt", truncation=True, padding=True).to(model.device)
            with torch.inference_mode():
                vecs = model.model.token_rep_layer.encode_labels(**tok)
            for lab, v in zip(chunk, vecs):
                cached[lab] = v
        return torch.stack([cached[lab] for lab in labels])

    def score(ctx: str, a: int, z: int, labels: list[str]) -> list[float] | None:
        if not labels:
            return []
        extra = span_inputs(ctx, a, z)
        if extra is None:
            return None
        best: dict[str, float] = {}
        # The model has no fusion between labels (fuse_layers False, no
        # post-fusion schema): each label's score is the same whatever else is
        # in the call -- checked, identical to four decimals. Without the
        # cache the candidates are scored a few at a time: small calls keep
        # every GPU call short (a display GPU's watchdog kills one that runs
        # over ~2 s) and within the 25 labels per call the model was trained
        # with. With it, one call per mention: only the context is encoded.
        step = len(labels) if use_cache else batch
        for i in range(0, len(labels), step):
            chunk = labels[i:i + step]
            kw = dict(extra)
            if use_cache:
                kw["labels_embeds"] = label_vectors(chunk)
            with torch.inference_mode():
                ents = model.inference([ctx], chunk, threshold=0.0,
                                       flat_ner=False, multi_label=True,
                                       input_spans=[[{"start": a, "end": z}]], **kw)[0]
            for e in ents:
                if e["start"] == a and e["end"] == z:
                    best[e["label"]] = max(best.get(e["label"], 0.0), float(e["score"]))
        if not best:
            return None
        return [round(best.get(lab, 0.0), 4) for lab in labels]

    contexts = max(1, int(cfg.get("link", "context_batch")))

    def score_batch(items: Sequence[tuple[str, int, int, list[str]]]) -> list[list[float] | None]:
        """Many mentions, fewer calls: mentions with the very same
        candidates -- the same name, again and again across a corpus -- are
        scored together, up to ``link.context_batch`` contexts per call. A
        label's score depends only on its own text and the mention (no
        fusion), so each mention gets the scores it gets alone -- checked on
        the synthetic examples. (Pooling *different* candidate lists would
        score every context against all of them: the model's word-by-label
        step grows with the product, and a display GPU's watchdog stops it.)
        Mentions whose span the word splitter does not map are scored alone,
        the slow way."""
        out: list[list[float] | None] = [[] if not it[3] else None for it in items]
        if not use_cache:
            return [score(*it) for it in items]
        groups: dict[tuple[str, ...], list[tuple[int, dict]]] = defaultdict(list)
        for k, (ctx, a, z, labels) in enumerate(items):
            if not labels:
                continue
            extra = span_inputs(ctx, a, z)
            if extra is None:
                continue                         # past the model's cut: stays None
            if extra:
                groups[tuple(labels)].append((k, extra))
            else:
                out[k] = score(ctx, a, z, labels)
        for labels, members in groups.items():
            vectors = label_vectors(list(labels))
            for i in range(0, len(members), contexts):
                part = members[i:i + contexts]
                kw = {"labels_embeds": vectors,
                      "span_idx": torch.cat([e["span_idx"] for _, e in part], dim=0),
                      "span_mask": torch.cat([e["span_mask"] for _, e in part], dim=0)}
                with torch.inference_mode():
                    found = model.inference([items[k][0] for k, _ in part], list(labels),
                                            threshold=0.0, flat_ner=False, multi_label=True,
                                            batch_size=len(part),
                                            input_spans=[[{"start": items[k][1], "end": items[k][2]}]
                                                         for k, _ in part], **kw)
                for (k, _), ents in zip(part, found):
                    _ctx, a, z, _labels = items[k]
                    best: dict[str, float] = {}
                    for e in ents:
                        if e["start"] == a and e["end"] == z:
                            best[e["label"]] = max(best.get(e["label"], 0.0), float(e["score"]))
                    out[k] = [round(best.get(lab, 0.0), 4) for lab in labels] if best else None
        return out

    score.model = model
    score.cache = cached
    score.batch = score_batch
    score.span_inputs = span_inputs
    info = {"device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "none",
            "torch": torch.__version__}
    try:
        import gliner
        info["gliner"] = gliner.__version__
    except Exception:  # noqa: BLE001
        pass
    return score, info


# --------------------------------------------------------------------------
# linking pages: gold pages, or synthetic passages
# --------------------------------------------------------------------------


@dataclass
class PageInput:
    """A page to link, from the gold set or the synthetic file. ``text`` is
    the whole document; offsets everywhere are into it."""
    page_id: str
    doc_id: str
    folder: str
    language: str
    text: str
    start: int
    end: int
    #: Sorted (start, end) of the document's blocks: a context never crosses one.
    blocks: list[tuple[int, int]]
    #: Gold mentions: start, end, type, concept_id, broader, mention_id.
    gold: list[dict[str, Any]]
    #: Recognized mentions on the page: (start, end, entity type), for the
    #: end-to-end evaluation. Empty when the recognizer has not run.
    recognized: list[tuple[int, int, str]] = field(default_factory=list)
    #: Surfaces of the document's organism mentions, for the genus context
    #: of the abbreviation rule.
    organism_surfaces: list[str] = field(default_factory=list)
    #: Which draw of the gold set the page came from; 1 for the first.
    batch: int = 1
    #: The recognizer's score of each recognized mention, keyed (start, end):
    #: for trying a stricter recognizer without running it again.
    recognized_scores: dict[tuple[int, int], float] = field(default_factory=dict)


def _bounds(page: PageInput, start: int) -> tuple[int, int]:
    """The block the mention is in, else the page."""
    starts = [b[0] for b in page.blocks]
    i = bisect_right(starts, start) - 1
    if i >= 0 and page.blocks[i][0] <= start < page.blocks[i][1]:
        return page.blocks[i]
    return page.start, page.end


@dataclass
class Prepared:
    """One mention before the model: what it reads and what it scores."""
    start: int
    end: int
    etype: str
    cands: list[Candidate]
    ctx: str
    a: int
    z: int
    labels: list[str]


def prepare_one(page: PageInput, start: int, end: int, etype: str, gen: Candidates,
                s: LinkSettings, abbrevs: dict[str, str], genera: set[str],
                log: SearchLog | None = None) -> Prepared:
    """The steps before the model: the candidates, the context, and the
    candidates as the model reads them."""
    surface = page.text[start:end]
    lo, hi = _bounds(page, start)
    ctx, a, z = context(page.text, start, end, lo, hi, s.context_words)
    cands = gen(surface, etype, abbrevs, genera, log)
    labels = labels_for(gen.target.lookup.index, [c.concept for c in cands], s.template)
    return Prepared(start, end, etype, cands, ctx, a, z, labels)


def link_one(page: PageInput, start: int, end: int, etype: str, gen: Candidates,
             scorer: Scorer | None, s: LinkSettings, abbrevs: dict[str, str],
             genera: set[str], log: SearchLog | None = None) -> dict[str, Any]:
    """One mention: its candidates, their scores and the best one. No text in
    the result (``log`` is the caller's)."""
    p = prepare_one(page, start, end, etype, gen, s, abbrevs, genera, log)
    scores = scorer(p.ctx, p.a, p.z, p.labels) if scorer is not None and p.cands else None
    return finish_one(page, p, scores, scored=scorer is not None)


def finish_one(page: PageInput, p: Prepared, scores: list[float] | None,
               scored: bool = True) -> dict[str, Any]:
    """The row of one mention, from its preparation and the model's scores
    (None: no model, no candidates, or the model returned nothing)."""
    start, end, etype, cands = p.start, p.end, p.etype, p.cands
    aligned = not (scored and cands and scores is None)
    order = list(enumerate(cands))                     # the lookup's own order, kept
    if scores is None:
        ranked = [(i, c, None) for i, c in order]
    else:
        ranked = sorted(((i, c, sc) for (i, c), sc in zip(order, scores)),
                        key=lambda ics: -ics[2])             # stable: lookup order on ties
    best, best_score = ((ranked[0][1].concept, ranked[0][2]) if ranked and scores is not None
                        else (NIL, 0.0))
    # [concept, source, fits, score, similarity, place in the lookup's order]
    return {"page_id": page.page_id, "doc_id": page.doc_id, "folder": page.folder,
            "language": page.language, "start": start, "end": end, "type": etype,
            "best": best, "best_score": best_score, "aligned": aligned,
            "candidates": [[c.concept, c.source, c.fits, sc, c.similarity, i]
                           for i, c, sc in ranked]}


def link_pages(pages: Iterable[PageInput], target: Target, scorer: Scorer | None,
               s: LinkSettings, progress: bool = False) -> tuple[list[dict], list[dict]]:
    """(gold rows, recognized rows). A gold row is a gold mention linked with
    its gold span and type; a recognized row is a recognizer mention linked."""
    gen = Candidates(target, s.max_candidates, s.subspans, s.fuzzy, s.fuzzy_min, dict(s.kinds))
    rows, rec_rows = [], []
    pages = list(pages)
    t0 = time.time()
    for k, page in enumerate(pages, 1):
        abbrevs = abbreviation_pairs(page.text)
        genera = target.organisms.genera(page.organism_surfaces)
        for m in page.gold:
            row = link_one(page, m["start"], m["end"], m["type"], gen, scorer, s, abbrevs, genera)
            row.update({"mention_id": m.get("mention_id") or f"@{m['start'] - page.start}",
                        "gold": m["concept_id"], "broader": bool(m.get("broader"))})
            rows.append(row)
        for a, z, etype in page.recognized:
            row = link_one(page, a, z, etype, gen, scorer, s, abbrevs, genera)
            if (a, z) in page.recognized_scores:
                row["ner_score"] = page.recognized_scores[(a, z)]
            rec_rows.append(row)
        if progress:
            print(f"  [{k}/{len(pages)}] {page.page_id}: {len(page.gold)} gold, "
                  f"{len(page.recognized)} recognized ({time.time() - t0:.0f}s)",
                  file=sys.stderr, flush=True)
    return rows, rec_rows


# --------------------------------------------------------------------------
# the gold set
# --------------------------------------------------------------------------


def link_dir(cfg: Any) -> Path:
    return Path(cfg.work_root) / "outputs" / "link"


def gold_path(cfg: Any, split: str) -> Path:
    return gold_dir(cfg) / f"gold_{split}.jsonl"


class TestSplitLocked(RuntimeError):
    """The test split is scored once, at the end."""


class NotFrozen(RuntimeError):
    """The settings differ from those frozen for the test run."""


#: What the single test run must find: the fingerprint of the linking
#: settings (the candidates and the model), the NIL threshold and the
#: recognizer floor -- the settings of the thesis.
FROZEN: dict[str, Any] = {
    "fingerprint": "120aaff5291e",
    "nil_threshold": 0.5,
    "ner_floor": 0.6,
}


def frozen_problems(s: "LinkSettings") -> list[str]:
    """How the settings in force differ from ``FROZEN``; empty when they are
    the frozen ones."""
    now = {"fingerprint": s.fingerprint(), "nil_threshold": s.nil_threshold,
           "ner_floor": s.ner_floor}
    return [f"{k}: {now[k]!r}, frozen {v!r}" for k, v in FROZEN.items() if now[k] != v]


def gold_pages(cfg: Any, split: str, with_recognized: bool = True) -> list[PageInput]:
    """The gold pages of one split, with the document text in memory."""
    path = gold_path(cfg, split)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: the gold set of the {split} split "
                                "(see the README, 'The gold set')")
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    records = load_records_by_id(cfg)
    types = cfg.get("ner", "types")
    floor = settings_from(cfg).ner_floor
    wanted = {d["doc_id"] for d in lines}
    ner = ({d["doc_id"]: d["mentions"] for d in load_ner(cfg) if d["doc_id"] in wanted}
           if with_recognized else {})
    pages = []
    for d in lines:
        rec = records[d["doc_id"]]
        doc = ner.get(d["doc_id"], [])
        on_page = [(a, z, types[label], score) for _b, a, z, label, score in doc
                   if types.get(label) in TYPES and score >= floor
                   and a >= d["start"] and z <= d["end"]]
        recognized = sorted((a, z, etype) for a, z, etype, _s in on_page)
        scores: dict[tuple[int, int], float] = {}
        for a, z, _t, score in on_page:
            scores[(a, z)] = max(scores.get((a, z), 0.0), float(score))
        organisms = [rec.text[a:z] for _b, a, z, label, _s in doc if types.get(label) == ORGANISM]
        organisms += [rec.text[m["start"]:m["end"]] for m in d["mentions"] if m["type"] == ORGANISM]
        pages.append(PageInput(d["page_id"], d["doc_id"], d["folder"], d.get("language", ""),
                               rec.text, d["start"], d["end"],
                               sorted((b.start, b.end) for b in rec.blocks),
                               d["mentions"], recognized, organisms, int(d.get("batch", 1)),
                               scores))
    return pages


@dataclass
class LinkResult:
    split: str
    rows: list[dict[str, Any]]
    recognized: list[dict[str, Any]]
    gold_by_page: dict[str, list[dict[str, Any]]]
    settings: LinkSettings
    info: dict[str, str] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)
    #: page id -> folder, language, batch: the groups of the page-level report.
    pages: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Where the rows come from, when not from a run just made (``stored_result``).
    source: str = ""


def _page_meta(pages: Iterable[PageInput]) -> dict[str, dict[str, Any]]:
    return {p.page_id: {"folder": p.folder, "language": p.language, "batch": p.batch}
            for p in pages}


def run_link(cfg: Any, split: str = "dev", scorer: Scorer | None = None,
             target: Target | None = None, final: bool = False,
             progress: bool = True) -> LinkResult:
    """Link the gold mentions (and the recognized ones) of one split.

    ``scorer`` None loads GLinker's model; pass a function for tests. The
    test split needs ``final=True``: it is scored once, when the linker is
    finished.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "test" and not final:
        raise TestSplitLocked(
            "The test split is scored once, when the linker is finished: tuning on "
            "it would inflate the result. Develop on 'dev'. The final run needs --final.")
    s = settings_from(cfg)
    if final and frozen_problems(s):
        raise NotFrozen("The settings in force are not the ones frozen for the test run: "
                        + "; ".join(frozen_problems(s)))
    info: dict[str, str] = {}
    if scorer is None:
        scorer, info = load_scorer(cfg)
    target = target or load_ontology(cfg)
    pages = gold_pages(cfg, split)
    rows, rec_rows = link_pages(pages, target, scorer, s, progress=progress)
    result = LinkResult(split, rows, rec_rows, {p.page_id: p.gold for p in pages}, s, info,
                        pages=_page_meta(pages))
    result.names = concept_names(target, rows + rec_rows)
    return result


def concept_names(target: Target, rows: Iterable[dict[str, Any]]) -> dict[str, str]:
    index = target.lookup.index
    ids = set()
    for r in rows:
        ids.update(x for x in (r.get("gold"), r.get("best")) if x and x != NIL)
        ids.update(c[0] for c in r.get("candidates", ()))
    return {c: index.preferred_name(c) or "" for c in ids}


def write_links(cfg: Any, result: LinkResult) -> list[Path]:
    """``link_<split>.jsonl`` (gold mentions) and ``link_<split>_recognized.jsonl``:
    offsets and ids only."""
    out = link_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, rows in ((f"link_{result.split}.jsonl", result.rows),
                       (f"link_{result.split}_recognized.jsonl", result.recognized)):
        path = out / name
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps({**r, "settings": result.settings.fingerprint()}) + "\n")
        paths.append(path)
    return paths


def stored_result(cfg: Any, split: str = "dev", target: Target | None = None,
                  final: bool = False) -> LinkResult:
    """The last run of a split, read back from ``link_<split>.jsonl`` and
    ``link_<split>_recognized.jsonl`` -- no model and no linking. For answers
    computed from the stored scores after the run, such as the simple answers
    of the four approaches. The rows must carry the settings in force; the test
    split needs ``final=True``, as for ``run_link``."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "test" and not final:
        raise TestSplitLocked("Reading the test run back is part of the final analysis: set "
                              "--final. It links nothing; the rows are those of the single "
                              "test run.")
    s = settings_from(cfg)
    out = link_dir(cfg)

    def read(name: str) -> list[dict[str, Any]]:
        path = out / name
        if not path.exists():
            raise FileNotFoundError(f"{name} not found: run the link step with --split {split} first")
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

    rows, rec = read(f"link_{split}.jsonl"), read(f"link_{split}_recognized.jsonl")
    made = {r.get("settings") for r in rows + rec}
    if made != {s.fingerprint()}:
        raise NotFrozen(f"the stored rows were made with the settings {sorted(map(str, made))}, "
                        f"not the ones in force ({s.fingerprint()})")
    below = [r for r in rec if r.get("ner_score", 1.0) < s.ner_floor]
    rec = [r for r in rec if r.get("ner_score", 1.0) >= s.ner_floor]
    pages = gold_pages(cfg, split)
    target = target or load_ontology(cfg)
    result = LinkResult(split, rows, rec, {p.page_id: p.gold for p in pages}, s,
                        pages=_page_meta(pages))
    result.names = concept_names(target, rows + rec)
    result.source = (f"rows read back from the stored run (link_{split}.jsonl), not linked again"
                     + (f"; {len(below)} recognized mentions below the recognizer floor left out"
                        if below else ""))
    return result


# --------------------------------------------------------------------------
# the decision: how each approach chooses among the candidates
# --------------------------------------------------------------------------

#: The candidate search of the enhanced approaches in words, for reports.
SEARCH = "the dictionary on the whole mention and on its pieces, and spelled-alike names"

#: The sources that match the whole mention, in the order the cascade trusts them.
WHOLE_SOURCES = ("exact", "variant", "doc_abbrev", "genus_abbrev")

#: The cascade uses a spelled-alike name only from this similarity on (the
#: candidate search keeps them from ``link.fuzzy_min``).
CASCADE_FUZZY_MIN = 0.6

#: The cascade in one line, for reports.
CASCADE = ("a fitting dictionary match for the whole mention, from the first rule that found "
           "one; else a fitting piece of the mention; else a fitting spelled-alike name "
           f"(similarity >= {CASCADE_FUZZY_MIN})")

#: A group of the decision: (name, its candidates, best-scored first). A
#: candidate is [concept, source, fits, score, similarity, place in the
#: lookup's order].
Groups = list[tuple[str, list[list]]]


def enhanced_groups(row: dict[str, Any]) -> Groups:
    """The cascade of the enhanced approaches, in the order tried:

    1. the dictionary matches for the whole mention that fit the type, and
       among them only those of the first rule that found any (an exact name
       before a word variant, before the document's abbreviation, before a
       genus abbreviation);
    2. the pieces of the mention that fit the type;
    3. the spelled-alike names that fit the type, from ``CASCADE_FUZZY_MIN``.

    The first group that holds any candidate decides; a candidate that does
    not fit the type is never the answer."""
    cands = [c for c in row["candidates"]
             if not (c[1] == "fuzzy" and (c[4] or 0) < CASCADE_FUZZY_MIN)]
    first = [c for c in cands if c[1] in WHOLE_SOURCES and c[2]]
    if first:
        rule = min(WHOLE_SOURCES.index(c[1]) for c in first)
        first = [c for c in first if c[1] == WHOLE_SOURCES[rule]]
    rest = [c for c in cands if c[1] not in WHOLE_SOURCES and c[2]]
    return [("a dictionary match for the whole mention, of the right kind, from the first "
             "rule that found one", first),
            ("a piece of the mention, of the right kind", [c for c in rest if c[1] != "fuzzy"]),
            (f"a spelled-alike name (similarity >= {CASCADE_FUZZY_MIN}), of the right kind",
             [c for c in rest if c[1] == "fuzzy"])]


def simple_groups(row: dict[str, Any]) -> Groups:
    """The candidates of the simple approaches: only the exact NCIt names of
    the whole mention, those of the right kind first, else any kind."""
    exact = [c for c in row["candidates"] if c[1] == "exact"]
    return [("an exact NCIt name of the mention, of the right kind", [c for c in exact if c[2]]),
            ("an exact NCIt name of the mention, of any kind", exact)]


def deciding(groups: Groups) -> list[list]:
    """The first group that holds any candidate, best-scored first."""
    return next((g for _name, g in groups if g), [])


def by_model(groups: Groups, threshold: float) -> str:
    """GLinker's choice: the best-scored candidate of the deciding group, or
    NIL when its score is below the threshold (or the model gave none)."""
    pool = deciding(groups)
    if not pool or pool[0][3] is None:
        return NIL
    return pool[0][0] if pool[0][3] >= threshold else NIL


def by_order(groups: Groups) -> str:
    """The dictionary's choice: the candidate of the deciding group that the
    lookup put first -- whole-mention matches in rule order (and the exact
    names in NCIt code order), then pieces, then spelled-alike names by
    similarity. No scores, so no NIL threshold: NIL only without candidates."""
    pool = deciding(groups)
    return min(pool, key=lambda c: c[5])[0] if pool else NIL


def gold_rank(row: dict[str, Any]) -> int | None:
    """1-based rank of the gold concept among the scored candidates."""
    for i, c in enumerate(row["candidates"], 1):
        if c[0] == row["gold"]:
            return i
    return None


#: The four approaches without an encoder, named as in the thesis.
SIMPLE_DICTIONARY = "simple dictionary"
SIMPLE_GLINKER = "simple GLinker"
ENHANCED_DICTIONARY = "enhanced dictionary"
ENHANCED_GLINKER = "enhanced GLinker"

#: Each approach in one line, for reports.
ANSWERS = {
    SIMPLE_DICTIONARY: "the baseline: the exact NCIt names of the mention, the first of the right kind",
    SIMPLE_GLINKER: "the same exact names, GLinker's best score; NIL below the threshold",
    ENHANCED_DICTIONARY: "the enhanced search and the cascade; the lookup's first candidate",
    ENHANCED_GLINKER: "the enhanced search and the cascade; GLinker's best score, NIL below the threshold",
}

#: Short names for table columns.
SHORT = {SIMPLE_DICTIONARY: "simple dict", SIMPLE_GLINKER: "simple GLinker",
         ENHANCED_DICTIONARY: "enh. dict", ENHANCED_GLINKER: "enh. GLinker"}

#: The differences the report gives intervals for: (later, earlier, what it measures).
PAIRS = [
    (ENHANCED_GLINKER, SIMPLE_DICTIONARY, "enhanced GLinker against the baseline"),
    (SIMPLE_GLINKER, SIMPLE_DICTIONARY, "GLinker's model, simple candidates"),
    (ENHANCED_GLINKER, ENHANCED_DICTIONARY, "GLinker's model, enhanced candidates"),
    (ENHANCED_DICTIONARY, SIMPLE_DICTIONARY, "the enhancements, dictionary"),
    (ENHANCED_GLINKER, SIMPLE_GLINKER, "the enhancements, GLinker"),
]

#: Approach -> (its groups, whether the model chooses).
_HOW = {SIMPLE_DICTIONARY: (simple_groups, False), SIMPLE_GLINKER: (simple_groups, True),
        ENHANCED_DICTIONARY: (enhanced_groups, False), ENHANCED_GLINKER: (enhanced_groups, True)}


def answer(name: str, row: dict[str, Any], threshold: float) -> str:
    """One approach's answer for a linked mention, from its stored candidates
    and scores. The dictionaries ignore the threshold."""
    groups, model = _HOW[name]
    return by_model(groups(row), threshold) if model else by_order(groups(row))


def approaches() -> list[tuple[str, Callable[[dict, float], str]]]:
    """(name, answer at a threshold) of the four approaches without an
    encoder, in the order of the reports. All four come from one run: the
    model scores every candidate once, the dictionaries need no scores."""
    return [(name, lambda r, t, name=name: answer(name, r, t)) for name in _HOW]


# --------------------------------------------------------------------------
# page level: which concepts occur on a page, and how often
# --------------------------------------------------------------------------

#: Resamples of pages for the bootstrap intervals.
BOOTSTRAP = 1000


@dataclass
class PageCounts:
    """One page under one approach: the concept sets compared, and the same with
    counts (a concept the gold set has 3 times and the approach 2 times is 2 hits)."""
    tp: int = 0
    fp: int = 0
    fn: int = 0
    hit: int = 0
    pred: int = 0
    gold: int = 0

    def __add__(self, o: "PageCounts") -> "PageCounts":
        return PageCounts(self.tp + o.tp, self.fp + o.fp, self.fn + o.fn,
                          self.hit + o.hit, self.pred + o.pred, self.gold + o.gold)

    @property
    def exact(self) -> bool:
        """The page's concept set is exactly right."""
        return self.fp == 0 and self.fn == 0


def compare(gold: Counter, pred: Counter, types: Iterable[str] | None = None) -> PageCounts:
    """Two pages' concepts, keyed (type, concept), compared -- for some types only."""
    keep = set(types) if types is not None else None
    g = {k for k in gold if keep is None or k[0] in keep}
    p = {k for k in pred if keep is None or k[0] in keep}
    both = g & p
    return PageCounts(len(both), len(p - g), len(g - p),
                      sum(min(gold[k], pred[k]) for k in both),
                      sum(pred[k] for k in p), sum(gold[k] for k in g))


def _rate(k: int, n: int) -> float:
    return k / n if n else 0.0


def _f1(c: PageCounts) -> float:
    return _rate(2 * c.tp, 2 * c.tp + c.fp + c.fn)


def _f1_counts(c: PageCounts) -> float:
    return _rate(2 * c.hit, c.pred + c.gold)


def _total(cs: Iterable[PageCounts]) -> PageCounts:
    out = PageCounts()
    for c in cs:
        out = out + c
    return out


def _interval(values: list[float]) -> tuple[float, float]:
    v = sorted(values)
    return v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))]


def bootstrap(per_approach: dict[str, list[PageCounts]], n: int = BOOTSTRAP, seed: int = 0
              ) -> tuple[dict[str, tuple[float, float]], dict[tuple[str, str], tuple[float, float]]]:
    """95% intervals of each approach's pooled F1, and of every later approach's F1
    minus every earlier one's, keyed (later, earlier): pages drawn with
    replacement, the same draw for every approach (paired). Pages, not mentions,
    are the unit drawn -- a page's mentions are not independent of each
    other. The draws do not depend on how many approaches there are."""
    names = list(per_approach)
    k = len(per_approach[names[0]]) if names else 0
    if k == 0:
        return {}, {}
    pairs = [(b, a) for i, a in enumerate(names) for b in names[i + 1:]]
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {a: [] for a in names}
    diffs: dict[tuple[str, str], list[float]] = {p: [] for p in pairs}
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        f = {a: _f1(_total(per_approach[a][i] for i in idx)) for a in names}
        for a in names:
            draws[a].append(f[a])
        for b, a in pairs:
            diffs[(b, a)].append(f[b] - f[a])
    return ({a: _interval(v) for a, v in draws.items()},
            {p: _interval(v) for p, v in diffs.items()})


def page_sets(result: "LinkResult", rows: Sequence[dict[str, Any]],
              answer: Callable[[dict], str]) -> dict[str, tuple[Counter, Counter]]:
    """Every page of the split -> (its concepts, its unlinkable mentions per
    type), from linked rows and an approach's answer."""
    by_page: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_page[r["page_id"]].append(r)
    return {pid: page_concepts((r["type"], answer(r)) for r in by_page.get(pid, []))
            for pid in result.gold_by_page}


def gold_sets(result: "LinkResult") -> dict[str, tuple[Counter, Counter]]:
    return {pid: page_concepts((m["type"], m["concept_id"]) for m in ms)
            for pid, ms in result.gold_by_page.items()}


#: The two ways the page level is scored: the rows linked, in words.
PAGE_SOURCES = {
    "gold spans": "linking alone: the gold spans and types linked",
    "recognized": "recognition + linking: the recognizer's mentions linked",
}


def page_scores(result: "LinkResult", source: str, threshold: float | None = None,
                types: Iterable[str] | None = None) -> dict[str, list[PageCounts]]:
    """approach -> one PageCounts per page of the split, in page order."""
    s = result.settings
    t = s.nil_threshold if threshold is None else threshold
    rows = result.rows if source == "gold spans" else result.recognized
    gold = gold_sets(result)
    out = {}
    for name, f in approaches():
        pred = page_sets(result, rows, lambda r, f=f: f(r, t))
        out[name] = [compare(gold[pid][0], pred[pid][0], types) for pid in result.gold_by_page]
    return out


def _cells(c: PageCounts) -> str:
    return (f"{100 * _rate(c.tp, c.tp + c.fp):6.1f}{100 * _rate(c.tp, c.tp + c.fn):6.1f}"
            f"{100 * _f1(c):6.1f}")


def _count_cells(c: PageCounts) -> str:
    return (f"{100 * _rate(c.hit, c.pred):6.1f}{100 * _rate(c.hit, c.gold):6.1f}"
            f"{100 * _f1_counts(c):6.1f}")


def _group_cell(c: PageCounts) -> str:
    """F1 of a group of pages; for a group without any gold concept (the
    safety data sheets can be one) F1 is always 0, right or wrong, so the
    concepts the approach added are shown instead."""
    if c.tp + c.fn == 0:
        return f"{f'{c.fp} added':>15}"
    return f"{100 * _f1(c):15.1f}"


def page_level_lines(result: "LinkResult", source: str = "gold spans") -> list[str]:
    """The headline: per page, the set of concepts that occur on it,
    compared with the gold set's -- precision, recall and F1 pooled over the
    pages, with a 95% bootstrap interval over pages; the same counting how
    often each concept occurs; the pages whose set is exactly right; F1 per
    type, folder, language and batch; and the unlinkable (NIL) mentions."""
    s = result.settings
    t = s.nil_threshold
    rows = result.rows if source == "gold spans" else result.recognized
    title = f"page level, {PAGE_SOURCES[source]}"
    if source == "recognized" and not rows:
        return [f"{title}: no recognized mentions (run the ner step first)"]
    pids = list(result.gold_by_page)
    gold = gold_sets(result)
    n_pairs = sum(len(g[0]) for g in gold.values())
    n_mentions = sum(sum(g[0].values()) for g in gold.values())
    n_unl = sum(sum(g[1].values()) for g in gold.values())
    lines = [f"{title}, NIL threshold {t}:",
             f"  {len(pids)} pages; gold: {n_pairs} concepts on pages (a concept counted once "
             f"per page), from {n_mentions} mentions; {n_unl} unlinkable (NIL) mentions"]
    if not pids:
        return lines
    scores = page_scores(result, source)
    ci, diffs = bootstrap(scores)
    lines.append(f"  {'':<21}{'-- concept sets --':>18}{'':<17}  {'-- with counts --':>18}")
    lines.append(f"  {'answer':<21}{'P':>6}{'R':>6}{'F1':>6}{'F1 95% interval':>17}  "
                 f"{'P':>6}{'R':>6}{'F1':>6}   pages exactly right")
    for name, per_page in scores.items():
        tot = _total(per_page)
        lo, hi = ci[name]
        lines.append(f"  {name:<21}{_cells(tot)}   [{100 * lo:5.1f}, {100 * hi:5.1f}]  "
                     f"{_count_cells(tot)}   {sum(c.exact for c in per_page)}/{len(per_page)}")
    pairs = [p for p in PAIRS if (p[0], p[1]) in diffs] or [(b, a, "") for b, a in diffs]
    for b, a, what in pairs:
        lo, hi = diffs[(b, a)]
        delta = _f1(_total(scores[b])) - _f1(_total(scores[a]))
        label = f"{b} - {a}:"
        lines.append(f"  {label:<41}F1 {100 * delta:+5.1f} points, "
                     f"95% interval [{100 * lo:+5.1f}, {100 * hi:+5.1f}]" + (f"  {what}" if what else ""))
    if diffs:
        lines.append(f"  (intervals: pages resampled {BOOTSTRAP} times, paired)")
    # F1 of the sets, by type and by page group
    approach_names = list(scores)
    head = "".join(f"{SHORT.get(a, a):>15}" for a in approach_names)
    lines.append(f"  F1 of the concept sets by group:{'':<6}{'gold':>6}{head}")
    for ty in TYPES:
        sub = page_scores(result, source, types=[ty])
        n = sum(1 for g in gold.values() for k in g[0] if k[0] == ty)
        if n:
            lines.append(f"    {ty:<35}{n:>6}" + "".join(f"{100 * _f1(_total(sub[a])):15.1f}"
                                                         for a in approach_names))
    empty = False
    for dim in ("folder", "language", "batch"):
        values = sorted({str(result.pages.get(pid, {}).get(dim, "")) for pid in pids})
        if len(values) < 2:
            continue
        for v in values:
            idx = [i for i, pid in enumerate(pids) if str(result.pages.get(pid, {}).get(dim, "")) == v]
            n = sum(len(gold[pids[i]][0]) for i in idx)
            label = f"{dim} {v or '(none)'} ({len(idx)} pages)"
            lines.append(f"    {label:<35}{n:>6}" + "".join(
                _group_cell(_total(scores[a][i] for i in idx)) for a in approach_names))
            empty = empty or n == 0
    if empty:
        lines.append("    (a group without gold concepts: the concepts each approach added there, "
                     "instead of F1)")
    nil_answers = []
    for name, f in approaches():
        pred = page_sets(result, rows, lambda r, f=f: f(r, t))
        nil_answers.append(f"{name} {sum(sum(p[1].values()) for p in pred.values())}")
    lines.append(f"  unlinkable (NIL) mentions: gold {n_unl}; answered NIL: " + ", ".join(nil_answers))
    return lines + type_prf_lines(result, source)


def type_prf_lines(result: "LinkResult", source: str = "gold spans") -> list[str]:
    """Precision and recall by entity type: the headline measure for one
    type at a time -- the concept sets of that type, pooled over the pages --
    for each approach, with the F1 interval and enhanced GLinker against the
    baseline, pages resampled as for the headline."""
    gold = gold_sets(result)
    later, earlier, _what = PAIRS[0]
    lines = ["  precision and recall by entity type (concept sets of the type, pooled over the pages):",
             f"    {'type (gold concepts)':<26}{'answer':<21}{'P':>6}{'R':>6}{'F1':>6}"
             f"{'F1 95% interval':>17}"]
    for ty in TYPES:
        n = sum(1 for g in gold.values() for k in g[0] if k[0] == ty)
        if not n:
            continue
        sub = page_scores(result, source, types=[ty])
        ci, diffs = bootstrap(sub)
        for i, (name, per_page) in enumerate(sub.items()):
            lo, hi = ci[name]
            label = f"{ty} ({n})" if i == 0 else ""
            lines.append(f"    {label:<26}{name:<21}{_cells(_total(per_page))}   "
                         f"[{100 * lo:5.1f}, {100 * hi:5.1f}]")
        if (later, earlier) in diffs:
            lo, hi = diffs[(later, earlier)]
            delta = _f1(_total(sub[later])) - _f1(_total(sub[earlier]))
            lines.append(f"    {'':<26}{later} - {earlier}: F1 {100 * delta:+5.1f} points, "
                         f"95% interval [{100 * lo:+5.1f}, {100 * hi:+5.1f}]")
    return lines


def page_table_lines(result: "LinkResult") -> list[str]:
    """Every page on its own: per approach the concepts found, missed and
    added, and the page's F1 -- linking alone, and with the recognizer's
    mentions. Not for the test split, whose report lists no single page."""
    if result.split == "test":
        return []
    alone = page_scores(result, "gold spans")
    rec = page_scores(result, "recognized") if result.recognized else None
    names = list(alone)
    lines = ["per page, linking alone (found/missed/added F1)"
             + ("; and the F1 with the recognizer's mentions, in the same order:" if rec else ":"),
             f"  {'page':<14}{'folder':<20}{'gold':>5}" + "".join(f"{SHORT.get(n, n):>17}" for n in names)
             + ("   F1 with the recognizer" if rec else "")]
    pids = list(result.gold_by_page)

    def f1(c: PageCounts) -> str:
        return f"{100 * _f1(c):5.1f}" if c.tp + c.fp + c.fn else "    -"

    def cell(c: PageCounts) -> str:
        return f"{c.tp:>2}/{c.fn:>2}/{c.fp:>2} {f1(c)}"

    for i, pid in enumerate(pids):
        d = alone[names[0]][i]
        folder = str(result.pages.get(pid, {}).get("folder", ""))[:19]
        line = f"  {pid:<14}{folder:<20}{d.tp + d.fn:>5}" + "".join(
            f"{cell(alone[n][i]):>17}" for n in names)
        if rec:
            line += "   " + " ".join(f1(rec[n][i]) for n in names)
        lines.append(line)
    return lines


def page_detail_lines(result: "LinkResult", limit: int = 40) -> list[str]:
    """Per page, linking alone: the concepts each approach missed and added, by
    NCIt id and name -- never the document's words. Not for the test split."""
    if result.split == "test":
        return ["(the test split's report lists no single page)"]
    s, n = result.settings, result.names
    gold = gold_sets(result)
    preds = {name: page_sets(result, result.rows, lambda r, f=f: f(r, s.nil_threshold))
             for name, f in approaches()}
    lines = ["concepts missed (-) and added (+) per page, linking alone:"]
    shown = 0
    for pid in result.gold_by_page:
        g = set(gold[pid][0])
        parts = []
        for name, pred in preds.items():
            p = set(pred[pid][0])
            miss, extra = sorted(g - p), sorted(p - g)
            if miss or extra:
                parts.append(f"{name}: " + " ".join(
                    [f"-{c} {n.get(c, '')[:22]!r}" for _t, c in miss]
                    + [f"+{c} {n.get(c, '')[:22]!r}" for _t, c in extra]))
        if parts:
            shown += 1
            if shown <= limit:
                lines.append(f"  {pid:<14} gold {len(g):>3} | " + " | ".join(parts))
    if shown > limit:
        lines.append(f"  ... {shown - limit} more pages")
    if not shown:
        lines.append("  none: every page's set is right under every answer")
    return lines


# --------------------------------------------------------------------------
# mention level: the diagnosis
# --------------------------------------------------------------------------


def contribution_lines(rows: Sequence[dict[str, Any]], s: LinkSettings) -> list[str]:
    """What each step between the four approaches adds, mention by mention,
    at the configured threshold: the model at both levels, and the
    enhancements for both ways of choosing. A step 'fixes' a mention it gets
    right that the step before got wrong, and 'breaks' the reverse."""
    t = s.nil_threshold
    sd, sg, ed, eg = ((SHORT[name], lambda r, name=name: answer(name, r, t))
                      for name in (SIMPLE_DICTIONARY, SIMPLE_GLINKER, ENHANCED_DICTIONARY,
                                   ENHANCED_GLINKER))
    steps = [(sd, sg, "GLinker's model, simple candidates"),
             (ed, eg, "GLinker's model, enhanced candidates"),
             (sd, ed, "the enhancements, dictionary"),
             (sg, eg, "the enhancements, GLinker")]
    lines = [f"what each step adds (NIL threshold {t}):"]
    n = len(rows)
    for (a_name, a), (b_name, b), what in steps:
        changed = [r for r in rows if a(r) != b(r)]
        fixed = sum(1 for r in changed if b(r) == r["gold"])
        broke = sum(1 for r in changed if a(r) == r["gold"])
        ka, _ = _acc(rows, a)
        kb, _ = _acc(rows, b)
        lines.append(f"  {a_name + ' -> ' + b_name + ':':<32}{_pct(ka, n)} -> {_pct(kb, n)}   "
                     f"changed {len(changed):>3}: fixed {fixed:>3}, broke {broke:>3}, "
                     f"wrong either way {len(changed) - fixed - broke:>3}   {what}")
    return lines


def choice_lines(rows: Sequence[dict[str, Any]], s: LinkSettings) -> list[str]:
    """How often GLinker's model has a choice at all on the enhanced
    candidates: why the enhanced dictionary and enhanced GLinker are so
    close. Both take a candidate of the same deciding group of the
    cascade -- the dictionary the lookup's first, GLinker the best-scored, or
    NIL below the threshold -- so with no candidate they agree, with one they
    differ only by that NIL, and only a group of two or more lets the model
    pick another concept."""
    t = s.nil_threshold
    sizes = (("no candidate", lambda n: n == 0), ("one candidate", lambda n: n == 1),
             ("two or more", lambda n: n >= 2))
    pools = [(r, deciding(enhanced_groups(r))) for r in rows]
    lines = [f"how often the model has a choice (enhanced candidates, the cascade's groups, "
             f"NIL threshold {t}):",
             f"  {'deciding group':<16}{'mentions':>9}{'same':>7}{'GLinker NIL':>13}"
             f"{'other concept':>15}   right: {SHORT[ENHANCED_DICTIONARY]} / {SHORT[ENHANCED_GLINKER]}"]
    for name, holds in sizes:
        g = [r for r, pool in pools if holds(len(pool))]
        ed = [answer(ENHANCED_DICTIONARY, r, t) for r in g]
        eg = [answer(ENHANCED_GLINKER, r, t) for r in g]
        same = sum(1 for a, b in zip(ed, eg) if a == b)
        nil = sum(1 for a, b in zip(ed, eg) if a != b and b == NIL)
        right_ed = sum(1 for r, a in zip(g, ed) if a == r["gold"])
        right_eg = sum(1 for r, b in zip(g, eg) if b == r["gold"])
        lines.append(f"  {name:<16}{len(g):>9}{same:>7}{nil:>13}{len(g) - same - nil:>15}   "
                     f"{right_ed:>4} / {right_eg}")
    many = [r for r, pool in pools if len(pool) >= 2]
    lines.append("  two or more, by type: " + ", ".join(
        f"{ty} {sum(1 for r in many if r['type'] == ty)} of {sum(1 for r in rows if r['type'] == ty)}"
        for ty in TYPES))
    lines.append("  (same: both give the same concept or both NIL; GLinker NIL: its best score is "
                 "below the threshold where the dictionary answers)")
    return lines


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:5.1f}%" if n else "    -"


def _acc(rows: Sequence[dict], key: Callable[[dict], str]) -> tuple[int, int]:
    return sum(1 for r in rows if key(r) == r["gold"]), len(rows)


def accuracy_lines(rows: Sequence[dict[str, Any]], s: LinkSettings,
                   title: str = "mention level, linking alone (gold spans and types)") -> list[str]:
    """Accuracy of each approach, per type and in all. Exact and broader gold
    concepts are not told apart: the `broader` note was dropped."""
    t = s.nil_threshold
    approach_list = approaches()
    head = "".join(f"{SHORT.get(name, name):>15}" for name, _ in approach_list)
    lines = [f"{title}, NIL threshold {t}:",
             f"  {'group':<20}{'n':>5}{'NIL':>5}{'cands hold':>12}{head}"]
    groups: list[tuple[str, list[dict]]] = [("all", list(rows))]
    groups += [(ty, [r for r in rows if r["type"] == ty]) for ty in TYPES]
    for name, g in groups:
        if not g:
            continue
        for sub, sg in ((name, g),):
            if not sg:
                continue
            accs = "".join(f"{_pct(*_acc(sg, lambda r, f=f: f(r, t))):>15}" for _, f in approach_list)
            nil = sum(1 for r in sg if r["gold"] == NIL)
            with_concept = [r for r in sg if r["gold"] != NIL]
            hold = _pct(sum(1 for r in with_concept if gold_rank(r) is not None), len(with_concept))
            lines.append(f"  {sub:<20}{len(sg):>5}{nil:>5}{hold:>12}{accs}")
    lines.append("  (cands hold: of the mentions with a concept, how often the right one is"
                 " among the candidates -- the most GLinker can reach)")
    return lines


def breakdown_lines(rows: Sequence[dict[str, Any]], s: LinkSettings, dim: str) -> list[str]:
    values = sorted({r[dim] for r in rows})
    if len(values) < 2:
        return []
    approach_list = approaches()
    lines = [f"  by {dim}:"]
    for v in values:
        g = [r for r in rows if r[dim] == v]
        accs = "".join(f"{_pct(*_acc(g, lambda r, f=f: f(r, s.nil_threshold))):>15}"
                       for _, f in approach_list)
        lines.append(f"    {v or '(none)':<18}{len(g):>5}{'':>17}{accs}")
    return lines


def sweep_lines(result: "LinkResult") -> list[str]:
    """The two GLinker answers of the four approaches (simple / enhanced) at each NIL
    threshold: mention accuracy, the gold-NIL mentions answered NIL, and the
    page-level F1 (linking alone). The threshold is fixed; the sweep
    shows how much it matters."""
    rows, s = result.rows, result.settings
    n_nil = sum(1 for r in rows if r["gold"] == NIL)
    lines = ["NIL threshold sweep, simple / enhanced GLinker (all types; how much the fixed "
             "threshold matters, not a choice):",
             f"  {'threshold':>9}{'accuracy':>18}{'gold NIL kept':>16}{'page F1':>15}"]
    for t in s.thresholds:
        acc, kept, f1 = [], [], []
        pages = page_scores(result, "gold spans", threshold=t)
        for name in (SIMPLE_GLINKER, ENHANCED_GLINKER):
            f = (lambda r, t=t, name=name: answer(name, r, t))
            acc.append(_pct(*_acc(rows, f)).strip())
            kept.append(str(sum(1 for r in rows if r["gold"] == NIL and f(r) == NIL)))
            f1.append(f"{100 * _f1(_total(pages[name])):.1f}")
        mark = "  <- link.nil_threshold" if t == s.nil_threshold else ""
        lines.append(f"  {t:>9.2f}{' / '.join(acc):>18}{' / '.join(kept) + f' of {n_nil}':>16}"
                     f"{' / '.join(f1):>15}{mark}")
    return lines


#: Why GLinker's answer differs from the gold set's, one code per mention.
GLINKER_CAUSES = {
    "right": "right",
    "linked_nil": "linked, but gold is NIL",
    "unscored": "the model returned nothing for the span",
    "not_candidate": "the right concept is not a candidate (L2)",
    "left_out": "right candidate there, but this decision leaves it out (not an exact name for "
                "the simple answers; another kind, or spelled alike below the bar)",
    "below_threshold": "right candidate there, answered NIL (score below the threshold)",
    "cascade": "right candidate there, but an earlier group of the cascade decided",
    "model": "right candidate there, another one scored higher (L3)",
}


def glinker_cause(row: dict[str, Any], threshold: float, gold: str | None = None,
                  groups: Callable[[dict], Groups] = enhanced_groups) -> str:
    """The code (a key of ``GLINKER_CAUSES``) of GLinker's answer in the
    given groups, against ``gold`` (default: the row's own gold concept)."""
    gold = row["gold"] if gold is None else gold
    found = groups(row)
    p = by_model(found, threshold)
    if p == gold:
        return "right"
    if gold == NIL:
        return "linked_nil"
    if not row["aligned"]:
        return "unscored"
    if all(c[0] != gold for c in row["candidates"]):
        return "not_candidate"
    if not any(c[0] == gold for _name, g in found for c in g):
        return "left_out"
    if p == NIL:
        return "below_threshold"
    pool = deciding(found)
    if all(x[0] != gold for x in pool):
        return "cascade"
    return "model"


#: Why a dictionary's answer differs from the gold set's: the same candidates
#: and groups as the GLinker beside it, the lookup's order instead of scores.
RULES_CAUSES = {
    "right": "right",
    "linked_nil": "linked, but gold is NIL",
    "not_candidate": "the right concept is not a candidate",
    "left_out": "right candidate there, but the rules leave it out (not an exact name for "
                "the simple answers; another kind, or spelled alike below the bar)",
    "cascade": "right candidate there, but an earlier group decided",
    "order": "right candidate in the deciding group, but another comes first in the lookup's order",
}


def rules_cause(row: dict[str, Any], gold: str | None = None,
                groups: Callable[[dict], Groups] = enhanced_groups) -> str:
    """The code (a key of ``RULES_CAUSES``) of the rules' answer under one
    decision (default: the enhanced dictionary; "simple": the simple
    dictionary), against ``gold`` (default: the row's)."""
    gold = row["gold"] if gold is None else gold
    found = groups(row)
    if by_order(found) == gold:
        return "right"
    if gold == NIL:
        return "linked_nil"
    if all(c[0] != gold for c in row["candidates"]):
        return "not_candidate"
    if not any(c[0] == gold for _name, g in found for c in g):
        return "left_out"
    pool = deciding(found)
    return "order" if any(c[0] == gold for c in pool) else "cascade"


def _page_f1(result: "LinkResult", rows: Sequence[dict[str, Any]],
             answer: Callable[[dict], str]) -> float:
    """Pooled page-level F1 of the concept sets for any answer."""
    gold, pred = gold_sets(result), page_sets(result, rows, answer)
    return _f1(_total(compare(gold[pid][0], pred[pid][0]) for pid in result.gold_by_page))


#: Recognizer thresholds the report tries, from the stored scores.
NER_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)


def recognizer_sweep_lines(result: "LinkResult") -> list[str]:
    """What-if: a stricter recognizer, from the scores the recognizer stored:
    the recognized mentions at or above each threshold, their exact-span
    precision and recall against the gold mentions, and the page-level F1 of
    recognition + linking for the dictionary and both versions of GLinker --
    the recognizer is shared, so a threshold favours none of them."""
    rec = result.recognized
    if not rec or not any("ner_score" in r for r in rec):
        return []
    s = result.settings
    gold = {(pid, m["start"], m["end"]) for pid, ms in result.gold_by_page.items() for m in ms}
    answers = approaches()
    lines = ["what-if: a stricter recognizer, from its stored scores (recognition + linking):",
             f"  {'threshold':>9}{'mentions':>10}{'span P':>8}{'span R':>8}   page F1:"
             + "".join(f"{SHORT.get(name, name):>15}" for name, _ in answers)]
    for thr in NER_THRESHOLDS:
        if thr < s.ner_floor:          # below the floor nothing more was linked
            continue
        kept = [r for r in rec if r.get("ner_score", 1.0) >= thr]
        hit = sum(1 for r in kept if (r["page_id"], r["start"], r["end"]) in gold)
        lines.append(f"  {thr:>9.2f}{len(kept):>10}{_pct(hit, len(kept)):>8}{_pct(hit, len(gold)):>8}"
                     f"{'':>11}" + "".join(
                         f"{100 * _page_f1(result, kept, lambda r, f=f: f(r, s.nil_threshold)):15.1f}"
                         for _, f in answers))
    return lines


def error_lines(rows: Sequence[dict[str, Any]], s: LinkSettings) -> list[str]:
    """Where the wrong answers of the four approaches come from: the two GLinkers, then
    the two dictionaries, each simple / enhanced."""
    t = s.nil_threshold
    lines = []
    for title, causes, count in (
            ("GLinker", GLINKER_CAUSES, lambda r, g: glinker_cause(r, t, groups=g)),
            ("the dictionary", RULES_CAUSES, lambda r, g: rules_cause(r, groups=g))):
        c = {v: Counter(count(r, g) for r in rows)
             for v, g in (("simple", simple_groups), ("enhanced", enhanced_groups))}
        lines.append(f"wrong answers of {title}, by cause (simple / enhanced):")
        lines += [f"  {c['simple'][code]:>4} {c['enhanced'][code]:>4}  {why}"
                  for code, why in causes.items()
                  if code != "right" and (c["simple"][code] or c["enhanced"][code])] or ["  none"]
    return lines


def mention_lines(result: "LinkResult", limit: int = 80) -> list[str]:
    """Every wrong answer by page and mention id, with concept ids and NCIt
    names -- never the mention's text. Not for the test split."""
    if result.split == "test":
        return ["(the test split's report lists no single mention)"]
    s, n = result.settings, result.names
    t = s.nil_threshold
    wrong = [r for r in result.rows if answer(ENHANCED_GLINKER, r, t) != r["gold"]]
    lines = [f"wrong answers of the {ENHANCED_GLINKER} ({len(wrong)}), page / mention: gold -> "
             "answer (rank of gold among all candidates, score of the answer) | enhanced "
             "dictionary | simple GLinker | simple dictionary:"]
    for r in wrong[:limit]:
        p = answer(ENHANCED_GLINKER, r, t)
        score = next((c[3] for c in r["candidates"] if c[0] == p), None)
        lines.append(f"  {r['page_id']:<12} {r['mention_id']:<8} {r['type'][:5]}  "
                     f"{r['gold']} {n.get(r['gold'], '')[:28]!r}"
                     f" -> {p} {n.get(p, '')[:28]!r} (rank {gold_rank(r) or '-'}, "
                     f"{score if score is not None else '-'}) | {answer(ENHANCED_DICTIONARY, r, t)} | "
                     f"{answer(SIMPLE_GLINKER, r, t)} | {answer(SIMPLE_DICTIONARY, r, t)}")
    if len(wrong) > limit:
        lines.append(f"  ... {len(wrong) - limit} more")
    return lines


def _prf(tp: int, n_pred: int, n_gold: int) -> str:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return f"P {100 * p:5.1f}  R {100 * r:5.1f}  F1 {100 * f:5.1f}"


def end_to_end_lines(result: "LinkResult") -> list[str]:
    """Recognition and linking together at mention level, against every gold
    mention: a recognized mention is right when its span is exactly a gold
    span and its concept is the gold concept. NIL answers are not counted as
    links. Stricter than the page level: a span one word off is wrong here."""
    if not result.recognized:
        return ["mention level, recognition + linking: no recognized mentions (run the ner step first)"]
    s = result.settings
    gold = {(pid, m["start"], m["end"]): m for pid, ms in result.gold_by_page.items() for m in ms}
    n_gold_linked = sum(1 for m in gold.values() if m["concept_id"] != NIL)
    span_tp = sum(1 for r in result.recognized if (r["page_id"], r["start"], r["end"]) in gold)
    lines = ["mention level, recognition + linking, against all gold mentions (exact span):",
             f"  {'spans only (recognition):':<40}{_prf(span_tp, len(result.recognized), len(gold))}"
             f"   recognized {len(result.recognized)}, gold {len(gold)}"]
    for name, f in approaches():
        answers = [(r, f(r, s.nil_threshold)) for r in result.recognized]
        linked = [(r, a) for r, a in answers if a != NIL]
        tp = sum(1 for r, a in linked
                 if (g := gold.get((r["page_id"], r["start"], r["end"]))) and g["concept_id"] == a)
        lines.append(f"  span and concept, {name + ':':<22}{_prf(tp, len(linked), n_gold_linked)}"
                     f"   linked {len(linked)}, gold with a concept {n_gold_linked}")
    return lines


def report_lines(result: "LinkResult") -> list[str]:
    s = result.settings
    lines = [f"split: {result.split}   pages: {len(result.gold_by_page)}   gold mentions: "
             f"{len(result.rows)}   settings {s.fingerprint()}",
             f"  enhanced candidates: {SEARCH}",
             f"  the cascade of the enhanced approaches: {CASCADE}; GLinker's NIL threshold "
             f"{s.nil_threshold}",
             "  the four approaches, all from one run:"]
    lines += [f"    {name:<22}{what}" for name, what in ANSWERS.items()]
    if getattr(result, "source", ""):
        lines.append(f"  {result.source}")
    lines.append(f"  recognized mentions linked from recognizer score {s.ner_floor}")
    problems = frozen_problems(s)
    lines.append("  frozen for the test run: " + ("yes, these are the frozen settings"
                                                       if not problems else "NO -- " + "; ".join(problems)))
    unaligned = sum(1 for r in result.rows if not r["aligned"])
    none = sum(1 for r in result.rows if not r["candidates"])
    lines.append(f"  mentions without any candidate: {none}   spans the model could not score: "
                 f"{unaligned}")
    src = Counter(c[1] for r in result.rows for c in r["candidates"])
    lines.append("  candidates by source: " + ", ".join(f"{k} {v}" for k, v in src.most_common())
                 + f"   (mean {sum(src.values()) / max(len(result.rows), 1):.1f} per mention)")
    lines += ["", "== PAGE LEVEL: which concepts occur on which page (the headline) =="]
    lines += page_level_lines(result, "gold spans")
    lines += page_level_lines(result, "recognized")
    lines += page_table_lines(result)
    lines += page_detail_lines(result)
    lines += ["", "== MENTION LEVEL: where the answers come from (the diagnosis) =="]
    lines += accuracy_lines(result.rows, s)
    lines += contribution_lines(result.rows, s)
    lines += choice_lines(result.rows, s)
    for dim in ("folder", "language"):
        lines += breakdown_lines(result.rows, s, dim)
    lines += sweep_lines(result)
    if result.split != "test":
        # a what-if chooses between settings: development only, never on the test pages
        lines += recognizer_sweep_lines(result)
    lines += error_lines(result.rows, s)
    lines += end_to_end_lines(result)
    lines += mention_lines(result)
    return lines
