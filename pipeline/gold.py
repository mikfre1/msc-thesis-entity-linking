"""The gold set: how documents are cut into chunks, and how the gold chunks
and the linking ontology are read.

What a chunk is
---------------

The code calls a chunk a *page*. For lecture slides it is consecutive slides
of one deck, about ``target_words`` together; a slide is never cut. For every
other document it is **about 500 words of consecutive text, cut at block
boundaries**. Real PDF pages cannot be used: a safety data sheet's blocks are
whole sections that run over several pages. A block longer than
``max_words`` is cut at line breaks, else at sentence ends. Reference lists
are left out (``exclude_references``). The corpus-scale linking cuts every
document the same way (``link_corpus``), so a gold chunk is also a chunk of
the corpus.

The gold files
--------------

``outputs/gold/pages.jsonl`` holds the gold chunks (one ``Page`` per line)
and ``outputs/gold/gold_<split>.jsonl`` their gold mentions, one line per
chunk::

    {"page_id", "doc_id", "split", "folder", "start", "end", "language", "batch",
     "concepts": {type: {concept: n}}, "unlinkable": {type: n},
     "mentions": [{"mention_id", "start", "end", "type", "concept_id",
                   "broader", "source"}, ...]}

Offsets are into the converted record's text; ``concept_id`` is an NCIt code
or ``NIL``. Both files hold ids and offsets, no text.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .coverage import Lookup, is_reference
from .ontology import GenusAbbreviations, fit_members, load_target
from .schema import Record

TYPES = ("microorganism", "antibiotic", "procedure")
NIL = "NIL"
SPLITS = ("dev", "test")


#: How each ontology is named in files a person reads.
ONTOLOGY_NAMES = {"ncit": "NCIt", "snomed_ct": "SNOMED CT", "ncbi_taxonomy": "NCBI Taxonomy"}


# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GoldSettings:
    target_words: int
    max_words: int
    min_words_document: int
    min_words_slide: int
    exclude_references: bool
    ontology: str


def settings_from(cfg: Any) -> GoldSettings:
    # One key at a time: cfg.get falls back to DEFAULTS per key, so a
    # config.yaml that sets only gold.max_words still gets every other default.
    def g(*keys: str) -> Any:
        return cfg.get("gold", *keys)

    return GoldSettings(
        target_words=int(g("target_words")), max_words=int(g("max_words")),
        min_words_document=int(g("min_words", "document")),
        min_words_slide=int(g("min_words", "slide")),
        exclude_references=bool(g("exclude_references")), ontology=str(g("ontology")))


def gold_dir(cfg: Any) -> Path:
    return Path(cfg.work_root) / "outputs" / "gold"


# --------------------------------------------------------------------------
# pages
# --------------------------------------------------------------------------


@dataclass
class Page:
    """One chunk: a character range of one record. No text."""
    doc_id: str
    folder: str
    format: str
    start: int
    end: int
    blocks: list[int]
    unit: str
    words: int
    page_id: str = ""
    split: str = ""
    language: str = ""
    #: Which random draw of the gold set the chunk came from (1, 2, ...).
    batch: int = 1

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _words(s: str) -> int:
    return len(s.split())


def _trim(text: str, a: int, z: int) -> tuple[int, int]:
    """Shrink [a, z) so it neither starts nor ends with whitespace."""
    while a < z and text[a].isspace():
        a += 1
    while z > a and text[z - 1].isspace():
        z -= 1
    return a, z


#: Where an over-long block may be cut, in order of preference.
_CUT_AT = (re.compile(r"\n"), re.compile(r"(?<=[.!?;])\s+"), re.compile(r"\s+"))


def _cut(text: str, start: int, end: int, target: int, max_words: int) -> list[tuple[int, int]]:
    """Cut ``text[start:end]`` into pieces of about ``target`` words: at line
    breaks if that keeps every piece under ``max_words``, else at sentence ends,
    else between words."""
    pieces: list[tuple[int, int]] = []
    for pattern in _CUT_AT:
        pieces, a, words = [], start, 0
        pos = start
        for m in pattern.finditer(text, start, end):
            words += _words(text[pos:m.end()])
            pos = m.end()
            if words >= target:
                pieces.append((a, pos))
                a, words = pos, 0
        pieces.append((a, end))
        pieces = [p for p in (_trim(text, x, y) for x, y in pieces) if p[1] > p[0]]
        if all(_words(text[x:y]) <= max_words for x, y in pieces):
            break
    return pieces


def _pdf_pages(blocks: Sequence[Any]) -> str:
    nums = [n for b in blocks for n in (b.locator.get("page"), b.locator.get("end_page"))
            if isinstance(n, int)]
    if not nums:
        return ""
    lo, hi = min(nums), max(nums)
    return f" · pdf p. {lo}" if lo == hi else f" · pdf p. {lo}-{hi}"


def _slides(rec: Record) -> list[tuple[Any, list[Any]]]:
    """(slide number, its blocks -- body and notes) in order."""
    groups: list[tuple[Any, list[Any]]] = []
    for b in rec.blocks:
        slide = b.locator.get("slide")
        if groups and groups[-1][0] == slide:
            groups[-1][1].append(b)
        else:
            groups.append((slide, [b]))
    return groups


def _slide_unit(slides: Sequence[tuple[Any, list[Any]]]) -> str:
    first, last = slides[0][0], slides[-1][0]
    return f"slide {first}" if first == last else f"slides {first}-{last}"


def _slide_pages(rec: Record, s: GoldSettings) -> list[Page]:
    """Consecutive slides of one deck, about ``target_words`` together:
    a slide holds far fewer words than a page, so one slide per page would
    leave the lecture slides with a fraction of the other folders' text. A slide is
    never cut; a short tail joins the page before it, as for documents."""
    groups: list[list[tuple[Any, list[Any]]]] = []
    cur: list[tuple[Any, list[Any]]] = []
    cw = 0
    for slide, blocks in _slides(rec):
        w = _words(rec.text[blocks[0].start:blocks[-1].end])
        if cur and cw + w > s.max_words:
            groups.append(cur)
            cur, cw = [], 0
        cur.append((slide, blocks))
        cw += w
        if cw >= s.target_words:
            groups.append(cur)
            cur, cw = [], 0
    if cur:
        if groups and cw < s.min_words_document:
            groups[-1] = groups[-1] + cur
        else:
            groups.append(cur)
    out = []
    for g in groups:
        start, end = g[0][1][0].start, g[-1][1][-1].end
        words = _words(rec.text[start:end])
        if words >= s.min_words_slide:
            out.append(Page(rec.doc_id, rec.folder, rec.format, start, end,
                            [b.id for _, blocks in g for b in blocks], _slide_unit(g), words))
    return out


def _document_pages(rec: Record, s: GoldSettings) -> list[Page]:
    # Contiguous runs of (start, end, block) pieces; an excluded block breaks a run.
    runs: list[list[tuple[int, int, Any]]] = [[]]
    for b in rec.blocks:
        if s.exclude_references and is_reference(b.locator):
            runs.append([])
            continue
        w = _words(b.text_of(rec.text))
        if w == 0:
            continue
        if w > s.max_words:
            runs[-1].extend((a, z, b) for a, z in
                            _cut(rec.text, b.start, b.end, s.target_words, s.max_words))
        else:
            runs[-1].append((b.start, b.end, b))

    groups: list[list[tuple[int, int, Any]]] = []
    for run in runs:
        run_groups: list[list[tuple[int, int, Any]]] = []
        cur: list[tuple[int, int, Any]] = []
        cw = 0
        for a, z, b in run:
            w = _words(rec.text[a:z])
            if cur and cw + w > s.max_words:
                run_groups.append(cur)
                cur, cw = [], 0
            cur.append((a, z, b))
            cw += w
            if cw >= s.target_words:
                run_groups.append(cur)
                cur, cw = [], 0
        if cur:
            # A short tail joins the page before it rather than becoming a stub.
            if run_groups and cw < s.min_words_document:
                run_groups[-1] = run_groups[-1] + cur
            else:
                run_groups.append(cur)
        groups.extend(run_groups)

    pages = []
    for g in groups:
        start, end = g[0][0], g[-1][1]
        words = _words(rec.text[start:end])
        if words < s.min_words_document:
            continue
        blocks = list({b.id: b for _, _, b in g}.values())
        pages.append(Page(rec.doc_id, rec.folder, rec.format, start, end,
                          [b.id for b in blocks], _pdf_pages(blocks), words))
    for k, p in enumerate(pages, 1):
        p.unit = f"chunk {k}/{len(pages)}{p.unit}"
    return pages


def pages_of(rec: Record, s: GoldSettings) -> list[Page]:
    """Every usable page of one record, in document order."""
    return _slide_pages(rec, s) if rec.format == "pptx" else _document_pages(rec, s)


def page_language(page: Page, rec: Record, labels: dict[int, str]) -> str:
    """The block language with the most characters on the page."""
    chars: Counter = Counter()
    for b in rec.blocks:
        if b.id in page.blocks:
            a, z = max(b.start, page.start), min(b.end, page.end)
            chars[labels.get(b.id, "unlabelled")] += max(0, z - a)
    return chars.most_common(1)[0][0] if chars else "unlabelled"


# --------------------------------------------------------------------------
# the gold chunks
# --------------------------------------------------------------------------


def pages_path(cfg: Any) -> Path:
    return gold_dir(cfg) / "pages.jsonl"


def read_pages(cfg: Any) -> list[Page]:
    if not pages_path(cfg).exists():
        raise FileNotFoundError(f"{pages_path(cfg)} not found: the gold chunks "
                                "(see the README, 'The gold set')")
    with open(pages_path(cfg), "r", encoding="utf-8") as fh:
        return [Page(**json.loads(line)) for line in fh if line.strip()]


# --------------------------------------------------------------------------
# the linking ontology
# --------------------------------------------------------------------------


@dataclass
class Target:
    """The whole linking ontology, the fitting region per type, and the
    organism abbreviation index -- everything the linking asks of it."""
    name: str
    lookup: Lookup
    organisms: Lookup
    fits: dict[str, set[str] | None] = field(default_factory=dict)

    @property
    def title(self) -> str:
        return ONTOLOGY_NAMES.get(self.name, self.name)


def load_ontology(cfg: Any, lookup: Lookup | None = None) -> Target:
    """``gold.ontology`` (NCIt by default), with the regions of
    ``coverage.fit`` for the three types."""
    ont = settings_from(cfg).ontology
    lk = lookup or Lookup(ont, load_target(ont, cfg))
    spec = cfg.get("coverage", "fit")
    fits = {t: fit_members(ont, spec[t][ont], lk.index, cfg) for t in TYPES}
    org = Lookup(ont, lk.index, GenusAbbreviations.from_index(lk.index, fits["microorganism"]))
    return Target(ont, lk, org, fits)


# --------------------------------------------------------------------------
# a chunk's concepts
# --------------------------------------------------------------------------


def page_concepts(mentions: Iterable[tuple[str, str]]) -> tuple[Counter, Counter]:
    """A page at page level, from its mentions' (type, concept or
    NIL): which concepts occur and how often -- a Counter keyed (type,
    concept) -- and how many mentions are unlinkable (NIL), per type."""
    concepts: Counter = Counter()
    unlinkable: Counter = Counter()
    for etype, concept in mentions:
        if concept == NIL:
            unlinkable[etype] += 1
        else:
            concepts[(etype, concept)] += 1
    return concepts, unlinkable


def page_concepts_json(mentions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The same as plain data: {"concepts": {type: {concept: n}},
    "unlinkable": {type: n}}."""
    concepts, unlinkable = page_concepts((m["type"], m["concept_id"]) for m in mentions)
    by_type: dict[str, dict[str, int]] = {}
    for (etype, concept), n in sorted(concepts.items()):
        by_type.setdefault(etype, {})[concept] = n
    return {"concepts": by_type, "unlinkable": dict(sorted(unlinkable.items()))}


