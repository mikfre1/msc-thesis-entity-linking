"""Language identification per block, with two independent identifiers.

What it does
------------

Every block of every main record gets a label from **lingua** and one from
**py3langid**. The two use different methods -- lingua n-gram models with
rule-based filtering, py3langid naive Bayes over byte n-grams -- so they fail
differently, and where they agree is evidence. The report gives their
agreement and Cohen's kappa per folder, each document's dominant language by
character share, and the share of text too short to judge.

Settings: lingua over all its languages, py3langid unrestricted with
normalised probabilities, and a 50-character minimum.

Too short to judge
------------------

Blocks under ``langid.min_chars`` are labelled ``too_short`` rather than
guessed. "Staphylococcus aureus" is Yoruba to lingua and French to py3langid: a
binomial is Latin, and short strings land on whichever language has the
friendliest character n-grams. Guessing those would put confident nonsense into
every language share.

The threshold is applied at aggregation, not at classification. Every block of
at least ``langid.sensitivity_floor`` characters (20) is classified once and
its labels are stored; ``min_chars`` then only decides which of those count.
So the report can show how the results move between 20 and 100 characters from
one pass, and changing ``min_chars`` never re-runs the identifiers.

Long blocks
-----------

A safety data sheet section or a slide can run to tens of thousands of
characters. Each identifier sees the first ``langid.max_chars`` (2,000) of a
block. The dominant language of a block is decided long before that, and the
count of truncated blocks is reported.

=========================== DATA-SAFETY BOUNDARY ===========================
The output, ``outputs/langid/<folder>.jsonl``, holds doc_ids, block ids, block
lengths, block types and language codes. No text. Everything the report prints
is counts, shares, language codes and kappa values.
============================================================================
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .schema import Record, read_jsonl

#: Bumped when labelling changes in a way that changes stored labels.
LANGID_VERSION = "0.1.0"

TOO_SHORT = "too_short"
UNKNOWN = "unknown"

KNOWN_IDENTIFIERS = ("lingua", "py3langid")


# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    min_chars: int
    identifiers: tuple[str, ...]
    max_chars: int
    floor: int
    thresholds: tuple[int, ...]

    def fingerprint(self) -> str:
        """What the STORED labels depend on. ``min_chars`` is deliberately not
        in it: it is applied at aggregation, so changing it re-labels nothing."""
        from .converters.base import library_version

        key = json.dumps({
            "version": LANGID_VERSION,
            "identifiers": list(self.identifiers),
            "max_chars": self.max_chars,
            "floor": self.floor,
            "libraries": {name: library_version(dist) for name, dist in
                          (("lingua", "lingua-language-detector"),
                           ("py3langid", "py3langid"))},
        }, sort_keys=True)
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def settings_from(cfg: Any) -> Settings:
    get = cfg.get
    return Settings(
        min_chars=int(get("langid", "min_chars", default=50)),
        identifiers=tuple(get("langid", "identifiers", default=list(KNOWN_IDENTIFIERS))),
        max_chars=int(get("langid", "max_chars", default=2000)),
        floor=int(get("langid", "sensitivity_floor", default=20)),
        thresholds=tuple(get("langid", "sensitivity_thresholds",
                             default=[20, 30, 40, 50, 75, 100])),
    )


# --------------------------------------------------------------------------
# identifiers
# --------------------------------------------------------------------------


def build_identifiers(names: Sequence[str]) -> dict[str, Callable[[list[str]], list[str]]]:
    """Name -> function(list of texts) -> list of ISO 639-1 codes.

    Built once per run: lingua's models load on first use and py3langid's on
    construction, and doing either per document would dominate the run time.
    """
    out: dict[str, Callable[[list[str]], list[str]]] = {}
    if "lingua" in names:
        from lingua import LanguageDetectorBuilder

        detector = LanguageDetectorBuilder.from_all_languages().build()

        def lingua(texts: list[str]) -> list[str]:
            if not texts:
                return []
            found = detector.detect_languages_in_parallel_of(texts)
            return [lang.iso_code_639_1.name.lower() if lang is not None else UNKNOWN
                    for lang in found]

        out["lingua"] = lingua

    if "py3langid" in names:
        from py3langid.langid import MODEL_FILE, LanguageIdentifier

        identifier = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)

        def py3langid(texts: list[str]) -> list[str]:
            return [str(identifier.classify(t)[0]) for t in texts]

        out["py3langid"] = py3langid
    return out


# --------------------------------------------------------------------------
# labelling one record
# --------------------------------------------------------------------------


def _is_reference(locator: dict[str, Any]) -> bool:
    return bool(locator.get("after_references")) or locator.get("section") == "references"


def label_record(
    rec: Record,
    identifiers: dict[str, Callable[[list[str]], list[str]]],
    settings: Settings,
) -> dict[str, Any]:
    """Labels for every block of one record. No text leaves this function."""
    texts: list[str] = []
    positions: list[int] = []
    truncated = 0
    for i, b in enumerate(rec.blocks):
        if b.n_chars >= settings.floor:
            text = b.text_of(rec.text)
            if len(text) > settings.max_chars:
                truncated += 1
                text = text[:settings.max_chars]
            texts.append(text)
            positions.append(i)

    labels: dict[str, list[str | None]] = {}
    for name, fn in identifiers.items():
        found = fn(texts)
        per_block: list[str | None] = [None] * len(rec.blocks)
        for pos, lab in zip(positions, found):
            per_block[pos] = lab
        labels[name] = per_block

    blocks = []
    for i, b in enumerate(rec.blocks):
        entry: dict[str, Any] = {"i": b.id, "n": b.n_chars, "t": b.type}
        if _is_reference(b.locator):
            entry["ref"] = True
        for name in identifiers:
            entry[name] = labels[name][i]
        blocks.append(entry)

    return {
        "doc_id": rec.doc_id,
        "folder": rec.folder,
        "status": rec.status,
        "record_key": rec.content_key,
        "settings": settings.fingerprint(),
        "blocks": blocks,
        "truncated": truncated,
    }


# --------------------------------------------------------------------------
# aggregation -- where min_chars is applied
# --------------------------------------------------------------------------


def block_label(entry: dict[str, Any], name: str, min_chars: int) -> str:
    if entry["n"] < min_chars or entry.get(name) is None:
        return TOO_SHORT
    return entry[name]


def char_shares(doc: dict[str, Any], name: str, min_chars: int) -> dict[str, int]:
    """Characters per label, too_short included, for one document."""
    out: Counter = Counter()
    for entry in doc["blocks"]:
        out[block_label(entry, name, min_chars)] += entry["n"]
    return dict(out)


def dominant(doc: dict[str, Any], name: str, min_chars: int) -> str:
    """The language with the largest character share, ignoring too_short.

    ``unknown`` never wins, and a document with nothing long enough to judge is
    ``none`` -- which is a finding in its own right for slide decks and safety
    data sheets full of short cells.
    """
    shares = {k: v for k, v in char_shares(doc, name, min_chars).items()
              if k not in (TOO_SHORT, UNKNOWN)}
    if not shares:
        return "none"
    return max(sorted(shares), key=lambda k: shares[k])


def pairs(docs: Iterable[dict[str, Any]], min_chars: int,
          a: str = "lingua", b: str = "py3langid") -> list[tuple[str, str]]:
    """(label a, label b) for every block both identifiers judged."""
    out: list[tuple[str, str]] = []
    for doc in docs:
        for entry in doc["blocks"]:
            la, lb = block_label(entry, a, min_chars), block_label(entry, b, min_chars)
            if TOO_SHORT not in (la, lb):
                out.append((la, lb))
    return out


def cohens_kappa(label_pairs: Sequence[tuple[str, str]]) -> float | None:
    """Agreement corrected for chance. None when there is nothing to compare.

    Observed agreement po against the agreement pe two identifiers with these
    label distributions would reach by chance: kappa = (po - pe) / (1 - pe).
    On a corpus that is overwhelmingly one language, raw agreement is high for
    free, which is exactly why kappa rather than percentage is the number to
    quote.
    """
    n = len(label_pairs)
    if not n:
        return None
    po = sum(1 for x, y in label_pairs if x == y) / n
    ca = Counter(x for x, _ in label_pairs)
    cb = Counter(y for _, y in label_pairs)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def grouped_pairs(
    docs: Iterable[dict[str, Any]],
    min_chars: int,
    key: Callable[[dict[str, Any], dict[str, Any]], str],
    a: str = "lingua",
    b: str = "py3langid",
) -> dict[str, list[tuple[str, str]]]:
    """Label pairs split by ``key(doc, block)`` -- block type, or reference
    versus body.

    Reference lists can lower the agreement on their own: lingua calls
    many of their blocks Latin where py3langid says English. Whether the
    disagreement lives in reference lists (author names and journal
    abbreviations) or in body prose is the difference between a known limit of
    one identifier and a problem with the text, and only a split can tell.
    Aggregation only: the stored labels are reused.
    """
    out: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for doc in docs:
        for entry in doc["blocks"]:
            la, lb = block_label(entry, a, min_chars), block_label(entry, b, min_chars)
            if TOO_SHORT not in (la, lb):
                out[key(doc, entry)].append((la, lb))
    return dict(out)


def by_block_type(doc: dict[str, Any], entry: dict[str, Any]) -> str:
    return entry.get("t", "?")


def by_reference(doc: dict[str, Any], entry: dict[str, Any]) -> str:
    return "references" if entry.get("ref") else "body"


def disagreements(label_pairs: Sequence[tuple[str, str]], top: int = 10) -> list[tuple[str, int]]:
    c = Counter(f"{x}->{y}" for x, y in label_pairs if x != y)
    return c.most_common(top)


# --------------------------------------------------------------------------
# running over the records
# --------------------------------------------------------------------------


@dataclass
class LangidResult:
    docs: list[dict[str, Any]] = field(default_factory=list)
    labelled: int = 0
    resumed: int = 0
    seconds: float = 0.0

    def by_folder(self) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in self.docs:
            out[d["folder"]].append(d)
        return dict(out)


def langid_dir(cfg: Any) -> Path:
    return Path(cfg.work_root) / "outputs" / "langid"


def _load(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    out[d["doc_id"]] = d
    except (OSError, ValueError, KeyError):
        return {}
    return out


def run_langid(cfg: Any, force: bool = False, progress: bool = True) -> LangidResult:
    """Label every main record. Resumes per document.

    A document is re-labelled when its record changed (``content_key``) or the
    labelling settings changed (``Settings.fingerprint``), and not otherwise.
    Auxiliary records live in records/auxiliary/ and are not labelled: they
    are not corpus text.
    """
    import time

    from .run import Progress

    started = time.monotonic()
    settings = settings_from(cfg)
    fp = settings.fingerprint()
    out_dir = langid_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    record_files = sorted(Path(cfg.records_dir).glob("*.jsonl"))
    records: list[tuple[Path, list[Record]]] = [(p, list(read_jsonl(p))) for p in record_files]
    total = sum(len(r) for _, r in records)

    result = LangidResult()
    identifiers: dict[str, Callable[[list[str]], list[str]]] | None = None
    bar = Progress(total) if progress and total else None

    for path, recs in records:
        existing = {} if force else _load(out_dir / path.name)
        docs: list[dict[str, Any]] = []
        for rec in recs:
            prior = existing.get(rec.doc_id)
            if prior and prior.get("record_key") == rec.content_key \
                    and prior.get("settings") == fp:
                docs.append(prior)
                result.resumed += 1
            else:
                if identifiers is None:
                    identifiers = build_identifiers(settings.identifiers)
                docs.append(label_record(rec, identifiers, settings))
                result.labelled += 1
            if bar:
                bar.tick()
        with open(out_dir / path.name, "w", encoding="utf-8", newline="\n") as fh:
            for d in docs:
                fh.write(json.dumps(d, sort_keys=True, separators=(",", ":")))
                fh.write("\n")
        result.docs.extend(docs)

    if bar:
        bar.done()
    result.seconds = time.monotonic() - started
    return result


def sensitivity(
    docs: Sequence[dict[str, Any]],
    thresholds: Sequence[int],
    primary: str = "py3langid",
) -> list[dict[str, Any]]:
    """How the headline numbers move with min_chars, from one labelling pass."""
    rows = []
    for t in thresholds:
        p = pairs(docs, t)
        doms = Counter(dominant(d, primary, t) for d in docs if d["status"] == "ok")
        rows.append({
            "min_chars": t,
            "units": len(p),
            "kappa": cohens_kappa(p),
            "dominant": dict(doms),
        })
    return rows
