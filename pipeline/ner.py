"""The recognizer: GLiNER-BioMed over the converted records.

Input is ``outputs/records/*.jsonl`` (and ``records/auxiliary/`` when
``ner.include_auxiliary``); output is ``outputs/ner/<folder>.jsonl``, one line
per document:

    {"doc_id", "folder", "role", "record_key", "settings",
     "mentions": [[block_id, start, end, label, score], ...],
     "words": <int>, "windows": <int>}

**Offsets are into the record's text**, the same coordinate system as the
blocks, so a mention's surface is ``record.text[start:end]`` and its block,
page, slide or section is known. The output therefore stores no text at all:
the surface is always re-read from the record.

Windows
-------

GLiNER sees at most a few hundred words at a time, so each block is cut into
windows of ``ner.window_words`` words that overlap by ``ner.window_overlap``.
A window never crosses a block boundary. Mentions from overlapping windows are
merged: highest score first, a span overlapping one already kept is dropped,
ties broken by position and label so the result does not depend on order.

Resuming
--------

A document is re-run only when its record changed (``content_key``) or the NER
settings changed (``settings``). Every finished document is appended to a
``.partial`` file at once, so a run killed three hours in keeps three hours of
work; the next run reads the partial file back and continues.

=========================== DATA-SAFETY BOUNDARY ===========================
Output holds doc_ids, offsets, labels and scores -- no text. Progress lines and
reports show counts only.
============================================================================
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .run import AUXILIARY_SUBDIR
from .schema import Record, read_jsonl

_WORD = re.compile(r"\S+")

#: [block_id, start, end, label, score]
Mention = list


# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class NerSettings:
    model: str
    revision: str
    labels: tuple[str, ...]
    threshold: float
    window_words: int
    window_overlap: int

    def fingerprint(self) -> str:
        """What changes a document's mentions. Batch size and device do not:
        they change speed, and at most float rounding."""
        payload = json.dumps([self.model, self.revision, list(self.labels),
                              self.threshold, self.window_words, self.window_overlap])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def settings_from(cfg: Any) -> NerSettings:
    g = lambda k: cfg.get("ner", k)  # noqa: E731
    s = NerSettings(str(g("model")), str(g("revision") or ""), tuple(g("labels")),
                    float(g("threshold")), int(g("window_words")), int(g("window_overlap")))
    if s.window_overlap >= s.window_words:
        raise ValueError("ner.window_overlap must be smaller than ner.window_words")
    return s


# --------------------------------------------------------------------------
# windows and merging -- pure, tested without a model
# --------------------------------------------------------------------------


def windows(text: str, start: int, end: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Character ranges ``[a, b)`` of windows over ``text[start:end]``.

    Cut at word boundaries: each window is ``size`` words, the next starts
    ``size - overlap`` words later. Returns ``[]`` for a block with no words.
    """
    words = [(m.start() + start, m.end() + start) for m in _WORD.finditer(text[start:end])]
    if not words:
        return []
    step = size - overlap
    out = []
    i = 0
    while True:
        chunk = words[i:i + size]
        out.append((chunk[0][0], chunk[-1][1]))
        if i + size >= len(words):
            break
        i += step
    return out


def merge(candidates: Iterable[Mention]) -> list[Mention]:
    """Non-overlapping mentions, best first; returned in text order.

    Deterministic: score descending, then start, end, label.
    """
    ordered = sorted(candidates, key=lambda m: (-m[4], m[1], m[2], m[3]))
    kept: list[Mention] = []
    for m in ordered:
        if all(m[2] <= k[1] or m[1] >= k[2] for k in kept):
            kept.append(m)
    return sorted(kept, key=lambda m: (m[1], m[2], m[3]))


Predictor = Callable[[list[str], Sequence[str], float], list[list[dict[str, Any]]]]


#: Counted across a run and reported: how often the GPU ran out of memory and
#: the batch had to be split, and how many windows were given up on.
class Backoff:
    def __init__(self) -> None:
        self.retries = 0
        self.skipped = 0
        self.smallest = 0


def _predict_with_backoff(predict: Predictor, texts: list[str], s: NerSettings,
                          backoff: Backoff | None) -> list[list[dict[str, Any]]]:
    """Predict one batch, halving it on an out-of-memory error.

    A shared GPU can have most of its memory held by another job when this
    one starts, and a batch that fitted yesterday fails today. Dying hours
    into a run over that is not acceptable, so the batch is halved down
    to a single window, and a single window that still does not fit is
    counted and skipped rather than raised. Both counts go in the report: a
    run with skipped windows has measured less text than it thinks.
    """
    try:
        return predict(texts, s.labels, s.threshold)
    except Exception as exc:  # noqa: BLE001 -- torch.cuda.OutOfMemoryError, and
        if "out of memory" not in str(exc).lower():   # any driver-level variant
            raise
        if backoff is not None:
            backoff.retries += 1
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        if len(texts) == 1:
            if backoff is not None:
                backoff.skipped += 1
            return [[]]
        half = len(texts) // 2
        if backoff is not None:
            backoff.smallest = max(backoff.smallest, 1)
        return (_predict_with_backoff(predict, texts[:half], s, backoff)
                + _predict_with_backoff(predict, texts[half:], s, backoff))


def mentions_for_record(rec: Record, predict: Predictor, s: NerSettings,
                        batch_size: int, backoff: Backoff | None = None) -> tuple[list[Mention], int, int]:
    """(mentions, words, windows) for one record."""
    jobs: list[tuple[int, int, int]] = []          # block id, window start, window end
    n_words = 0
    for b in rec.blocks:
        n_words += len(_WORD.findall(rec.text[b.start:b.end]))
        for a, z in windows(rec.text, b.start, b.end, s.window_words, s.window_overlap):
            jobs.append((b.id, a, z))

    found: list[Mention] = []
    for i in range(0, len(jobs), batch_size):
        chunk = jobs[i:i + batch_size]
        results = _predict_with_backoff(predict, [rec.text[a:z] for _, a, z in chunk],
                                        s, backoff)
        for (block_id, a, _z), ents in zip(chunk, results):
            for e in ents:
                start, end = a + int(e["start"]), a + int(e["end"])
                if end > start:
                    found.append([block_id, start, end, str(e["label"]),
                                  round(float(e["score"]), 4)])
    return merge(found), n_words, len(jobs)


# --------------------------------------------------------------------------
# the model
# --------------------------------------------------------------------------


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def load_predictor(cfg: Any) -> tuple[Predictor, dict[str, str]]:
    """GLiNER, loaded once. Returns the predict function and what was loaded."""
    import os

    import torch
    from gliner import GLiNER

    s = settings_from(cfg)
    device = resolve_device(str(cfg.get("ner", "device")))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(0)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:  # noqa: BLE001
        pass

    kwargs = {"revision": s.revision} if s.revision else {}
    model = GLiNER.from_pretrained(s.model, **kwargs)
    model.eval()
    if device != "cpu":
        model = model.to(device)

    def predict(texts: list[str], labels: Sequence[str], threshold: float):
        with torch.inference_mode():
            return model.batch_predict_entities(texts, list(labels), threshold=threshold,
                                                flat_ner=True)

    info = {"device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "none",
            "torch": torch.__version__}
    try:
        import gliner
        info["gliner"] = gliner.__version__
    except Exception:  # noqa: BLE001
        pass
    return predict, info


# --------------------------------------------------------------------------
# the stage
# --------------------------------------------------------------------------


def ner_dir(cfg: Any) -> Path:
    return Path(cfg.work_root) / "outputs" / "ner"


def record_files(cfg: Any) -> list[Path]:
    """Records files to run, main first. One output file per input file."""
    rdir = Path(cfg.records_dir)
    files = sorted(rdir.glob("*.jsonl"))
    if cfg.get("ner", "include_auxiliary"):
        files += sorted((rdir / AUXILIARY_SUBDIR).glob("*.jsonl"))
    return files


def output_path(cfg: Any, records_file: Path) -> Path:
    aux = records_file.parent.name == AUXILIARY_SUBDIR
    return ner_dir(cfg) / (f"{records_file.stem}.auxiliary.jsonl" if aux
                           else f"{records_file.stem}.jsonl")


def _read_lines(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue            # a line cut off by a kill: redo that document
            out[d["doc_id"]] = d
    return out


def load_ner(cfg: Any) -> list[dict[str, Any]]:
    """Every finished NER document line, all folders."""
    out: list[dict[str, Any]] = []
    for p in sorted(ner_dir(cfg).glob("*.jsonl")):
        out.extend(_read_lines(p).values())
    return out


@dataclass
class NerResult:
    documents: int = 0
    run: int = 0
    resumed: int = 0
    skipped_empty: int = 0
    words: int = 0
    windows: int = 0
    oom_retries: int = 0
    windows_skipped: int = 0
    seconds: float = 0.0
    mentions_by_label: dict[str, int] = field(default_factory=dict)
    by_file: dict[str, dict[str, int]] = field(default_factory=dict)
    info: dict[str, str] = field(default_factory=dict)


def _sample(records: list[Record], n: int, seed: int) -> list[Record]:
    if len(records) <= n:
        return records
    rng = random.Random(seed)
    return sorted(rng.sample(records, n), key=lambda r: r.doc_id)


def run_ner(cfg: Any, mode: str = "sample", predictor: Predictor | None = None,
            force: bool = False, progress: bool = True,
            info: dict[str, str] | None = None,
            batch_size: int | None = None,
            only: Sequence[str] | None = None) -> NerResult:
    """Run GLiNER over the records. ``predictor`` is injected by tests."""
    started = time.monotonic()
    s = settings_from(cfg)
    fp = s.fingerprint()
    batch = int(batch_size or cfg.get("ner", "batch_size"))
    if predictor is None:
        predictor, info = load_predictor(cfg)
    result = NerResult(info=dict(info or {}))
    force = force or bool(only)      # a repair run must not resume what it redoes
    backoff = Backoff()
    out_dir = ner_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    plan: list[tuple[Path, list[Record]]] = []
    for rf in record_files(cfg):
        recs = list(read_jsonl(rf))
        if only:
            recs = [r for r in recs if r.doc_id in set(only)]
        elif mode == "sample":
            recs = _sample(recs, int(cfg.get("ner", "sample_docs")),
                           int(cfg.get("sample", "seed")))
        plan.append((rf, recs))
    total = sum(len(r) for _, r in plan)
    done = 0
    last = time.monotonic()

    for rf, recs in plan:
        out = output_path(cfg, rf)
        partial = out.with_suffix(".partial")
        prior = {} if force else {**_read_lines(out), **_read_lines(partial)}
        finished: dict[str, dict[str, Any]] = {}
        per = {"documents": 0, "run": 0, "resumed": 0, "mentions": 0}
        with open(partial, "a", encoding="utf-8", newline="\n") as ph:
            for rec in recs:
                done += 1
                per["documents"] += 1
                old = prior.get(rec.doc_id)
                if old and old.get("record_key") == rec.content_key and old.get("settings") == fp:
                    finished[rec.doc_id] = old
                    per["resumed"] += 1
                    result.resumed += 1
                else:
                    # Per document, so a run that lost a window to the GPU can
                    # be repaired by re-running that document alone rather than
                    # the corpus.
                    doc_backoff = Backoff()
                    if rec.status != "ok" or not rec.blocks:
                        mentions, words, nwin = [], 0, 0
                        result.skipped_empty += 1
                    else:
                        mentions, words, nwin = mentions_for_record(
                            rec, predictor, s, batch, doc_backoff)
                    backoff.retries += doc_backoff.retries
                    backoff.skipped += doc_backoff.skipped
                    line = {"doc_id": rec.doc_id, "folder": rec.folder, "role": rec.role,
                            "record_key": rec.content_key, "settings": fp,
                            "mentions": mentions, "words": words, "windows": nwin}
                    if doc_backoff.skipped:
                        line["windows_skipped"] = doc_backoff.skipped
                    ph.write(json.dumps(line, ensure_ascii=False) + "\n")
                    ph.flush()
                    finished[rec.doc_id] = line
                    per["run"] += 1
                    result.run += 1
                if progress and (time.monotonic() - last > 30 or done == total):
                    last = time.monotonic()
                    el = last - started
                    rate = result.run / el if el else 0
                    print(f"  ner {done}/{total} docs  run={result.run} resumed={result.resumed}"
                          f"  {el / 60:.1f} min  {rate:.2f} docs/s", file=sys.stderr, flush=True)

        # Keep lines for documents not in this run (a sample run must not
        # erase an earlier full run's work).
        keep = {k: v for k, v in _read_lines(out).items() if k not in finished}
        keep.update(finished)
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            for doc_id in sorted(keep):
                fh.write(json.dumps(keep[doc_id], ensure_ascii=False) + "\n")
        partial.unlink(missing_ok=True)

        for d in finished.values():
            result.words += int(d.get("words", 0))
            result.windows += int(d.get("windows", 0))
            per["mentions"] += len(d["mentions"])
            for m in d["mentions"]:
                result.mentions_by_label[m[3]] = result.mentions_by_label.get(m[3], 0) + 1
        result.by_file[out.name] = per
        result.documents += per["documents"]

    result.seconds = time.monotonic() - started
    result.oom_retries = backoff.retries
    result.windows_skipped = backoff.skipped
    return result


def incomplete_docs(cfg: Any) -> list[str]:
    """doc_ids whose NER lost at least one window to the GPU.

    A window skipped for lack of memory is text that was never looked at, so
    those documents' mention counts are low by an unknown amount. Re-running
    exactly these at a smaller batch size repairs the run in minutes instead
    of hours.
    """
    return sorted(d["doc_id"] for d in load_ner(cfg) if d.get("windows_skipped"))


def report_lines(result: NerResult, cfg: Any) -> list[str]:
    """Counts only."""
    types = cfg.get("ner", "types")
    lines = [f"documents {result.documents}  run {result.run}  resumed {result.resumed}"
             f"  empty/error skipped {result.skipped_empty}",
             f"words {result.words:,}  windows {result.windows:,}"
             f"  time {result.seconds / 60:.1f} min",
             f"gpu out-of-memory retries {result.oom_retries}"
             f"  windows skipped {result.windows_skipped}"
             + ("   <- repair with:  python -m pipeline ner --mode full "
                "--redo-skipped --batch-size 2"
                if result.windows_skipped else ""),
             "per output file:"]
    for name, per in sorted(result.by_file.items()):
        lines.append(f"  {name:<40} docs {per['documents']:>5}  run {per['run']:>5}"
                     f"  resumed {per['resumed']:>5}  mentions {per['mentions']:>8,}")
    lines.append("mentions by label (competitors marked *):")
    for label in cfg.get("ner", "labels"):
        n = result.mentions_by_label.get(label, 0)
        mark = "" if label in types else "*"
        lines.append(f"  {label + mark:<24} {n:>9,}   -> {types.get(label, 'competitor')}")
    return lines
