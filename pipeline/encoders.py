"""Two biomedical encoders as retrievers for RQ2, beside BGE-M3.

Whether an encoder that knows biomedical names retrieves better than a
general one:

    S  SapBERT       ``cambridgeltl/SapBERT-from-PubMedBERT-fulltext``: the
                     [CLS] vector of the last layer, normalized
    L  BioLORD-2023  ``FremyCompany/BioLORD-2023``: the mean over the tokens
                     (with the attention mask), normalized, as its
                     sentence-transformers configuration does

Each is a condition like G (BGE-M3, text only): chunk and question as text,
cosine similarity, the same questions in both wordings, the same chunks, the
same relevant chunks, the same measures.

Both read at most 512 tokens, while a chunk has about 1,000. So a chunk is
cut into windows: its tokens, without the special ones, in pieces of at most
the model's length less its special tokens, consecutive pieces sharing
``encoders.overlap`` tokens; each window gets the special tokens and is
encoded, and the chunk scores the cosine of its best window (MaxP). The
chunk stays the unit that is retrieved and scored, as for BM25 and G. The
questions fit in one window; one that does not is cut, and counted.

Nothing is linked or ranked again for the conditions of the retrieval step.
The questions, their source and relevant chunks, and the ranks of A (BM25,
text only) and G (BGE-M3, text only) are the stored retrieval run of the
split. The settings here are a config section of their own, ``encoders``,
so the retrieval step's settings and fingerprint do not change, and its
test run stays readable.

The test questions run once for these encoders, apart from RQ2's run:
``final=True``, refused when ``test_enc_ranks.jsonl`` exists; a finished run
is read back whole (``stored_encoders``).

Outputs and the report hold question ids, chunk ids, ranks, scores, window
counts and model names -- no text. The window vectors kept on disk are
numbers only, like the retrieval step's ``dense_*.npy``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from . import retrieval as R

#: How a window becomes one vector.
POOLINGS = ("cls", "mean")

#: The retrieval-step conditions the encoders are measured against, read back:
#: BM25 on text only, and BGE-M3 on text only.
READ = (R.TEXT, R.DENSE_TEXT)


@dataclass(frozen=True)
class Model:
    """One encoder: its condition key, its name in the report, the Hugging
    Face model with the commit fixed for it, and its pooling."""
    key: str
    name: str
    model: str
    revision: str
    pooling: str


@dataclass(frozen=True)
class Settings:
    models: tuple[Model, ...]
    #: the most tokens a model reads, its special tokens included
    max_tokens: int
    #: tokens that two consecutive windows of a chunk share
    overlap: int
    batch: int
    device: str

    def fingerprint(self, stage19: str, commits: dict[str, str]) -> str:
        """Everything that changes a rank here: the retrieval step's settings (the
        questions, the relevant chunks and A and G come from its run), the
        models with their pooling, the window rule, and the commits actually
        loaded. The batch and the device change no rank."""
        payload = json.dumps(["encoders: windows, the best window per chunk", stage19,
                              [m.__dict__ for m in self.models], self.max_tokens, self.overlap,
                              sorted(commits.items())])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def settings_from(cfg: Any) -> Settings:
    def g(key: str) -> Any:
        return cfg.get("encoders", key)

    models = []
    for m in g("models") or []:
        models.append(Model(str(m["key"]), str(m.get("name") or m["model"]), str(m["model"]),
                            str(m.get("revision") or ""), str(m.get("pooling", "cls"))))
    keys = [m.key for m in models]
    taken = {c.key for c in R.CONDITIONS}
    if not models:
        raise ValueError("encoders.models is empty: nothing to run")
    if len(set(keys)) != len(keys) or taken & set(keys):
        raise ValueError(f"encoders.models: the keys {keys} must differ from each other and from "
                         f"the retrieval step's conditions {sorted(taken)}")
    for m in models:
        if m.pooling not in POOLINGS:
            raise ValueError(f"encoders.models {m.key}: pooling {m.pooling!r}, not one of {POOLINGS}")
    s = Settings(tuple(models), int(g("max_tokens")), int(g("overlap")), int(g("batch")),
                 str(g("device")))
    if s.overlap < 0 or s.max_tokens - 2 <= s.overlap:
        raise ValueError(f"encoders: an overlap of {s.overlap} leaves no new token in a window "
                         f"of {s.max_tokens}")
    return s


def conditions(s: Settings) -> tuple[R.Condition, ...]:
    """The encoders as retrieval-step conditions (text only, like G), so that
    the retrieval step's tables and differences read them alike."""
    return tuple(R.Condition(m.key, f"{m.name}, text only", None, None, "dense") for m in s.models)


# --------------------------------------------------------------------------
# windows and the best window
# --------------------------------------------------------------------------


def windows(n: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """The windows (start, end) over a text of ``n`` tokens: at most ``size``
    tokens each, every two consecutive ones sharing ``overlap``, together
    covering every token. A text that fits is one window, an empty text too.
    The last window is as long as what is left, not moved back to be full:
    that would give it an overlap other than the one set."""
    if size <= overlap:
        raise ValueError(f"a window of {size} tokens with an overlap of {overlap} never moves on")
    out = [(0, min(n, size))]
    while out[-1][1] < n:
        start = out[-1][1] - overlap
        out.append((start, min(n, start + size)))
    return out


def best_window(scores: Any, counts: Any) -> Any:
    """Per chunk the highest of its windows' scores. The windows of a chunk
    are consecutive, and every chunk has at least one."""
    import numpy as np

    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    return np.maximum.reduceat(scores, starts)


# --------------------------------------------------------------------------
# the models
# --------------------------------------------------------------------------


@dataclass
class Encoder:
    """A loaded model, as the stage uses it."""
    #: tokens of text per window: the model's length less its special tokens
    window: int
    #: the commit actually loaded
    commit: str
    #: what was loaded, for the report
    info: dict[str, str]
    #: texts -> their token ids, without special tokens
    tokenize: Callable[[Sequence[str]], list[list[int]]]
    #: windows of token ids -> an (n, dim) array of unit vectors; each window
    #: gets the special tokens, one longer than ``window`` is cut
    encode: Callable[[Sequence[Sequence[int]]], Any]


#: (the model, the settings) -> the loaded model. Tests pass a fake.
Loader = Callable[[Model, Settings], Encoder]


def load_encoder(m: Model, s: Settings, progress: bool = True) -> Encoder:
    """A model read with transformers alone, as ``retrieval.load_encoder``
    reads BGE-M3, from its safetensors weights; 16-bit on a GPU. Windows are
    encoded shortest first, in batches, padded on the right."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    from .ner import resolve_device

    device = resolve_device(s.device)
    kwargs = {"revision": m.revision} if m.revision else {}
    tok = AutoTokenizer.from_pretrained(m.model, **kwargs)
    model = AutoModel.from_pretrained(
        m.model, use_safetensors=True,
        dtype=torch.float16 if device != "cpu" else torch.float32, **kwargs)
    model.eval()
    model.to(device)
    commit = str(getattr(model.config, "_commit_hash", "") or m.revision or "unknown")
    before, after = special_tokens(tok)
    window = s.max_tokens - len(before) - len(after)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    def tokenize(texts: Sequence[str]) -> list[list[int]]:
        # verbose=False: the texts are longer than the model reads on purpose,
        # and are cut into windows here, so the tokenizer's warning is noise
        return [list(x) for x in tok(list(texts), add_special_tokens=False,
                                     verbose=False)["input_ids"]]

    def encode(pieces: Sequence[Sequence[int]]) -> Any:
        pieces = [list(p)[:window] for p in pieces]
        out = np.zeros((len(pieces), model.config.hidden_size), dtype=np.float32)
        order = sorted(range(len(pieces)), key=lambda i: len(pieces[i]))
        t0, shown = time.monotonic(), 0
        for k in range(0, len(order), s.batch):
            idx = order[k:k + s.batch]
            ids = [before + pieces[i] + after for i in idx]
            width = max(len(x) for x in ids)
            input_ids = torch.full((len(ids), width), pad, dtype=torch.long)
            mask = torch.zeros((len(ids), width), dtype=torch.long)
            for j, x in enumerate(ids):
                input_ids[j, :len(x)] = torch.tensor(x, dtype=torch.long)
                mask[j, :len(x)] = 1
            input_ids, mask = input_ids.to(device), mask.to(device)
            with torch.no_grad():
                h = model(input_ids=input_ids, attention_mask=mask).last_hidden_state.float()
            if m.pooling == "cls":
                v = h[:, 0]
            else:
                w = mask.unsqueeze(-1).float()
                v = (h * w).sum(1) / w.sum(1).clamp(min=1e-9)
            out[idx] = torch.nn.functional.normalize(v, dim=-1).cpu().numpy()
            done = k + len(idx)
            if progress and len(pieces) > 1000 and (done - shown >= 5000 or done == len(pieces)):
                shown = done
                print(f"    {m.key}: {done:,} of {len(pieces):,} windows "
                      f"({time.monotonic() - t0:.0f}s)", file=sys.stderr, flush=True)
        return out

    return Encoder(window, commit, {"model": m.model, "commit": commit, "device": device,
                                    "pooling": m.pooling}, tokenize, encode)


def special_tokens(tok: Any, probe: str = "a") -> tuple[list[int], list[int]]:
    """The special token ids the tokenizer puts before and after one text
    ([CLS] and [SEP] for SapBERT, <s> and </s> for BioLORD), read off a probe
    encoded with and without them. Transformers 5 has no
    ``build_inputs_with_special_tokens`` on its fast tokenizers, and this
    reads the same from the tokenizer's own rule in any version."""
    full = list(tok(probe, add_special_tokens=True)["input_ids"])
    bare = list(tok(probe, add_special_tokens=False)["input_ids"])
    for i in range(len(full) - len(bare) + 1):
        if full[i:i + len(bare)] == bare:
            return full[:i], full[i + len(bare):]
    raise ValueError(f"the tokenizer's special tokens around {probe!r} could not be told apart: "
                     f"{full} against {bare}")


def chunk_windows(cfg: Any, s: Settings, m: Model, enc: Encoder,
                  chunks: Sequence[R.Chunk]) -> tuple[Any, Any, bool]:
    """(the vectors of every window of every chunk, chunk by chunk; the
    number of windows per chunk; read from disk). Kept under
    ``outputs/retrieval/enc_<key>_<hash>.npz``, as ``retrieval.chunk_vectors``
    keeps BGE-M3's: the hash covers the model, its commit, the pooling, the
    window rule and every chunk's text, so the test run only encodes its
    questions."""
    import numpy as np

    h = hashlib.sha256()
    for c in chunks:
        h.update(c.id.encode("utf-8") + b"\0" + c.text.encode("utf-8") + b"\1")
    key = hashlib.sha256(json.dumps([m.model, enc.commit, m.pooling, s.max_tokens, enc.window,
                                     s.overlap, h.hexdigest()]).encode("utf-8")).hexdigest()[:16]
    path = R.retrieval_dir(cfg) / f"enc_{m.key}_{key}.npz"
    if path.exists():
        with np.load(path) as z:
            return z["vectors"].astype(np.float32), z["windows"].astype(np.int64), True
    pieces, counts = [], []
    for tokens in enc.tokenize([c.text for c in chunks]):
        cut = windows(len(tokens), enc.window, s.overlap)
        counts.append(len(cut))
        pieces += [tokens[a:b] for a, b in cut]
    vec = np.asarray(enc.encode(pieces)).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.stem + ".part.npz")         # never a half-written file under the key
    np.savez(part, vectors=vec, windows=np.asarray(counts, dtype=np.int32))
    part.replace(path)
    return vec.astype(np.float32), np.asarray(counts, dtype=np.int64), False   # as a later run reads it


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------


class EncodersTestDone(RuntimeError):
    """The test questions have been run for the encoders (once, apart from RQ2)."""


def run_encoders(cfg: Any, split: str = "dev", final: bool = False, loader: Loader | None = None,
                 corpus: R.Corpus | None = None, progress: bool = True) -> R.RetrievalResult:
    """Rank the corpus for every question of ``split`` with each encoder,
    both wordings, from the retrieval-step run of the split read back. ``loader``
    None loads the models (a GPU); pass a function for tests. The test split
    needs ``final=True`` and runs once."""
    import numpy as np

    t0 = time.monotonic()
    s = settings_from(cfg)
    out_dir = R.retrieval_dir(cfg)
    if split == "test":
        if not final:
            raise EncodersTestDone("the test questions run once for the encoders, at the end: "
                                   "final=True")
        if (out_dir / "test_enc_ranks.jsonl").exists():
            raise EncodersTestDone("the test questions have been run for the encoders already "
                                   "(outputs/retrieval/test_enc_ranks.jsonl): once only")
    base = R.stored_result(cfg, split, final=final, corpus=corpus)
    chunks = base.corpus.chunks
    index_of = {c.id: i for i, c in enumerate(chunks)}
    problems = list(base.problems)
    ran = {c.key for c in base.conditions}
    if not set(READ) <= ran:
        problems.append(f"the stored retrieval-step run has no {', '.join(k for k in READ if k not in ran)}"
                        " (retrieval.dense off?): the differences against it are left out")
    gone = {cid for top in base.tops.values() for cid, _ in top} - set(index_of)
    if gone:
        problems.append(f"{len(gone)} chunks of the stored retrieval-step run are not among the chunks "
                        "now: the corpus run changed since, and the encoders rank another corpus")
    loader = loader or (lambda m, st: load_encoder(m, st, progress))

    keep = [c for c in base.conditions if c.key in READ]
    ranks = {k: r for k, r in base.ranks.items() if k[2] in READ}
    tops = {k: t for k, t in base.tops.items() if k[2] in READ}
    info = {"from": base.info.get("read back", "")}
    commits: dict[str, str] = {}
    pairs = [(q, w) for q in base.questions for w in R.WORDINGS]
    for m in s.models:
        enc = loader(m, s)
        commits[m.key] = enc.commit
        vectors, counts, cached = chunk_windows(cfg, s, m, enc, chunks)
        if progress:
            print(f"  encoders: {m.key} chunk windows {'read from disk' if cached else 'encoded'} "
                  f"({time.monotonic() - t0:.0f}s)", file=sys.stderr, flush=True)
        tokens = enc.tokenize([q.text[w] for q, w in pairs])
        long = sum(1 for t in tokens if len(t) > enc.window)
        qvec = enc.encode(tokens)
        for (q, w), v in zip(pairs, qvec):
            sc = best_window(vectors @ np.asarray(v, dtype=np.float32), counts)
            targets = [index_of[c] for c in base.relevant[q.id]]
            ranks[(q.id, w, m.key)] = min(R.dense_rank(sc, t) for t in targets)
            tops[(q.id, w, m.key)] = [(chunks[i].id, round(float(sc[i]), 4))
                                      for i in R.dense_top(sc, R.TOP_LISTED)]
        info.update({f"{m.key} {k}": v for k, v in enc.info.items()})
        info[f"{m.key} chunk windows"] = "read from disk" if cached else "encoded now"
        info[f"{m.key} windows"] = (f"{int(counts.sum()):,} over {len(counts):,} chunks; "
                                    f"{int((counts > 1).sum()):,} chunks need more than one, "
                                    f"at most {int(counts.max())} in one chunk; "
                                    f"questions longer than one window {long}")
        del enc, vectors
        _free_memory()
        if progress:
            print(f"  encoders: {m.key} ranked ({time.monotonic() - t0:.0f}s)", file=sys.stderr,
                  flush=True)
    info["window rule"] = (f"at most {s.max_tokens} tokens with the special ones, "
                           f"{s.overlap} shared by consecutive windows, the best window per chunk")
    info["encoders fingerprint"] = s.fingerprint(base.settings.fingerprint(), commits)
    result = R.RetrievalResult(split, base.settings, base.corpus, base.questions, base.sources,
                               base.relevant, base.links, ranks, tops, time.monotonic() - t0, info,
                               problems, base.names, tuple(keep) + conditions(s))
    write_outputs(cfg, result, commits)
    return result


def _free_memory() -> None:
    """The next model gets the GPU to itself."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def write_outputs(cfg: Any, result: R.RetrievalResult, commits: dict[str, str]) -> list[Path]:
    """``<split>_enc_run.json`` (settings, the commits loaded, time, info,
    problems) and ``<split>_enc_ranks.jsonl`` (per question the ranks and top
    chunks of each encoder, and the ranks of A and G as this run read them).
    The run file first: the ranks file marks the test run as done."""
    out_dir = R.retrieval_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = result.info["encoders fingerprint"]
    mine = [c.key for c in result.conditions if c.key not in READ]
    read = [c.key for c in result.conditions if c.key in READ]
    run = out_dir / f"{result.split}_enc_run.json"
    run.write_text(json.dumps({"settings": fp, "the retrieval step settings": result.settings.fingerprint(),
                               "commits": commits, "seconds": result.seconds, "info": result.info,
                               "problems": result.problems}, indent=1),
                   encoding="utf-8", newline="\n")
    path = out_dir / f"{result.split}_enc_ranks.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for q in result.questions:
            fh.write(json.dumps({
                "id": q.id, "source": result.sources[q.id], "relevant": result.relevant[q.id],
                "settings": fp,
                "ranks": {w: {k: result.ranks[(q.id, w, k)] for k in mine} for w in R.WORDINGS},
                "top": {w: {k: result.tops[(q.id, w, k)] for k in mine} for w in R.WORDINGS},
                "the retrieval step": {w: {k: result.ranks[(q.id, w, k)] for k in read}
                             for w in R.WORDINGS}}) + "\n")
    return [run, path]


def stored_encoders(cfg: Any, split: str = "dev", final: bool = False,
                    corpus: R.Corpus | None = None) -> R.RetrievalResult:
    """The last encoder run of a split read back from its files -- nothing
    encoded or ranked again, as for the retrieval step. The test split needs
    ``final=True``. A and G are read from the retrieval step's files as the run read
    them; if they differ now from the copies the run kept, the report says
    PROBLEM."""
    if split == "test" and not final:
        raise EncodersTestDone("reading the encoders' test run back is part of the final "
                               "analysis: final=True")
    out_dir = R.retrieval_dir(cfg)
    path, run_path = out_dir / f"{split}_enc_ranks.jsonl", out_dir / f"{split}_enc_run.json"
    for p in (path, run_path):
        if not p.exists():
            raise FileNotFoundError(f"{p.name} not found: run the retrieval-encoders step with --split {split} "
                                    "first")
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    run = json.loads(run_path.read_text(encoding="utf-8"))
    s = settings_from(cfg)
    base = R.stored_result(cfg, split, final=final, corpus=corpus)
    fp = s.fingerprint(base.settings.fingerprint(), run.get("commits", {}))
    made = {r.get("settings") for r in rows}
    if made != {fp} or run.get("settings") != fp:
        raise ValueError(f"the stored encoder ranks were made with the settings "
                         f"{sorted(map(str, made))}, not the ones in force ({fp})")
    mine = list(rows[0]["ranks"]["1"]) if rows else []
    by_key = {c.key: c for c in conditions(s)}
    ranks = {k: r for k, r in base.ranks.items() if k[2] in READ}
    tops = {k: t for k, t in base.tops.items() if k[2] in READ}
    for r in rows:
        for w in R.WORDINGS:
            for k in mine:
                ranks[(r["id"], w, k)] = r["ranks"][w][k]
                tops[(r["id"], w, k)] = [(cid, x) for cid, x in r["top"][w][k]]
    problems = list(run.get("problems", [])) + against_stage19(base, rows)
    info = {**run.get("info", {}), "read back": f"{path.name}, nothing encoded or ranked again"}
    keep = tuple(c for c in base.conditions if c.key in READ)
    return R.RetrievalResult(split, base.settings, base.corpus, base.questions, base.sources,
                             base.relevant, base.links, ranks, tops, float(run.get("seconds", 0.0)),
                             info, problems, base.names, keep + tuple(by_key[k] for k in mine))


def against_stage19(base: R.RetrievalResult, rows: Sequence[dict[str, Any]]) -> list[str]:
    """PROBLEM lines where the retrieval step's stored run differs now from the one the
    encoder run read: other questions, other relevant chunks, or other ranks
    of A or G (the retrieval step was run again since)."""
    out = []
    if [r["id"] for r in rows] != [q.id for q in base.questions]:
        out.append("the questions differ from those of the stored retrieval-step run")
        return out
    relevant = sum(1 for r in rows if r["relevant"] != base.relevant[r["id"]])
    if relevant:
        out.append(f"{relevant} questions have other relevant chunks in the stored retrieval-step run now")
    for k in READ:
        differ = sum(1 for r in rows for w in R.WORDINGS
                     if k in r["the retrieval step"][w] and r["the retrieval step"][w][k] != base.ranks.get((r["id"], w, k)))
        if differ:
            out.append(f"{differ} ranks of {k} read back from the retrieval step now differ from those the "
                       "encoder run read: the retrieval step was run again since")
    return out


# --------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------


def report_lines(result: R.RetrievalResult) -> list[str]:
    s = result.settings
    info = result.info
    ids = [q.id for q in result.questions]
    mine = [c for c in result.conditions if c.key not in READ]
    read = [c.key for c in result.conditions if c.key in READ]
    n_src = len({result.sources[q] for q in ids})
    changed = [q.id for q in result.questions if q.text["1"] != q.text["2"]]
    out = [f"encoders (RQ2), {result.split} questions: {len(ids)} "
           f"from {n_src} source chunks, over {len(result.corpus.chunks):,} chunks "
           f"({result.seconds / 60:.1f} min)",
           f"  read back from the retrieval step, nothing ranked again: {', '.join(read)} ({R.TEXT} BM25 text "
           f"only, {R.DENSE_TEXT} BGE-M3 text only); the retrieval step settings {s.fingerprint()}",
           f"  windows: {info.get('window rule', '')}"]
    for c in mine:
        k = c.key
        out.append(f"  {k} {info.get(f'{k} model', '')} at {info.get(f'{k} commit', '')[:12]}, "
                   f"pooling {info.get(f'{k} pooling', '')}, device {info.get(f'{k} device', '')}, "
                   f"chunk windows {info.get(f'{k} chunk windows', '')}")
        out.append(f"    windows: {info.get(f'{k} windows', '')}")
    out.append(f"  encoders fingerprint {info.get('encoders fingerprint', '')}")
    for p in result.problems:
        out.append(f"  PROBLEM {p}")
    named = [(c.key, c.name.removesuffix(", text only")) for c in mine]
    pairs = ([(k, R.TEXT, f"{n} against BM25") for k, n in named]
             + [(k, R.DENSE_TEXT, f"{n} against BGE-M3") for k, n in named])
    for w, title in (("1", "wording 1 (as written)"), ("2", "wording 2 (NCIt names swapped)")):
        out += ["", f"  == {title} =="] + R.condition_table(result, w, ids)
        out += [f"  differences (95% intervals: source chunks resampled {s.bootstrap} times, "
                "with their questions; paired):"]
        out += R.difference_lines(result, ids, w, w, pairs)
        out += R.type_lines(result, w)
    if changed:
        out += ["", f"  == wording 1 -> 2, the {len(changed)} questions whose wording changed =="]
        out += [f"    {'condition':<{R.NAME_WIDTH + 2}} MRR 1  MRR 2   R@10 1  R@10 2"]
        for c in result.conditions:
            m1 = R.measures(result.ranks[(q, "1", c.key)] for q in changed)
            m2 = R.measures(result.ranks[(q, "2", c.key)] for q in changed)
            out.append(f"    {c.key} {c.name:<{R.NAME_WIDTH}} {m1['MRR']:6.3f} {m2['MRR']:6.3f}   "
                       f"{m1['R@10']:6.1f} {m2['R@10']:6.1f}")
        out += ["  change from wording 1 to 2 (95% intervals, paired):"]
        out += R.difference_lines(result, changed, "1", "2", [(c.key, c.key, c.name) for c in mine])
        same = {c.key: sum(1 for q in changed if (result.ranks[(q, "1", c.key)] <= 10)
                           == (result.ranks[(q, "2", c.key)] <= 10)) for c in mine}
        out.append("    same top-10 outcome in both wordings: "
                   + ", ".join(f"{k} {v}/{len(changed)}" for k, v in same.items()))
    return out
