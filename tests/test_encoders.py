"""Two biomedical encoders for RQ2, without a model download.

What matters most:

* a chunk is cut into windows that cover every token and overlap as set, a
  short text is one window, and the chunk scores its best window (MaxP);
* nothing is linked or ranked again for the retrieval step: the questions, the relevant
  chunks and the ranks of A and F are its stored run, read back, and a retrieval-step
  run that changed since is a PROBLEM on read-back;
* the retrieval step's settings and fingerprint do not change with the new config
  section, so its single test run stays readable;
* the test questions run once for the encoders, and a finished run is read
  back whole;
* nothing written or reported holds a word of text.
"""

from __future__ import annotations

import json
from collections import Counter

import pytest

from pipeline import encoders as E
from pipeline import retrieval as R
from tests.test_gold import SENTENCE, fake_predict, sn, work  # noqa: F401 -- fixtures
from tests.test_retrieval import _setup, fake_encoder

np = pytest.importorskip("numpy")


def fake_loader():
    """Each word a token; a window's vector is the letter counts of its words,
    as ``fake_encoder`` gives for a whole text. The model's length counts two
    special tokens, as SapBERT's and BioLORD's do. ``calls`` records how many
    windows each model encoded per call."""
    vocab: dict[str, int] = {}
    words: list[str] = []
    calls: list[tuple[str, int]] = []

    def load(m, s):
        window = s.max_tokens - 2

        def tokenize(texts):
            out = []
            for t in texts:
                ids = []
                for w in t.lower().split():
                    if w not in vocab:
                        vocab[w] = len(words)
                        words.append(w)
                    ids.append(vocab[w])
                out.append(ids)
            return out

        def encode(pieces):
            calls.append((m.key, len(pieces)))
            return fake_encoder()([" ".join(words[i] for i in p[:window]) for p in pieces])

        commit = f"commit-{m.key}"
        return E.Encoder(window, commit, {"model": m.model, "commit": commit, "device": "cpu",
                                          "pooling": m.pooling}, tokenize, encode)

    load.calls = calls
    load.words = words
    return load


def _chunk(cid, text):
    return R.Chunk(cid, cid.split("#")[0], 0, "IMM_Publication", 0, len(text), text,
                   {k: Counter() for k in R.ANSWERS})


def _small_windows(work, max_tokens=16, overlap=4):
    work.raw["encoders"] = {**work.raw.get("encoders", {}), "max_tokens": max_tokens,
                            "overlap": overlap}


# --------------------------------------------------------------------------
# windows and the best window
# --------------------------------------------------------------------------


def test_the_windows_cover_every_token_and_overlap_as_set():
    for size, overlap in ((10, 3), (510, 64)):
        for n in (1, size - 1, size, size + 1, 2 * size, 1000, 1706, 3001):
            w = E.windows(n, size, overlap)
            assert w[0][0] == 0 and w[-1][1] == n
            assert all(0 < b - a <= size for a, b in w)
            assert all(b1 - a2 == overlap for (_, b1), (a2, _) in zip(w, w[1:]))
            assert set().union(*(range(a, b) for a, b in w)) == set(range(n))
    assert E.windows(1000, 510, 64) == [(0, 510), (446, 956), (892, 1000)]   # a median chunk


def test_a_short_text_is_one_window_and_an_overlap_that_never_moves_on_is_refused():
    assert E.windows(10, 10, 3) == [(0, 10)]
    assert E.windows(3, 10, 3) == [(0, 3)]
    assert E.windows(0, 10, 3) == [(0, 0)]                  # an empty chunk is still scored
    with pytest.raises(ValueError):
        E.windows(20, 4, 4)


def test_a_chunk_scores_the_best_of_its_windows():
    scores = np.array([0.1, 0.7, 0.3, 0.2, 0.9, 0.4], dtype=np.float32)
    assert E.best_window(scores, np.array([3, 1, 2])).tolist() == pytest.approx([0.7, 0.2, 0.9])


def test_a_chunk_is_found_by_its_best_window_not_by_its_whole_text(work):
    _small_windows(work, max_tokens=8, overlap=2)                # windows of 6 words
    s = E.settings_from(work)
    filler = " ".join(["zzz"] * 20)
    chunks = [_chunk("a#0", filler + " vancomycin given " + filler),   # the words in one window
              _chunk("b#0", "vancomycin " + " ".join(["qqq"] * 3)),
              _chunk("c#0", "the culture grew")]
    load = fake_loader()
    m = s.models[0]
    enc = load(m, s)
    vectors, counts, cached = E.chunk_windows(work, s, m, enc, chunks)
    n = len(E.windows(42, 6, 2))
    assert not cached and counts.tolist() == [n, 1, 1]
    q = enc.encode(enc.tokenize(["vancomycin given"]))[0]
    sc = E.best_window(vectors @ q, counts)
    whole = fake_encoder()([c.text for c in chunks]) @ q
    assert sc[0] == pytest.approx(float((vectors[:n] @ q).max()), abs=1e-6)
    assert R.dense_rank(sc, 0) == 1                              # by its best window, first
    assert R.dense_rank(whole, 0) > 1                            # the whole text would bury it


def test_chunk_windows_are_encoded_once_and_read_from_disk_after(work):
    _small_windows(work)
    s = E.settings_from(work)
    chunks = [_chunk("a#0", "vancomycin was given"), _chunk("b#0", " ".join(["grew"] * 40))]
    load = fake_loader()
    m = s.models[0]
    first, counts, cached = E.chunk_windows(work, s, m, load(m, s), chunks)
    again, counts2, cached2 = E.chunk_windows(work, s, m, load(m, s), chunks)
    assert (cached, cached2) == (False, True) and load.calls == [("S", int(counts.sum()))]
    assert np.array_equal(first, again) and counts.tolist() == counts2.tolist() == [1, 4]
    _small_windows(work, overlap=5)                              # another window rule: again
    E.chunk_windows(work, E.settings_from(work), m, load(m, s), chunks)
    assert len(load.calls) == 2
    assert not list(R.retrieval_dir(work).glob("*.part.npz"))


# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------


def test_the_retrieval_fingerprint_is_unchanged_by_the_encoder_section(work):
    # the stored retrieval run must stay readable when the encoders change
    before = R.settings_from(work).fingerprint()
    work.raw["encoders"] = {"max_tokens": 256, "overlap": 32, "batch": 2, "device": "cpu",
                            "models": [{"key": "S", "model": "x", "pooling": "mean"}]}
    assert R.settings_from(work).fingerprint() == before


def test_the_encoders_fingerprint_follows_the_models_the_windows_and_the_commits(work):
    s = E.settings_from(work)
    assert [(m.key, m.pooling) for m in s.models] == [("S", "cls"), ("L", "mean")]
    assert all(len(m.revision) == 40 for m in s.models)          # commits fixed before any run
    fp = s.fingerprint("0d26ffd3b3e4", {"S": "a", "L": "b"})
    assert fp != s.fingerprint("0d26ffd3b3e4", {"S": "a", "L": "c"})      # another commit loaded
    assert fp != s.fingerprint("other", {"S": "a", "L": "b"})              # another retrieval-step run
    work.raw["encoders"] = {"batch": 1, "device": "cpu"}                   # speed only
    assert E.settings_from(work).fingerprint("0d26ffd3b3e4", {"S": "a", "L": "b"}) == fp
    work.raw["encoders"] = {"overlap": 63}                                 # the window rule
    assert E.settings_from(work).fingerprint("0d26ffd3b3e4", {"S": "a", "L": "b"}) != fp


def test_bad_encoder_settings_are_refused(work):
    work.raw["encoders"] = {"models": [{"key": "G", "model": "x"}]}        # the retrieval step's G
    with pytest.raises(ValueError, match="must differ"):
        E.settings_from(work)
    work.raw["encoders"] = {"models": [{"key": "S", "model": "x", "pooling": "max"}]}
    with pytest.raises(ValueError, match="pooling"):
        E.settings_from(work)
    work.raw["encoders"] = {"max_tokens": 66, "overlap": 64}
    with pytest.raises(ValueError, match="no new token"):
        E.settings_from(work)


# --------------------------------------------------------------------------
# the stage, end to end on the fixture corpus
# --------------------------------------------------------------------------


def _ran(work, sn, split="dev"):
    """The retrieval step run on the split, with BGE-M3 faked, as the encoders find it."""
    linker = _setup(work, sn)
    return R.run_retrieval(work, split, final=split == "test", linker=linker,
                           encoder=fake_encoder(), progress=False)


def _words(result):
    return {w for w in (SENTENCE + " " + " ".join(q.text[k] for q in result.questions
                                                    for k in R.WORDINGS)).split()
            if len(w) > 6 and w.isalpha()}


def test_the_encoders_run_and_report_on_dev_from_the_stored_stage_19_run(work, sn):
    ran = _ran(work, sn)
    _small_windows(work)
    load = fake_loader()
    result = E.run_encoders(work, "dev", loader=load, progress=False)
    assert [c.key for c in result.conditions] == ["A", "G", "S", "L"]
    assert not result.problems
    q = result.questions[0]
    for w in R.WORDINGS:
        for k in ("A", "G"):                                    # read back, not ranked again
            assert result.ranks[(q.id, w, k)] == ran.ranks[(q.id, w, k)]
            assert result.tops[(q.id, w, k)] == ran.tops[(q.id, w, k)]
        for k in ("S", "L"):
            assert 1 <= result.ranks[(q.id, w, k)] <= len(result.corpus.chunks)
            assert len(result.tops[(q.id, w, k)]) == min(R.TOP_LISTED, len(result.corpus.chunks))
    assert result.relevant == ran.relevant and result.sources == ran.sources
    assert "chunks need more than one" in result.info["S windows"]
    assert result.info["S commit"] == "commit-S" and result.info["L pooling"] == "mean"
    body = "\n".join(E.report_lines(result))
    for line in ("wording 1 (as written)", "wording 2 (NCIt names swapped)", "S - A", "L - A",
                 "S - G", "L - G", "MRR by entity type", "wording 1 -> 2",
                 "same top-10 outcome in both wordings: S", "the best window per chunk",
                 "encoders fingerprint " + result.info["encoders fingerprint"]):
        assert line in body, line
    assert "PROBLEM" not in body
    # the report's A and G rows are the retrieval step's own
    for w in R.WORDINGS:
        rows = R.condition_table(result, w, [q.id])
        assert [r for r in R.condition_table(ran, w, [q.id]) if r.split()[0] in ("A", "G")] == [
            r for r in rows if r.split()[0] in ("A", "G")]
    words = _words(result)
    out = R.retrieval_dir(work)
    for f in ("dev_enc_ranks.jsonl", "dev_enc_run.json"):
        text = (out / f).read_text(encoding="utf-8")
        assert not any(w in text for w in words), f
    assert not any(w in body for w in words)


def test_a_second_run_reads_the_chunk_windows_from_disk_and_encodes_only_the_questions(work, sn):
    _ran(work, sn)
    _small_windows(work)
    load = fake_loader()
    E.run_encoders(work, "dev", loader=load, progress=False)
    first = list(load.calls)
    again = E.run_encoders(work, "dev", loader=load, progress=False)
    later = load.calls[len(first):]
    assert again.info["S chunk windows"] == again.info["L chunk windows"] == "read from disk"
    assert later == [("S", 2), ("L", 2)]                         # one question, two wordings


def test_the_test_questions_run_once_for_the_encoders_and_are_read_back_whole(work, sn):
    _ran(work, sn, "test")
    _small_windows(work)
    load = fake_loader()
    with pytest.raises(E.EncodersTestDone):
        E.run_encoders(work, "test", loader=load, progress=False)
    result = E.run_encoders(work, "test", final=True, loader=load, progress=False)
    with pytest.raises(E.EncodersTestDone):
        E.run_encoders(work, "test", final=True, loader=load, progress=False)
    with pytest.raises(E.EncodersTestDone):
        E.stored_encoders(work, "test")
    back = E.stored_encoders(work, "test", final=True)
    assert [c.key for c in back.conditions] == ["A", "G", "S", "L"]
    assert back.ranks == result.ranks and back.tops == result.tops
    assert E.report_lines(back)[1:] == E.report_lines(result)[1:]       # the seconds aside
    assert "nothing encoded or ranked again" in back.info["read back"]
    row = json.loads((R.retrieval_dir(work) / "test_enc_ranks.jsonl").read_text(
        encoding="utf-8").splitlines()[0])
    assert row["settings"] == result.info["encoders fingerprint"]
    assert sorted(row["ranks"]["1"]) == ["L", "S"] and sorted(row["the retrieval step"]["1"]) == ["A", "G"]
    _small_windows(work, overlap=5)                              # other settings: refused
    with pytest.raises(ValueError, match="settings"):
        E.stored_encoders(work, "test", final=True)


def test_a_stage_19_run_that_changed_since_is_a_problem_on_read_back(work, sn):
    _ran(work, sn)
    _small_windows(work)
    E.run_encoders(work, "dev", loader=fake_loader(), progress=False)
    assert not E.stored_encoders(work, "dev").problems
    path = R.retrieval_dir(work) / "dev_ranks.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["ranks"]["2"]["G"] += 1                              # the retrieval step run again, G moved
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    problems = E.stored_encoders(work, "dev").problems
    assert problems == ["1 ranks of G read back from the retrieval step now differ from those the encoder "
                        "run read: the retrieval step was run again since"]
    assert "PROBLEM 1 ranks of G" in "\n".join(E.report_lines(E.stored_encoders(work, "dev")))


# --------------------------------------------------------------------------
# the real loader, on a tiny model built here (no download)
# --------------------------------------------------------------------------


def test_the_special_tokens_are_read_off_the_tokenizer():
    def bert(text, add_special_tokens):                 # [CLS] text [SEP]
        ids = [7, 8][:len(text.split())]
        return {"input_ids": [101] + ids + [102] if add_special_tokens else ids}

    def appends(text, add_special_tokens):              # text </s>
        return {"input_ids": [5] + ([2] if add_special_tokens else [])}

    assert E.special_tokens(bert) == ([101], [102])
    assert E.special_tokens(appends) == ([], [2])


def test_the_real_encoder_adds_the_special_tokens_cuts_and_pools_as_set(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + (
        "the culture grew vancomycin was given to patient a b c".split())
    (tmp_path / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tok = transformers.BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt"))
    tok.save_pretrained(tmp_path)
    torch.manual_seed(0)
    config = transformers.BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                                     num_attention_heads=2, intermediate_size=32,
                                     max_position_embeddings=32)
    model = transformers.BertModel(config).eval()
    model.save_pretrained(tmp_path)
    s = E.Settings((), max_tokens=8, overlap=2, batch=2, device="cpu")
    short, long = "the culture grew", "vancomycin was given to the patient a b c"
    for pooling in E.POOLINGS:
        enc = E.load_encoder(E.Model("S", "tiny", str(tmp_path), "", pooling), s, progress=False)
        assert enc.window == 6                                   # 8 less [CLS] and [SEP]
        assert E.special_tokens(tok) == ([tok.cls_token_id], [tok.sep_token_id])
        ids = enc.tokenize([short, long])
        assert ids[0] == tok.convert_tokens_to_ids(short.split())    # no special tokens
        v = enc.encode([ids[0], ids[1][:6]])
        assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
        # as the model reads the text with its special tokens, one at a time
        with torch.no_grad():
            h = model(**tok(short, return_tensors="pt")).last_hidden_state[0]
        want = h[0] if pooling == "cls" else h.mean(0)
        want = (want / want.norm()).numpy()
        assert np.allclose(v[0], want, atol=1e-5)                # padding beside a longer one aside
        assert np.allclose(enc.encode([ids[1]])[0], v[1], atol=1e-5)   # longer than a window: cut
