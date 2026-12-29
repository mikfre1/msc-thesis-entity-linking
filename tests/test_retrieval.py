"""Retrieval over the linked corpus (RQ2), without a model.

What matters most:

* BM25 ranks as defined (Lucene's idf, ties in corpus order, a chunk without a
  shared word after every chunk with one), and the codes match like words but
  do not make a chunk longer;
* the conditions differ only in the codes on the chunks and on the question,
  and E puts the question's gold concepts on the question side;
* the question is linked by the corpus run's own approaches;
* the second wording swaps between a standard name and its short form, never
  to a brand or chemical name;
* a copy of the evidence elsewhere counts as relevant, a short phrase does not;
* the test questions run once, with ``final=True``; a run stopped in the
  embedding model keeps its BM25 results and is continued only unchanged;
* nothing written or reported holds a word of text.
"""

from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from pipeline import gold as G
from pipeline import link_corpus as LC
from pipeline import retrieval as R
from tests.test_gold import SENTENCE, fake_predict, sn, work, write_gold_set  # noqa: F401 -- fixtures
from tests.test_link import fake_scorer

np = pytest.importorskip("numpy")


def fake_encoder():
    """Letter counts as unit vectors: texts with the same letters are close."""
    calls = []

    def enc(texts):
        calls.append(len(texts))
        out = np.zeros((len(texts), 26), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t.lower():
                if "a" <= ch <= "z":
                    out[i, ord(ch) - 97] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n

    enc.stats = {"cut": 0}
    enc.calls = calls
    return enc


# --------------------------------------------------------------------------
# BM25 and ranks
# --------------------------------------------------------------------------


def _bags(*texts):
    return [Counter(R.words_of(t)) for t in texts]


def test_bm25_prefers_the_rarer_shared_word_and_the_shorter_chunk():
    docs = _bags("vancomycin was given", "the culture grew", "the culture grew and grew again",
                 "nothing to see")
    bm = R.BM25(docs, 1.2, 0.75)
    s = bm.scores(R.words_of("vancomycin culture"))
    assert set(s) == {0, 1, 2}                          # doc 3 shares no word
    assert s[0] > s[1] > s[2]                           # rarer word first, then the shorter chunk
    assert all(v > 0 for v in bm.idf.values())          # Lucene's idf is never negative


def test_ranks_break_ties_in_corpus_order_and_put_zeros_last():
    scores = {2: 1.0, 5: 3.0, 7: 1.0}
    assert R.rank_of(scores, 5) == 1
    assert R.rank_of(scores, 2) == 2 and R.rank_of(scores, 7) == 3
    assert R.rank_of(scores, 0) == 4                    # zeros after every match, in order
    assert R.rank_of(scores, 6) == 3 + 4 + 1            # the 3 matches, then zeros 0, 1, 3, 4
    assert [i for i, _ in R.top(scores, 5, 10)] == [5, 2, 7, 0, 1]


def test_codes_are_words_no_text_can_make():
    assert R.code_token("C14206") == "ncit_c14206"
    assert "ncit_c14206" not in R.words_of("NCIt C14206, ncit c14206")
    assert R.words_of("E. coli, β-Lactam") == ["e", "coli", "β", "lactam"]


def test_the_conditions_differ_only_in_the_codes():
    chunk = R.Chunk("d#0", "d", 0, "IMM_Publication", 0, 10, "E. coli grew",
                    {k: Counter({"C14206": 2}) for k in R.ANSWERS})
    words = Counter(R.words_of(chunk.text))
    assert R.chunk_bag(chunk, words, None) == words
    assert R.chunk_bag(chunk, words, "enhanced_glinker")["ncit_c14206"] == 2   # once per mention
    q = R.Question("q1", "dev-imm-01", "dev", {"1": "Did E. coli grow?", "2": "x"},
                   [{"type": "microorganism", "concept": "C14206", "name": "Escherichia coli",
                     "surface": "E. coli"}], "E. coli grew")
    links = R.QuestionLinks({"simple_dictionary": Counter(), "enhanced_dictionary": Counter(),
                             "enhanced_glinker": Counter({"C99": 1})}, [])
    assert R.query_bag(q, "1", links, None) == R.words_of("Did E. coli grow?")
    assert R.query_bag(q, "1", links, "enhanced_glinker")[-1] == "ncit_c99"
    assert R.query_bag(q, "1", links, R.GOLD)[-1] == "ncit_c14206"        # E: the gold concept
    assert [c.key for c in R.BM25_CONDITIONS] == ["A", "B", "C", "D", "E", "F"]
    by_key = {c.key: c for c in R.BM25_CONDITIONS}
    f = by_key[R.GOLD_QUESTION]
    assert f.chunks == "enhanced_glinker" and f.question == R.GOLD
    c = by_key[R.SIMPLE_GLINKER]                                 # the simple GLinker's codes
    assert (c.chunks, c.question) == ("simple_glinker", "simple_glinker")


def test_a_chunk_is_not_marked_down_for_its_codes_but_the_codes_still_match():
    text = Counter(R.words_of("vancomycin was given to the patient"))
    plain, linked = Counter(text), Counter(text)
    linked.update(R.code_words(Counter({"C925": 1, "C14290": 6})))   # a chunk rich in concepts
    lengths = [sum(text.values())] * 2
    query = R.words_of("vancomycin given")
    new = R.BM25([plain, linked], 1.2, 0.75, lengths).scores(query)
    old = R.BM25([plain, linked], 1.2, 0.75).scores(query)
    assert new[0] == pytest.approx(new[1])              # the same text, the same score
    assert old[1] < old[0]                              # counting codes would mark it down
    coded = R.BM25([plain, linked], 1.2, 0.75, lengths).scores(query + ["ncit_c925"])
    assert coded[1] > coded[0]                          # the code still matches
    with pytest.raises(ValueError):
        R.BM25([plain, linked], 1.2, 0.75, [6])


def test_the_embedding_model_ranks_by_cosine_and_reads_the_names_in_g():
    sc = np.array([0.2, 0.9, 0.2, -0.1], dtype=np.float32)
    assert [R.dense_rank(sc, i) for i in range(4)] == [2, 1, 3, 4]   # ties in corpus order
    assert R.dense_top(sc, 3) == [1, 0, 2]
    codes = Counter({"C2": 1, "C1": 3})
    names = {"C1": "Escherichia coli", "C2": "Polymerase Chain Reaction"}
    assert R.dense_text("text", None, names) == "text"                       # F
    assert R.dense_text("text", codes, names) == (
        "text\n\nConcepts: Escherichia coli; Polymerase Chain Reaction")     # G, most mentioned first
    assert [c.key for c in R.DENSE_CONDITIONS] == ["G", "H"]
    assert R.DENSE_CONDITIONS[1].chunks == R.DENSE_CONDITIONS[1].question == "enhanced_glinker"


def test_chunk_vectors_are_encoded_once_and_read_from_disk_after(work):
    s = R.settings_from(work)
    chunks = [_chunk("a#0", "vancomycin was given"), _chunk("b#0", "the culture grew")]
    enc = fake_encoder()
    first, cached = R.chunk_vectors(work, s, chunks, R.DENSE_CONDITIONS[0], {}, enc, "c1")
    again, cached2 = R.chunk_vectors(work, s, chunks, R.DENSE_CONDITIONS[0], {}, enc, "c1")
    assert (cached, cached2) == (False, True) and enc.calls == [2]
    assert np.array_equal(first, again)                     # the same numbers either way
    R.chunk_vectors(work, s, chunks, R.DENSE_CONDITIONS[0], {}, enc, "c2")   # another commit
    assert enc.calls == [2, 2]


def test_recall_and_mrr():
    m = R.measures([1, 3, 20])
    assert m["R@1"] == pytest.approx(100 / 3) and m["R@5"] == pytest.approx(200 / 3)
    assert m["R@10"] == pytest.approx(200 / 3)
    assert m["MRR"] == pytest.approx((1 + 1 / 3 + 1 / 20) / 3)


# --------------------------------------------------------------------------
# the second wording
# --------------------------------------------------------------------------


class FakeIndex:
    NAMES = {"C17003": ["Polymerase Chain Reaction", "PCR", "POLYMERASE CHAIN REACTION"],
             "C14206": ["Escherichia coli", "E. coli", "ESCHERICHIA COLI"],
             "C519": ["Gentamicin", "Garamicin", "GENTAMICIN", "Gentamicin Sulfate (1:1)"],
             "C25219": ["Fixation", "FIXING"],
             "C16553": ["ELISA", "Enzyme-linked Immunosorbent Assay"]}

    def preferred_name(self, c):
        return self.NAMES[c][0]

    def names(self, c):
        return self.NAMES[c]


def test_a_short_or_other_name_becomes_the_preferred_name():
    sw = R.swap_for("PCR", "C17003", FakeIndex())
    assert (sw["name"], sw["rule"]) == ("Polymerase Chain Reaction", "preferred name")
    sw = R.swap_for("E. coli BL21", "C14206", FakeIndex())
    assert sw["part"] == "E. coli" and sw["new_surface"] == "Escherichia coli BL21"


def test_the_preferred_name_becomes_its_short_form_and_back():
    assert R.swap_for("Escherichia coli", "C14206", FakeIndex())["name"] == "E. coli"
    assert R.swap_for("polymerase chain reaction", "C17003", FakeIndex())["name"] == "PCR"
    sw = R.swap_for("ELISA", "C16553", FakeIndex())
    assert (sw["name"], sw["rule"]) == ("Enzyme-linked Immunosorbent Assay", "long form")


def test_brand_chemical_and_shouted_names_are_never_used():
    for surface, concept in (("gentamicin", "C519"), ("fixation", "C25219")):
        sw = R.swap_for(surface, concept, FakeIndex())
        assert sw["name"] is None and sw["rule"] == "no other usable name"
    assert not R.is_abbreviation("FIXING") and R.is_abbreviation("SDS-PAGE")
    assert R.is_abbreviation("MRSA") and R.is_short_form("Staph. aureus")


def test_the_question_gets_every_swap_where_the_name_stands():
    concepts = [{"surface": "E. coli", "concept": "C14206"}, {"surface": "PCR", "concept": "C17003"},
                {"surface": "gentamicin", "concept": "C519"}]
    text, swaps = R.second_wording("e. coli was found by PCR after gentamicin.", concepts, FakeIndex())
    assert text == "Escherichia coli was found by Polymerase Chain Reaction after gentamicin."
    assert [s["rule"] for s in swaps] == ["preferred name", "preferred name", "no other usable name"]


# --------------------------------------------------------------------------
# relevance
# --------------------------------------------------------------------------


def _chunk(cid, text):
    return R.Chunk(cid, cid.split("#")[0], 0, "IMM_Publication", 0, len(text), text,
                   {k: Counter() for k in R.ANSWERS})


def test_a_copy_of_the_evidence_is_relevant_a_short_phrase_is_not():
    ev = "the isolates were resistant to all three drugs tested"
    src = _chunk("a#0", "Intro.\n" + ev.replace("three ", "three\n") + ". More.")
    copy = _chunk("b#0", "Abstract: " + ev + ".")
    other = _chunk("c#0", "the isolates were resistant to two drugs")
    q = R.Question("q", "x", "dev", {"1": "", "2": ""}, [], ev)
    assert R.relevant_chunks(q, "a#0", [src, copy, other], 8) == ["a#0", "b#0"]
    q.evidence = "resistant to all"                     # 3 words: could match by chance
    assert R.relevant_chunks(q, "a#0", [src, copy, other], 8) == ["a#0"]
    q.evidence = "Intro. ... three drugs tested | More."
    assert R.evidence_pieces(q.evidence) == ["Intro.", "three drugs tested", "More."]
    assert R.holds_evidence(src.text, R.evidence_pieces(q.evidence))


# --------------------------------------------------------------------------
# the stage, end to end on the fixture corpus
# --------------------------------------------------------------------------


def _setup(work, sn, splits=("dev", "test")):
    write_gold_set(work)
    LC.run_corpus(work, mode="full", scorer=fake_scorer(prefer="Polymerase"), target=sn,
                  progress=False)
    pages = {p.page_id: p for p in G.read_pages(work)}
    rows = []
    for split in splits:
        pid = next(k for k in sorted(pages) if k.startswith(f"{split}-imm"))
        rows.append({"id": f"{pid}-q1", "chunk": pid, "split": split, "kind": "finding",
                     "question_en": "Was S. aureus treated with vancomycin in blood culture?",
                     "question_w2": "Was Staphylococcus aureus treated with vancomycin in blood culture?",
                     "answer_en": "yes", "evidence": "blood culture and treated with vancomycin while S. aureus persisted",
                     "concepts": [{"type": "microorganism", "concept": "C14290",
                                   "name": "Staphylococcus aureus", "surface": "S. aureus"},
                                  {"type": "antibiotic", "concept": "C925", "name": "Vancomycin",
                                   "surface": "vancomycin"}]})
    path = work.work_root / "outputs" / "questions" / "questions_final.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    ex = R.load_linker(work, scorer=fake_scorer(), recognize=fake_predict, target=sn)
    return R.QuestionLinker(ex)


def test_the_development_questions_are_ranked_in_every_condition_and_wording(work, sn):
    linker = _setup(work, sn)
    result = R.run_retrieval(work, "dev", linker=linker, encoder=fake_encoder(), progress=False)
    assert len(result.questions) == 1 and not result.problems
    q = result.questions[0]
    assert result.sources[q.id].split("#")[0] == next(
        p.doc_id for p in G.read_pages(work) if p.page_id == q.chunk)
    # the fixture repeats one sentence, so the evidence is in many chunks: all relevant
    assert len(result.relevant[q.id]) > 1
    assert [c.key for c in result.conditions] == ["A", "B", "C", "D", "E", "F", "G", "H"]
    for w in R.WORDINGS:
        for c in result.conditions:
            if c.retriever == "bm25":
                assert result.ranks[(q.id, w, c.key)] == 1  # a relevant chunk comes first
            assert 1 <= result.ranks[(q.id, w, c.key)] <= len(result.corpus.chunks)
            assert len(result.tops[(q.id, w, c.key)]) == min(R.TOP_LISTED, len(result.corpus.chunks))
    assert "chunk vectors G" in result.info
    work.raw["retrieval"] = {**work.raw.get("retrieval", {}), "dense": False}   # BM25 alone
    bm25_only = R.run_retrieval(work, "dev", linker=linker, progress=False)
    assert [c.key for c in bm25_only.conditions] == ["A", "B", "C", "D", "E", "F"]
    links = result.links[(q.id, "1")]
    assert links.codes["enhanced_glinker"]["C14290"] >= 1   # the question is linked like a chunk
    assert links.mentions and all(len(m) == 8 for m in links.mentions)


def test_outputs_and_report_hold_no_text(work, sn):
    linker = _setup(work, sn)
    result = R.run_retrieval(work, "dev", linker=linker, encoder=fake_encoder(), progress=False)
    body = "\n".join(R.report_lines(result))
    for heading in ("wording 1 (as written)", "wording 2 (NCIt names swapped)", "differences",
                    "MRR by entity type", "question linking", "wording 1 -> 2"):
        assert heading in body, heading
    words = {w for w in (SENTENCE + " " + result.questions[0].text["1"]).split()
             if len(w) > 6 and w.isalpha()}
    out = R.retrieval_dir(work)
    for f in ("dev_ranks.jsonl", "dev_question_links.jsonl"):
        text = (out / f).read_text(encoding="utf-8")
        assert not any(w in text for w in words), f
    assert not any(w in body for w in words)


def test_the_test_questions_run_once_and_only_when_final(work, sn):
    linker = _setup(work, sn)
    with pytest.raises(R.RetrievalTestDone):
        R.run_retrieval(work, "test", linker=linker, encoder=fake_encoder(), progress=False)
    R.run_retrieval(work, "test", final=True, linker=linker, encoder=fake_encoder(), progress=False)
    with pytest.raises(R.RetrievalTestDone):
        R.run_retrieval(work, "test", final=True, linker=linker, encoder=fake_encoder(), progress=False)


def test_a_test_run_stopped_in_the_embedding_keeps_bm25_and_continues_only_unchanged(work, sn):
    linker = _setup(work, sn)

    def broken(texts):
        raise RuntimeError("CUDA out of memory")

    broken.stats = {"cut": 0}
    with pytest.raises(RuntimeError, match="out of memory"):
        R.run_retrieval(work, "test", final=True, linker=linker, encoder=broken, progress=False)
    out = R.retrieval_dir(work)
    partial = out / "test_ranks.partial.jsonl"
    assert partial.exists() and not (out / "test_ranks.jsonl").exists()   # not yet run once
    row = json.loads(partial.read_text(encoding="utf-8").splitlines()[0])
    assert sorted(row["ranks"]["1"]) == sorted(c.key for c in R.BM25_CONDITIONS)
    before = dict(work.raw.get("retrieval", {}))
    work.raw["retrieval"] = {**before, "k1": 1.5}                 # anything changed: refused
    with pytest.raises(R.RetrievalTestDone, match="other settings"):
        R.run_retrieval(work, "test", final=True, linker=linker, encoder=fake_encoder(), progress=False)
    work.raw["retrieval"] = before
    result = R.run_retrieval(work, "test", final=True, linker=linker, encoder=fake_encoder(),
                             progress=False)
    assert result.info["stopped test run"].endswith("equal this run's") and not result.problems
    assert (out / "test_ranks.jsonl").exists() and not partial.exists()
    with pytest.raises(R.RetrievalTestDone):                      # and now it has run once
        R.run_retrieval(work, "test", final=True, linker=linker, encoder=fake_encoder(), progress=False)


def test_a_finished_run_is_read_back_whole_without_ranking_again(work, sn):
    linker = _setup(work, sn)
    ran = R.run_retrieval(work, "test", final=True, linker=linker, encoder=fake_encoder(),
                          progress=False)
    with pytest.raises(R.RetrievalTestDone):                      # the test run, read back: final only
        R.stored_result(work, "test", target=sn)
    back = R.stored_result(work, "test", final=True, target=sn)
    assert [c.key for c in back.conditions] == [c.key for c in ran.conditions]
    assert back.ranks == ran.ranks and back.tops == ran.tops
    assert back.sources == ran.sources and back.relevant == ran.relevant
    assert {k: v.codes for k, v in back.links.items()} == {k: v.codes for k, v in ran.links.items()}
    assert R.report_lines(back) == R.report_lines(ran)            # the report as the run wrote it
    assert back.info["read back"] and back.info["chunk vectors G"] == ran.info["chunk vectors G"]


# --------------------------------------------------------------------------
# error propagation
# --------------------------------------------------------------------------


def test_a_mention_carries_its_answer_first_then_its_other_candidates():
    cands = [["C2", 0.9], ["C1", 0.8], ["C3", 0.5], ["C2", 0.1]]
    assert R.ranked_concepts("C1", cands) == ["C1", "C2", "C3"]
    assert R.ranked_concepts(G.NIL, cands) == []                 # only mentions it links


def _propagation_result():
    """One question naming G1 to G5, its source chunk, and what D linked."""
    chunk = R.Chunk("d#0", "d", 0, "IMM_Publication", 0, 10, "",
                    {k: Counter({"G1": 2, "G4": 1, "W": 1}) for k in R.ANSWERS})
    gold_concepts = [{"type": "antibiotic", "concept": f"G{i}", "name": "", "surface": ""}
                     for i in range(1, 6)]
    q = R.Question("q1", "test-imm-01", "test", {"1": "", "2": ""}, gold_concepts, "")
    links = R.QuestionLinks({k: Counter({"G1": 1, "G2": 1, "G5": 1, "W": 1, "X": 1})
                             for k in R.ANSWERS}, [])
    ranks = {("q1", w, c.key): r for w in R.WORDINGS
             for c, r in zip(R.BM25_CONDITIONS, (4, 3, 3, 3, 2, 1))}
    result = R.RetrievalResult("test", None, R.Corpus([chunk], 1, 0, Counter()), [q],
                               {"q1": "d#0"}, {"q1": ["d#0"]},
                               {("q1", w): links for w in R.WORDINGS}, ranks, {})
    # the annotation: the chunk names G1, G3 and G5, not G2 or G4
    return result, {"test-imm-01": {"G1", "G3", "G5"}}, q, chunk


def test_error_propagation_says_on_which_side_each_concept_was_lost():
    result, gold, q, chunk = _propagation_result()
    by_key = {c.key: c for c in R.BM25_CONDITIONS}
    d, e = by_key[R.ENHANCED_GLINKER], by_key[R.GOLD_QUESTION]
    paths, shared, wrong = R.concept_paths(result, gold, q, "1", d, chunk)
    # G1 both sides; G4 only on the chunk; G5 on the question though the chunk
    # names it; G2 on the question, the chunk does not name it; G3 on neither
    assert paths == Counter({"bridge": 1, "question": 1, "chunk": 1, "not named": 1, "both": 1})
    assert shared == {"W"} and wrong == {"W", "X"}               # W: the same error on both sides
    paths, shared, _ = R.concept_paths(result, gold, q, "1", e, chunk)   # E: the gold question
    assert paths == Counter({"bridge": 2, "chunk": 2, "not named": 1}) and not shared


def test_the_propagation_report_groups_the_questions_and_holds_no_text():
    result, gold, _q, _chunk = _propagation_result()
    body = R.propagation_lines(result, gold)
    assert any("error propagation" in ln for ln in body)
    d_rows = [ln for ln in body if ln.strip().startswith("E ") and "+" in ln]
    assert len(d_rows) == 2                                      # one per wording
    # the question is "some bridged", and E moved its chunk from 4 to 2
    assert "+0.250" in d_rows[0]
    assert not any("PROBLEM" in ln for ln in body)
    assert any("PROBLEM" in ln for ln in R.propagation_lines(result, {}))   # no gold: said


def test_the_gold_concepts_of_the_source_chunks_are_read_from_the_gold_set(work, sn):
    from tests.test_link import _gold

    _gold(work, sn)
    gold = R.chunk_gold(work)
    pages = [p.page_id for p in G.read_pages(work)]
    assert gold and set(gold) == set(pages) and any(gold.values())     # both splits
    assert all(G.NIL not in cs for cs in gold.values())


def test_the_report_gives_the_four_steps_between_the_simple_and_the_enhanced_approaches(work, sn):
    linker = _setup(work, sn)
    result = R.run_retrieval(work, "dev", linker=linker, encoder=fake_encoder(), progress=False)
    body = "\n".join(R.report_lines(result))
    for pair in ("C - B", "E - D", "D - B", "E - C", "E - B"):
        assert pair in body, pair


