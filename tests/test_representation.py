"""The representation of the linked concepts (RQ3).

What matters most:

* each variant changes exactly one thing about condition D: the candidates
  per mention, the document instead of the chunk, one side only, or concepts
  removed -- and D ranked here equals the retrieval step's stored D;
* nothing is linked again: the questions and their links are the retrieval-step
  run of the split, read back;
* the removal variant runs only when its list is given;
* the test questions run once for RQ3, apart from RQ2's run, and a finished
  run is read back whole;
* nothing written or reported holds a word of text.
"""

from __future__ import annotations

import json
from collections import Counter

import pytest

from pipeline import representation as P
from pipeline import retrieval as R
from tests.test_gold import SENTENCE, fake_predict, sn, work  # noqa: F401 -- fixtures
from tests.test_retrieval import _setup, fake_encoder


class _Index:
    """NCIt's names for two concepts."""

    def preferred_name(self, c):
        return {"C1": "Staphylococcus aureus", "C2": "Vancomycin"}.get(c)

    def names(self, c):
        return {"C1": ["Staphylococcus aureus", "S. aureus", "STAPHYLOCOCCUS AUREUS"],
                "C2": ["Vancomycin"]}.get(c, [])


def _chunk():
    return R.Chunk("d#0", "d", 0, "IMM_Publication", 0, 1, "",
                   {k: Counter({"C1": 2, "C2": 1}) for k in R.ANSWERS},
                   [["C1", "C7", "C8", "C9"], ["C1", "C7"], ["C2", "C5"]])


def test_each_variant_changes_one_side_or_one_property_of_d():
    names = P.Names(_Index())
    chunk = _chunk()
    docs = {"d": Counter({"C1": 2, "C2": 1, "C3": 4})}
    gone = {"R": frozenset({"C2"})}
    side = {v.key: P.chunk_side(v, chunk, docs, names, gone)
            for v in P.VARIANTS + (P.D,)}
    assert side["E"] == Counter({"ncit_c1": 2, "ncit_c2": 1})            # once per mention
    assert side["K3"] == Counter({"ncit_c1": 2, "ncit_c7": 2, "ncit_c8": 1,
                                  "ncit_c2": 1, "ncit_c5": 1})           # up to 3 per mention
    assert side["DOC"]["ncit_c3"] == 4                                   # the document's codes
    assert side["QN"] == Counter()                                       # question side only
    assert side["CN"] == Counter({"staphylococcus": 2, "aureus": 2, "vancomycin": 1})
    assert side["R"] == Counter({"ncit_c1": 2})                          # C2 removed


def test_the_question_side_follows_the_variant():
    names = P.Names(_Index())
    links = R.QuestionLinks({k: Counter({"C1": 1}) for k in R.ANSWERS},
                            [[0, 9, "microorganism", "C1", "C1", "C1", "C1", [["C6", 0.9], ["C1", 0.8]]]])
    q = {v.key: P.question_side(v, links, names, {}) for v in (P.D,) + P.VARIANTS[:5]}
    assert q["E"] == q["DOC"] == ["ncit_c1"]
    assert q["K3"] == ["ncit_c1", "ncit_c6"]                             # the answer first
    # all NCIt names, each once: the upper-case copy is the same name
    assert Counter(q["QN"]) == Counter({"staphylococcus": 1, "aureus": 2, "s": 1})
    assert q["CN"] == []                                                 # chunk side only


def test_the_removal_variant_runs_only_when_its_list_is_given(work):
    # the default list is the 17 generic concepts of the thesis
    assert [v.key for v in P.variants_run(work)] == ["E", "K3", "K5", "DOC", "QN", "CN", "R"]
    assert len(P.removed(work)) == 17
    before = P.fingerprint(work)
    work.raw["retrieval"] = {**work.raw.get("retrieval", {}), "rq3_removed": []}
    assert [v.key for v in P.variants_run(work)] == ["E", "K3", "K5", "DOC", "QN", "CN"]
    assert P.fingerprint(work) != before


def _ran(work, sn, split="dev"):
    linker = _setup(work, sn)
    work.raw["retrieval"] = {**work.raw.get("retrieval", {}), "dense": False}
    return R.run_retrieval(work, split, final=split == "test", linker=linker, progress=False)


def test_the_variants_start_from_the_stored_run_and_hold_no_text(work, sn):
    ran = _ran(work, sn)
    result = P.run_representation(work, "dev", target=sn, progress=False)
    assert [v.key for v in result.conditions] == ["E", "K3", "K5", "DOC", "QN", "CN", "R"]
    assert not result.problems                     # D as stored, the candidates give the codes
    for (qid, w, key), r in ran.ranks.items():
        if key == "E":
            assert result.ranks[(qid, w, "E")] == r
    body = "\n".join(P.report_lines(result))
    assert "each variant against E" in body and "K3 - E" in body
    words = {w for w in (SENTENCE + " " + result.questions[0].text["1"]).split()
             if len(w) > 6 and w.isalpha()}
    text = (R.retrieval_dir(work) / "dev_rq3_ranks.jsonl").read_text(encoding="utf-8")
    assert not any(w in text for w in words) and not any(w in body for w in words)


def test_the_test_questions_run_once_for_rq3_and_are_read_back_whole(work, sn):
    _ran(work, sn, "test")
    with pytest.raises(P.RepresentationTestDone):
        P.run_representation(work, "test", target=sn, progress=False)
    result = P.run_representation(work, "test", final=True, target=sn, progress=False)
    with pytest.raises(P.RepresentationTestDone):
        P.run_representation(work, "test", final=True, target=sn, progress=False)
    with pytest.raises(P.RepresentationTestDone):
        P.stored_representation(work, "test", target=sn)
    back = P.stored_representation(work, "test", final=True, target=sn)
    assert back.ranks == result.ranks and back.tops == result.tops
    assert P.report_lines(back)[1:] == P.report_lines(result)[1:]       # the seconds aside
    row = json.loads((R.retrieval_dir(work) / "test_rq3_ranks.jsonl").read_text(
        encoding="utf-8").splitlines()[0])
    assert row["settings"] == P.fingerprint(work)
