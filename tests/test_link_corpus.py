"""The corpus run, linking the whole corpus, without the model.

What matters most:

* every page is cut as the gold set's pages are, and gets each answer's concept
  set with counts, for each of the four approaches -- the page level
  for the whole corpus; each mention keeps its best candidates for RQ3;
* mentions off every page (reference lists) are counted, not linked;
* a run resumes: a document is linked again only when something changed;
* nothing written or reported holds a word of document text.
"""

from __future__ import annotations

import json

from pipeline import gold as G
from pipeline import link_corpus as C
from pipeline.coverage import load_records_by_id
from tests.test_gold import sn, work  # noqa: F401 -- fixtures
from tests.test_link import fake_scorer


def _run(work, sn, **kw):
    return C.run_corpus(work, mode="full", scorer=kw.pop("scorer", fake_scorer(prefer="Polymerase")),
                        target=sn, progress=False, **kw)


def test_every_page_gets_the_four_answers_concepts_with_counts(work, sn):
    result = _run(work, sn)
    records = load_records_by_id(work)
    assert result.run == len(result.lines) > 0 and result.no_ner == 0
    for line in result.lines:
        rec = records[line["doc_id"]]
        pages = G.pages_of(rec, G.settings_from(work))
        assert [(p["start"], p["end"]) for p in line["pages"]] == [(p.start, p.end) for p in pages]
        n_on_pages = sum(p["mentions"] for p in line["pages"])
        assert n_on_pages == len(line["mentions"])
        for p in line["pages"]:
            for approach in C.ANSWER_KEYS:
                counted = sum(sum(cs.values()) for cs in p[approach]["concepts"].values())
                counted += sum(p[approach]["unlinkable"].values())
                assert counted == p["mentions"]
    long_id = next(r.doc_id for r in records.values() if r.rel_path.endswith("imm_long.src"))
    long = next(x for x in result.lines if x["doc_id"] == long_id)
    assert long["outside"] > 0                          # the reference list is not linked
    staph = [m for x in result.lines for m in x["mentions"] if m[3] == "microorganism"]
    # [page, start, end, type, four answers (ANSWER_KEYS), two scores, top candidates]
    assert C.ANSWER_KEYS == ("simple_dictionary", "simple_glinker", "enhanced_dictionary",
                      "enhanced_glinker")
    assert staph and all(m[6] == m[7] == "C14290" for m in staph)   # the enhanced approaches
    for m in (m for x in result.lines for m in x["mentions"]):
        assert len(m) == 11
        top = m[10]
        assert len(top) <= C.TOP_K and all(len(c) == 5 for c in top)
        scores = [c[1] for c in top if c[1] is not None]
        assert scores == sorted(scores, reverse=True)        # best first


def test_a_run_resumes_and_redoes_what_changed(work, sn):
    first = _run(work, sn)
    again = _run(work, sn)
    assert again.run == 0 and again.resumed == first.run
    work.raw["link"] = {**work.raw.get("link", {}), "nil_threshold": 0.99}
    third = _run(work, sn)
    assert third.run == first.run                          # the threshold makes the page sets
    nil = [m for x in third.lines for m in x["mentions"]]
    assert all(m[5] == G.NIL for m in nil if m[8] is not None and m[8] < 0.99)   # simple GLinker
    assert all(m[7] == G.NIL for m in nil if m[9] is not None and m[9] < 0.99)   # enhanced GLinker
    # The recognizer floor decides which mentions are linked: a new floor, a new run.
    work.raw["link"]["ner_floor"] = 0.0
    fourth = _run(work, sn)
    assert fourth.run == first.run
    assert sum(len(x["mentions"]) for x in fourth.lines) >= sum(len(x["mentions"]) for x in third.lines)


def test_mentions_with_the_same_candidates_are_scored_together(work, sn):
    calls = []
    base = fake_scorer()

    def batch(items):
        calls.append(len(items))
        return [base(*it) if it[3] else [] for it in items]

    base.batch = batch
    result = _run(work, sn, scorer=base)
    assert calls and sum(calls) == result.mentions_run      # every mention, in few calls
    assert len(calls) < result.mentions_run


def test_nothing_written_or_reported_holds_text(work, sn):
    result = _run(work, sn)
    body = "\n".join(C.report_lines(result))
    for p in C.corpus_dir(work).glob("*.jsonl"):
        body += p.read_text(encoding="utf-8")
    for word in ("grown", "treated", "persisted", "blood culture", "S. aureus", ".src"):
        assert word not in body, word
    assert "Staphylococcus aureus" in body                  # an NCIt name, in the report
    loaded = C.load_corpus_links(work)
    assert {x["doc_id"] for x in loaded} == {x["doc_id"] for x in result.lines}
    assert json.dumps(loaded)                               # plain data
