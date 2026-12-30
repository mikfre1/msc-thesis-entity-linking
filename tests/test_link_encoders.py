"""SapBERT and BioLORD in the linking, without a model.

What matters most:

* an encoder's candidates are the nearest concepts of a fitting kind, a
  concept as near as its closest name;
* they are reached only when enhanced GLinker's cascade is empty, so its
  answer never changes where the rules found a candidate;
* nothing of the link step is linked again: its rows are read back, and only the
  mentions that reach the new group are scored, for the new candidates;
* the test split runs once, with final=True;
* nothing written or reported holds a word of text.
"""

from __future__ import annotations

import json

import pytest

from pipeline import encoders as E
from pipeline import link as L
from pipeline import link_encoders as X
from tests.test_encoders import fake_loader
from tests.test_gold import sn, work, write_gold_set  # noqa: F401 -- fixtures
from tests.test_link import fake_scorer

np = pytest.importorskip("numpy")


def _stored(work, sn, empty_first: int = 0):
    """A dev run of the link step, written; the first ``empty_first`` gold rows
    lose their candidates, as a mention the rules find nothing for."""
    write_gold_set(work)
    result = L.run_link(work, "dev", scorer=fake_scorer(), target=sn, progress=False)
    for r in result.rows[:empty_first]:
        r["candidates"], r["best"], r["best_score"] = [], L.NIL, 0.0
    L.write_links(work, result)
    return result


def _cand(concept, source, score, fits=True, similarity=None, i=0):
    return [concept, source, fits, score, similarity, i]


# --------------------------------------------------------------------------
# the nearest concepts
# --------------------------------------------------------------------------


def test_a_concept_is_as_near_as_its_closest_name_and_ties_keep_the_code_order():
    table = X.NameTable(["C1", "C2", "C3"], np.array([0, 2, 3]), np.array([0, 1, 2, 3]))
    names = np.array([[1, 0], [0, 1], [0, 1], [0.6, 0.8]], dtype=np.float32)
    out = X.nearest(names, table, np.array([[0, 1]], dtype=np.float32), k=2)
    assert out == [[("C1", 1.0), ("C2", 1.0)]]           # C1 by its second name; C1 before C2
    assert X.nearest(names, X.NameTable([], np.array([]), np.array([])),
                     np.zeros((2, 2))) == [[], []]


def test_only_concepts_of_a_fitting_kind_are_encoded(work, sn):
    s = L.settings_from(work)
    gen = L.Candidates(sn, s.max_candidates, s.subspans, s.fuzzy, s.fuzzy_min, dict(s.kinds))
    distinct, tables = X.name_tables(sn, s, ["antibiotic", "procedure"])
    for etype, table in tables.items():
        assert table.concepts and all(gen.fits(c, etype) for c in table.concepts)
    assert "Vancomycin" in distinct and "Pityriasis Circinata" not in distinct
    assert len(distinct) == len(set(distinct))           # a shared name is encoded once


# --------------------------------------------------------------------------
# the four new answers
# --------------------------------------------------------------------------


def test_the_new_group_is_reached_only_when_the_cascade_is_empty():
    ruled = {"candidates": [_cand("C1", "exact", 0.3)],
             "nearest": {"S": [["C9", 0.9, 0.99]]}}
    assert not X.reaches_new(ruled)
    assert X.plus("S")(ruled, 0.5) == L.NIL == L.answer(L.ENHANCED_GLINKER, ruled, 0.5)
    far = {"candidates": [_cand("C1", "fuzzy", 0.9, similarity=0.55),      # below 0.6: left out
                          _cand("C2", "exact", 0.9, fits=False)],         # another kind: left out
           "nearest": {"S": [["C7", 0.9, 0.4], ["C8", 0.8, 0.7], ["C9", 0.7, 0.7]]}}
    assert X.reaches_new(far)
    assert X.plus("S")(far, 0.5) == "C8"                 # the best score, the nearer of two
    assert X.plus("S")(far, 0.8) == L.NIL                # NIL below the threshold
    assert X.plus("L")(far, 0.5) == L.NIL                # no candidates of that encoder


def test_an_encoder_alone_as_first_run_takes_its_nearest_concept_without_a_threshold():
    row = {"candidates": [_cand("C1", "exact", 0.9)],
           "nearest": {"S": [["C7", 0.1, None], ["C8", 0.05, None]], "L": []}}
    assert X.nearest_only("S")(row, 0.99) == "C7"
    assert X.nearest_only("L")(row, 0.5) == L.NIL


def test_an_encoder_alone_as_reported_answers_nil_below_a_cosine_of_nine_tenths():
    near = {"candidates": [], "nearest": {"S": [["C7", 0.93, 0.1]], "L": [["C8", 0.9, None]]}}
    far = {"candidates": [], "nearest": {"S": [["C7", 0.89, 0.99]], "L": []}}
    assert X.ALONE_THRESHOLD == 0.9
    assert X.alone("S")(near, 0.5) == "C7"                 # GLinker's score plays no part
    assert X.alone("L")(near, 0.5) == "C8"                 # at the threshold it answers
    assert X.alone("S")(far, 0.0) == L.NIL
    assert X.alone("L")(far, 0.0) == L.NIL


def test_an_encoder_alone_with_a_threshold_answers_nil_below_it():
    row = {"candidates": [], "nearest": {"S": [["C7", 0.72, None], ["C8", 0.70, None]], "L": []}}
    assert X.alone_at("S", 0.7)(row, 0.5) == "C7"          # the cosine, not GLinker's score
    assert X.alone_at("S", 0.8)(row, 0.5) == L.NIL
    assert X.alone_at("L", 0.3)(row, 0.5) == L.NIL         # no nearest concept at all


def test_the_development_chunks_choose_every_threshold_by_one_rule(work, sn):
    _stored(work, sn, empty_first=1)
    r = X.run_encoder_links(work, ["dev"], loader=fake_loader(),
                            scorer=fake_scorer(prefer="Vancomycin"), target=sn,
                            progress=False)["dev"]
    for name, _cut, at in X.thresholded(E.settings_from(work).models):
        chosen = X.chosen_threshold(r, at)
        f1 = {t: L._f1(L._total(X.scores_of(r, [("x", at(t))], "recognized")["x"]))
              for t in X.SIM_THRESHOLDS}
        assert f1[chosen] == max(f1.values())
        assert chosen == min(t for t in X.SIM_THRESHOLDS if f1[t] == f1[chosen])   # the lowest


def test_the_report_sweeps_every_threshold_and_applies_the_dev_choice_to_test(work, sn):
    _stored(work, sn, empty_first=1)
    results = X.run_encoder_links(work, ["dev"], loader=fake_loader(),
                                  scorer=fake_scorer(prefer="Vancomycin"), target=sn,
                                  progress=False)
    two = {"dev": results["dev"], "test": results["dev"]}     # stands in for both splits
    body = "\n".join(X.report_lines(two, E.settings_from(work).models))
    assert "one rule for every approach that has one" in body
    for t in X.SIM_THRESHOLDS:
        assert f"{t:.2f}" in body
    assert "the threshold each approach chooses on the development chunks" in body
    # the GLinkers: as reported (0.5) and at the threshold development chose
    for name in ("simple GLinker", "enhanced GLinker"):
        assert f"{name}, NIL < " in body
    # the encoders alone: as reported (0.9) and as first run, with no threshold
    for name in ("simple SapBERT", "simple BioLORD"):
        assert f"{name}, reported" in body and f"{name}, first run (no NIL)" in body
        assert f"{name}, NIL < " not in body
    assert "simple GLinker, reported" in body
    # enhanced GLinker as reported comes first, so that every other row has its difference to it
    block = body[body.index("the test chunks, each approach as reported"):]
    rows = [ln for ln in block.splitlines() if ln.startswith("      ")
            and ("NIL <" in ln or "first run" in ln)][:4]
    assert len(rows) == 4 and all("[" in ln.split("]", 1)[1] for ln in rows)
    # the sweep marks what is reported and the encoders' first run
    assert "<- reported" in body and "<- first run" in body
    # the GLinkers at 0.5 are the approaches as reported
    test = results["dev"]
    t = test.settings.nil_threshold
    at = dict((n, a) for n, _c, a in X.thresholded(E.settings_from(work).models))
    assert all(at[L.ENHANCED_GLINKER](t)(row, 0.0) == L.answer(L.ENHANCED_GLINKER, row, t)
               for row in test.rows)
    for pid in results["dev"].gold_by_page:
        assert pid not in body
    for word in ("aureus", "vancomycin", "culture"):
        assert word not in body


def test_there_are_eight_approaches_named_as_in_the_thesis(work):
    s = L.settings_from(work)
    names = [n for n, _f in X.approaches(s, E.settings_from(work).models)]
    assert names == ["simple dictionary", "simple GLinker", "enhanced dictionary",
                     "enhanced GLinker", "enhanced GLinker + SapBERT", "enhanced GLinker + BioLORD",
                     "simple SapBERT", "simple BioLORD"]


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------


def test_only_the_mentions_that_reach_the_new_group_are_scored(work, sn):
    _stored(work, sn, empty_first=1)
    scorer = fake_scorer(prefer="Vancomycin")
    results = X.run_encoder_links(work, ["dev"], loader=fake_loader(), scorer=scorer,
                                  target=sn, progress=False)
    r = results["dev"]
    reached = [x for x in r.rows + r.recognized if X.reaches_new(x)]
    assert len(scorer.calls) == len(reached) >= 1          # one call per such mention, no other
    for x in r.rows + r.recognized:
        for key in ("S", "L"):
            near = x["nearest"][key]
            assert 1 <= len(near) <= X.NEAREST
            assert [c[1] for c in near] == sorted((c[1] for c in near), reverse=True)
            assert all((c[2] is not None) == X.reaches_new(x) for c in near)
    t = r.settings.nil_threshold
    for x in r.rows + r.recognized:
        if not X.reaches_new(x):                           # enhanced GLinker unchanged there
            assert X.plus("S")(x, t) == L.answer(L.ENHANCED_GLINKER, x, t) == X.plus("L")(x, t)


def test_the_written_run_holds_no_text_and_reads_back_the_same(work, sn):
    _stored(work, sn, empty_first=1)
    results = X.run_encoder_links(work, ["dev"], loader=fake_loader(),
                                  scorer=fake_scorer(prefer="Vancomycin"), target=sn,
                                  progress=False)
    (path,) = X.write_encoder_links(work, results)
    body = path.read_text(encoding="utf-8")
    for word in ("aureus", "vancomycin", "culture", "Staphylococcus", "grown"):
        assert word not in body
    back = X.stored_encoder_links(work, "dev", target=sn)
    s = back.settings
    for (_n, f) in X.approaches(s, E.settings_from(work).models):
        assert ([f(x, 0.5) for x in back.rows + back.recognized]
                == [f(x, 0.5) for x in results["dev"].rows + results["dev"].recognized])
    assert back.info["encoders fingerprint"] == results["dev"].info["encoders fingerprint"]


def test_a_stage_15_run_made_again_since_is_refused_on_read_back(work, sn):
    result = _stored(work, sn)
    results = X.run_encoder_links(work, ["dev"], loader=fake_loader(), scorer=fake_scorer(),
                                  target=sn, progress=False)
    X.write_encoder_links(work, results)
    result.rows = result.rows[1:]
    L.write_links(work, result)
    with pytest.raises(L.NotFrozen, match="ran again"):
        X.stored_encoder_links(work, "dev", target=sn)


def test_the_test_split_runs_once_and_only_with_final(work, sn):
    with pytest.raises(L.TestSplitLocked):
        X.run_encoder_links(work, ["dev", "test"], loader=fake_loader(), scorer=fake_scorer(),
                            target=sn, progress=False)
    X.out_path(work, "test").parent.mkdir(parents=True, exist_ok=True)
    X.out_path(work, "test").write_text("", encoding="utf-8")
    with pytest.raises(X.EncoderLinksDone):
        X.run_encoder_links(work, ["dev", "test"], final=True, loader=fake_loader(),
                            scorer=fake_scorer(), target=sn, progress=False)


def test_the_report_gives_every_approach_and_no_chunk_or_mention(work, sn):
    _stored(work, sn, empty_first=1)
    results = X.run_encoder_links(work, ["dev"], loader=fake_loader(),
                                  scorer=fake_scorer(prefer="Vancomycin"), target=sn,
                                  progress=False)
    two = {"dev": results["dev"], "test": results["dev"]}     # stands in for both splits
    body = "\n".join(X.report_lines(two, E.settings_from(work).models))
    for name, _f in X.approaches(results["dev"].settings, E.settings_from(work).models):
        assert name in body
    assert "all gold chunks together" in body and "RQ2 condition" in body
    assert "enhanced GLinker frozen: yes" in body
    for pid in results["dev"].gold_by_page:
        assert pid not in body
    for word in ("aureus", "vancomycin", "culture"):
        assert word not in body
    json.dumps(body)


def test_the_breakdown_gives_the_four_approaches_without_an_encoder_the_figures_of_stage_15(
        work, sn):
    _stored(work, sn, empty_first=1)
    results = X.run_encoder_links(work, ["dev"], loader=fake_loader(),
                                  scorer=fake_scorer(prefer="Vancomycin"), target=sn,
                                  progress=False)
    r = results["dev"]
    answers = X.approaches(r.settings, E.settings_from(work).models)
    sources = ["gold spans"] + (["recognized"] if r.recognized else [])
    for src in sources:
        for ty in [None, *L.TYPES]:
            types = None if ty is None else [ty]
            ours = X.scores_of(r, answers, src, types=types)
            theirs = L.page_scores(r, src, types=types)
            for approach in theirs:                                # the four without an encoder
                assert ours[approach] == theirs[approach]
            assert set(ours) == {n for n, _f in answers}      # and the four with one


def test_the_breakdown_names_every_approach_and_lists_no_chunk_or_mention(work, sn):
    _stored(work, sn, empty_first=1)
    results = X.run_encoder_links(work, ["dev"], loader=fake_loader(),
                                  scorer=fake_scorer(prefer="Vancomycin"), target=sn,
                                  progress=False)
    r = results["dev"]
    answers = X.approaches(r.settings, E.settings_from(work).models)
    lines = X.group_lines(r, answers)
    body = "\n".join(lines)
    assert "chunks exactly right" in body and "by entity type" in body
    assert "by document type" in body
    for name, _f in answers:
        assert name in body
    gold_types = {m["type"] for ms in r.gold_by_page.values() for m in ms
                  if m["concept_id"] != L.NIL}
    for ty in gold_types:
        assert ty in body
    for pid in r.gold_by_page:
        assert pid not in body
    for word in ("aureus", "vancomycin", "culture", "Staphylococcus"):
        assert word not in body
    report = "\n".join(X.report_lines({"dev": r}, E.settings_from(work).models))
    assert "by entity type and by document type" in report


# --------------------------------------------------------------------------
# the whole corpus
# --------------------------------------------------------------------------


def _corpus(work, sn):
    from pipeline import link_corpus as C

    return C.run_corpus(work, mode="full", scorer=fake_scorer(prefer="Polymerase"), target=sn,
                        progress=False)


def _as_corpus_row(row):
    """A full link-step row as the corpus run stores it: the best score in enhanced
    GLinker's deciding group and the five best-scored candidates."""
    pool = L.deciding(L.enhanced_groups(row))
    return {"score_enhanced": pool[0][3] if pool and pool[0][3] is not None else None,
            "top": [[c[0], c[3], bool(c[2]), c[1], c[4]] for c in row["candidates"][:5]]}


def test_the_corpus_rule_for_the_new_group_agrees_with_the_full_rows(work, sn):
    # the corpus run keeps only the best score and five candidates; read from them,
    # the rule must say what the full candidate list says
    _stored(work, sn, empty_first=2)
    back = L.stored_result(work, "dev", target=sn)
    for r in back.rows + back.recognized:
        assert X.corpus_reaches(_as_corpus_row(r)) == X.reaches_new(r)
    assert any(X.reaches_new(r) for r in back.rows)


def test_the_corpus_run_keeps_enhanced_glinker_where_its_cascade_found_something(work, sn):
    _corpus(work, sn)
    result = X.run_corpus_encoders(work, loader=fake_loader(),
                                   scorer=fake_scorer(prefer="Vancomycin"), target=sn,
                                   progress=False)
    assert result.docs and not result.problems
    for d in result.docs:
        answers, reached = result.answers[d["doc_id"]], result.reached[d["doc_id"]]
        assert len(answers) == len(reached) == len(d["mentions"])
        for m, a, hit in zip(d["mentions"], answers, reached):
            if not hit:
                assert a[0] == a[1] == m[7]          # enhanced GLinker's own answer


def test_a_corpus_run_from_before_the_encoder_threshold_is_refused(work, sn):
    # a run that stored the encoders alone without a threshold: its answers
    # are not those reported, so it must be run again
    _corpus(work, sn)
    result = X.run_corpus_encoders(work, loader=fake_loader(), scorer=fake_scorer(), target=sn,
                                   progress=False)
    path = X.write_corpus_encoders(work, result)
    old = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    for line in old:
        del line["alone threshold"]
    path.write_text("".join(json.dumps(x) + "\n" for x in old), encoding="utf-8")
    with pytest.raises(L.NotFrozen, match="another threshold"):
        X.stored_corpus_encoders(work, target=sn)


def test_the_corpus_run_holds_no_text_reads_back_and_reports_eight_approaches(work, sn):
    _corpus(work, sn)
    result = X.run_corpus_encoders(work, loader=fake_loader(), scorer=fake_scorer(), target=sn,
                                   progress=False)
    path = X.write_corpus_encoders(work, result)
    body = path.read_text(encoding="utf-8")
    for word in ("aureus", "vancomycin", "culture", "Staphylococcus"):
        assert word not in body
    back = X.stored_corpus_encoders(work, target=sn)
    assert back.answers == result.answers and back.reached == result.reached
    assert "NIL below a cosine of 0.9" in "\n".join(X.corpus_report_lines(back))
    report = "\n".join(X.corpus_report_lines(result))
    for name in ("simple dictionary", "enhanced GLinker", "enhanced GLinker + SapBERT",
                 "simple SapBERT", "simple BioLORD"):
        assert name in report
    for word in ("aureus", "vancomycin", "culture"):
        assert word not in report
    for d in result.docs:
        assert d["doc_id"] not in report
