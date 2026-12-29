"""The linker, without the model: a fake scorer stands in for GLinker.

What matters most:

* the candidates hold what the rules find for the whole mention, its pieces
  and the names spelled alike -- and each says where it came from and
  whether it fits the type;
* the model always gets a span it can score: a mention glued to its
  neighbour is set apart;
* each approach decides as it says, from stored scores alone;
* the page level counts concept sets and occurrences as the gold set has them;
* the test split cannot be scored by accident;
* nothing written or reported holds a word of document text.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from pipeline import gold as G
from pipeline import link as L
from tests.test_gold import rec, sn, work, write_gold_set  # noqa: F401 -- fixtures


def fake_scorer(prefer: str = ""):
    """Scores every label 0.6, a label containing ``prefer`` 0.95."""
    calls = []

    def score(ctx, a, z, labels):
        calls.append((ctx, a, z, list(labels)))
        return [0.95 if prefer and prefer in lab else 0.6 for lab in labels]

    score.calls = calls
    return score


# --------------------------------------------------------------------------
# pieces, context, labels
# --------------------------------------------------------------------------


def test_pieces_come_longest_first_and_skip_what_names_nothing():
    pieces = L.subspans_of("S. aureus strain COL")
    assert pieces[0] == "S. aureus strain"
    assert "S. aureus" in pieces and "COL" in pieces
    assert "S." not in pieces and "strain" not in pieces      # "S." matched "S Mouse" once
    assert L.subspans_of("vancomycin") == []


def test_a_glued_mention_is_set_apart_so_the_model_can_score_it():
    text = "Resistance to isoniazid16 and rifampicin-resistant strains was rare."
    a = text.index("isoniazid")
    ctx, s, e = L.context(text, a, a + 9, 0, len(text), 60)
    assert ctx[s:e] == "isoniazid" and ctx[e] == " " and "isoniazid 16" in ctx
    a = text.index("rifampicin")
    ctx, s, e = L.context(text, a, a + 10, 0, len(text), 60)
    assert ctx[s:e] == "rifampicin" and "rifampicin -resistant" in ctx


def test_the_context_stops_at_the_word_limit_and_the_block():
    text = "one two three four five MENTION six seven eight nine ten"
    a = text.index("MENTION")
    ctx, s, e = L.context(text, a, a + 7, 0, len(text), 2)
    assert ctx == "four five MENTION six seven" and ctx[s:e] == "MENTION"
    ctx, _, _ = L.context(text, a, a + 7, text.index("five"), a + 7, 60)
    assert ctx == "five MENTION"


class _Index:
    def __init__(self):
        self.data = {"C1": ("Vancomycin", "A glycopeptide antibiotic.", ["Vancomycin", "Vancocin"]),
                     "C2": ("Meropenem", "", ["Meropenem"]),
                     "C3": ("Meropenem", "", ["Meropenem"])}

    def preferred_name(self, c):
        return self.data[c][0]

    def definition(self, c):
        return self.data[c][1]

    def names(self, c):
        return self.data[c][2]

    def kind(self, c):
        return "Antibiotic"


def test_a_candidate_is_its_name_and_definition_with_empty_fields_dropped():
    ix = _Index()
    assert L.label_text(ix, "C1", "{label}: {description}") == "Vancomycin: A glycopeptide antibiotic."
    assert L.label_text(ix, "C2", "{label}: {description}") == "Meropenem"
    assert L.label_text(ix, "C1", "{label} ({aliases}): {description}") == \
        "Vancomycin (Vancocin): A glycopeptide antibiotic."
    assert L.label_text(ix, "C2", "{label} ({aliases}): {description}") == "Meropenem"
    # two concepts that read alike stay apart: GLiNER keys its output by label text
    assert L.labels_for(ix, ["C2", "C3"], "{label}") == ["Meropenem", "Meropenem (C3)"]


# --------------------------------------------------------------------------
# candidates and decisions, on the miniature NCIt
# --------------------------------------------------------------------------


def _row(sn, cfg, surface, etype, scorer, text=None):
    text = text or f"The sample was tested by {surface} in the laboratory."
    a = text.index(surface)
    page = L.PageInput("p", "d", "IMM_Publication", "en", text, 0, len(text), [(0, len(text))],
                       [{"start": a, "end": a + len(surface), "type": etype, "concept_id": "NIL"}])
    rows, _ = L.link_pages([page], sn, scorer, L.settings_from(cfg))
    return rows[0]


def test_candidates_say_where_they_came_from_and_whether_they_fit(work, sn):
    row = _row(sn, work, "PCR", "procedure", fake_scorer())
    got = {c[0]: (c[1], c[2]) for c in row["candidates"]}
    assert got["C1"] == ("exact", True)                  # Polymerase Chain Reaction
    assert got["C0999"] == ("exact", False)              # a disease also called PCR
    row = _row(sn, work, "Staphylococcus aureus RN4220", "microorganism", fake_scorer())
    got = {c[0]: c[1] for c in row["candidates"]}
    assert got.get("C14290") == "subspan"                # the strain's species: broader


def test_the_cascade_keeps_a_fitting_dictionary_match_where_the_model_prefers_another(work, sn):
    # the model prefers the disease; the recognizer said procedure
    row = _row(sn, work, "PCR", "procedure", fake_scorer(prefer="Pityriasis"))
    assert row["best"] == "C0999"                         # the model's favourite of all
    assert L.answer(L.ENHANCED_GLINKER, row, 0.5) == "C1"   # the cascade's group 1 decides
    assert L.answer(L.ENHANCED_GLINKER, row, 0.7) == "NIL"  # 0.6 is below the threshold
    assert L.answer(L.SIMPLE_DICTIONARY, row, 0.5) == "C1"


def test_without_a_whole_match_the_pieces_compete(work, sn):
    row = _row(sn, work, "Staphylococcus aureus RN4220", "microorganism", fake_scorer())
    assert L.answer(L.ENHANCED_GLINKER, row, 0.5) == "C14290"
    groups = L.enhanced_groups(row)
    assert groups[0][1] == [] and "C14290" in {c[0] for c in groups[1][1]}   # a piece decides
    assert L.answer(L.SIMPLE_DICTIONARY, row, 0.5) == "NIL"


def test_no_candidate_means_nil_and_the_model_is_not_asked(work, sn):
    scorer = fake_scorer()
    row = _row(sn, work, "tunicamycin", "antibiotic", scorer)
    assert row["candidates"] == [] and L.answer(L.ENHANCED_GLINKER, row, 0.0) == "NIL"
    assert L.deciding(L.enhanced_groups(row)) == []
    assert scorer.calls == []


def test_a_span_the_model_cannot_score_is_counted_not_guessed(work, sn):
    row = _row(sn, work, "PCR", "procedure", lambda *a: None)
    assert row["aligned"] is False and L.answer(L.ENHANCED_GLINKER, row, 0.0) == "NIL"


def test_the_model_reads_the_mention_in_its_block(work, sn):
    scorer = fake_scorer()
    text = "First block about something else.\n\nThe isolate was confirmed by PCR today."
    a = text.index("PCR")
    page = L.PageInput("p", "d", "f", "en", text, 0, len(text),
                       [(0, 33), (35, len(text))],
                       [{"start": a, "end": a + 3, "type": "procedure", "concept_id": "C1"}])
    L.link_pages([page], sn, scorer, L.settings_from(work))
    ctx, s, e, labels = scorer.calls[0]
    assert ctx == "The isolate was confirmed by PCR today." and ctx[s:e] == "PCR"
    assert "Polymerase Chain Reaction" in labels


# --------------------------------------------------------------------------
# the stage over the gold set
# --------------------------------------------------------------------------


def _gold(work, sn):
    write_gold_set(work)


def _mention_row(gold, *cands):
    """A mention row with candidates given as (concept, source, score): all
    of the right kind, in the lookup's order as given."""
    return {"type": "antibiotic", "gold": gold,
            "candidates": sorted([[c, src, True, sc, None, i] for i, (c, src, sc) in enumerate(cands)],
                                 key=lambda x: -x[3])}


def test_the_model_has_a_choice_only_where_the_deciding_group_holds_two_or_more():
    s = SimpleNamespace(nil_threshold=0.5)
    rows = [_mention_row(L.NIL),                                              # nothing to choose from
            _mention_row("C1", ("C1", "exact", 0.9)),                         # one: both take it
            _mention_row("C2", ("C2", "exact", 0.4)),                         # one, below 0.5: GLinker NIL
            _mention_row("C4", ("C3", "exact", 0.3), ("C4", "exact", 0.8)),   # two: GLinker picks another
            _mention_row("C5", ("C5", "exact", 0.9), ("C6", "exact", 0.2))]   # two: the same pick
    lines = L.choice_lines(rows, s)
    cells = {ln[:18].strip(): ln[18:].split() for ln in lines[2:5]}
    # mentions, same, GLinker NIL, other concept, right: dictionary / GLinker
    assert cells["no candidate"] == ["1", "1", "0", "0", "1", "/", "1"]
    assert cells["one candidate"] == ["2", "1", "1", "0", "2", "/", "1"]
    assert cells["two or more"] == ["2", "1", "0", "1", "1", "/", "2"]
    assert "antibiotic 2 of 5" in lines[5]


def test_the_dev_split_is_linked_and_scored(work, sn):
    _gold(work, sn)
    result = L.run_link(work, "dev", scorer=fake_scorer(), target=sn, progress=False)
    n_gold = sum(len(ms) for ms in result.gold_by_page.values())
    assert len(result.rows) == n_gold > 0
    assert result.recognized                              # the recognizer's mentions, linked too
    assert all(r["mention_id"].startswith("m") for r in result.rows)
    body = "\n".join(L.report_lines(result))
    for heading in ("page level, linking alone", "page level, recognition + linking",
                    "pages exactly right", "concepts missed (-) and added (+) per page",
                    "mention level, linking alone", "NIL threshold sweep",
                    "wrong answers of GLinker", "mention level, recognition + linking",
                    "what each step adds", "dictionary", "GLinker"):
        assert heading in body, heading


def test_nothing_written_or_reported_holds_text(work, sn):
    _gold(work, sn)
    result = L.run_link(work, "dev", scorer=fake_scorer(), target=sn, progress=False)
    body = "\n".join(L.report_lines(result))
    for p in L.write_links(work, result):
        body += p.read_text(encoding="utf-8")
    for word in ("grown", "treated", "persisted", "blood culture", "S. aureus", ".src"):
        assert word not in body, word
    line = json.loads((L.link_dir(work) / "link_dev.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert {"page_id", "start", "end", "type", "gold", "candidates"} <= set(line)


def test_the_test_split_is_locked_until_the_final_run(work, sn):
    with pytest.raises(L.TestSplitLocked):
        L.run_link(work, "test", scorer=fake_scorer(), target=sn, progress=False)
    result = L.LinkResult("test", [], [], {}, L.settings_from(work))
    assert L.mention_lines(result) == ["(the test split's report lists no single mention)"]
    assert L.page_detail_lines(result) == ["(the test split's report lists no single page)"]


def test_the_threshold_is_not_part_of_the_fingerprint(work):
    s = L.settings_from(work)
    work.raw.setdefault("link", {})["nil_threshold"] = 0.9
    assert L.settings_from(work).fingerprint() == s.fingerprint()
    work.raw["link"]["template"] = "{label}"
    assert L.settings_from(work).fingerprint() != s.fingerprint()


# --------------------------------------------------------------------------
# what the candidate step tried
# --------------------------------------------------------------------------


def test_a_search_log_names_every_lookup_tried_but_rows_hold_no_text(work, sn):
    gen = L.Candidates(sn, 30, True, 10, 0.5)
    log = []
    cands = gen("Staphylococcus aureus RN4220", "microorganism", {}, set(), log=log)
    tried = [(src, on, q) for src, on, q, _found, _sims in log]
    assert ("exact", "whole", "Staphylococcus aureus RN4220") in tried
    assert any(on == "piece" and q == "Staphylococcus aureus" for _src, on, q in tried)
    assert "C14290" in {c.concept for c in cands}
    row = _row(sn, work, "PCR", "procedure", fake_scorer())
    assert "PCR" not in json.dumps(row["candidates"])     # the log's text never reaches a row


# --------------------------------------------------------------------------
# the dictionaries: the same groups without the model
# --------------------------------------------------------------------------


def test_rules_only_takes_the_lookups_first_where_glinker_takes_the_best_score(work, sn):
    # "PCR": the model prefers the disease; the rules take what the lookup put
    # first in the deciding group -- the fitting procedure
    row = _row(sn, work, "PCR", "procedure", fake_scorer(prefer="Pityriasis"))
    assert L.answer(L.ENHANCED_DICTIONARY, row, 0.5) == "C1"   # the fitting whole match
    assert row["best"] == "C0999"                         # the model's favourite
    # the lookup's order is kept on every candidate, whatever the scores
    assert sorted(c[5] for c in row["candidates"]) == list(range(len(row["candidates"])))


def test_rules_only_needs_no_model_and_no_threshold(work, sn):
    row = _row(sn, work, "Staphylococcus aureus RN4220", "microorganism", None)
    assert all(c[3] is None for c in row["candidates"])
    assert L.answer(L.ENHANCED_GLINKER, row, 0.0) == "NIL"      # no scores, no answer
    assert L.answer(L.ENHANCED_DICTIONARY, row, 0.0) == "C14290"  # the rules can: the piece
    row = _row(sn, work, "tunicamycin", "antibiotic", None)
    assert L.answer(L.ENHANCED_DICTIONARY, row, 0.0) == "NIL"


def test_the_report_says_what_each_step_adds(work, sn):
    rows = []
    for surface, etype, gold, prefer in (("PCR", "procedure", "C1", "Polymerase"),
                                         ("PCR", "procedure", "C1", "Pityriasis"),
                                         ("Staphylococcus aureus RN4220", "microorganism",
                                          "C14290", "")):
        r = _row(sn, work, surface, etype, fake_scorer(prefer=prefer))
        r["gold"] = gold
        rows.append(r)
    s = L.settings_from(work)
    lines = L.contribution_lines(rows, s)
    assert lines[1].startswith("  simple dict -> simple GLinker")
    assert lines[2].startswith("  enh. dict -> enh. GLinker")
    # the strain code: no exact name, so only the enhanced candidates (a piece) reach it
    assert lines[3].startswith("  simple dict -> enh. dict") and "fixed   1" in lines[3]
    assert lines[4].startswith("  simple GLinker -> enh. GLinker")
    assert len(lines) == 5
    assert [n for n, _ in L.approaches()] == ["simple dictionary", "simple GLinker",
                                              "enhanced dictionary", "enhanced GLinker"]


# --------------------------------------------------------------------------
# the page level
# --------------------------------------------------------------------------


def test_a_page_is_its_concepts_with_counts_and_its_unlinkable_mentions():
    concepts, unlinkable = G.page_concepts([("microorganism", "C1"), ("microorganism", "C1"),
                                            ("antibiotic", "C2"), ("procedure", "NIL")])
    assert concepts == {("microorganism", "C1"): 2, ("antibiotic", "C2"): 1}
    assert unlinkable == {"procedure": 1}
    assert G.page_concepts_json([{"type": "microorganism", "concept_id": "C1"},
                                 {"type": "procedure", "concept_id": "NIL"}]) == \
        {"concepts": {"microorganism": {"C1": 1}}, "unlinkable": {"procedure": 1}}


def test_concept_sets_and_counts_are_compared_per_page():
    from collections import Counter

    gold = Counter({("m", "C1"): 3, ("a", "C2"): 1})
    pred = Counter({("m", "C1"): 2, ("a", "C3"): 1})
    c = L.compare(gold, pred)
    assert (c.tp, c.fp, c.fn) == (1, 1, 1)                # C1 right, C3 extra, C2 missed
    assert (c.hit, c.pred, c.gold) == (2, 3, 4)           # C1: 2 of its 3 occurrences
    assert not c.exact and L.compare(gold, gold).exact
    only_m = L.compare(gold, pred, types=["m"])
    assert (only_m.tp, only_m.fp, only_m.fn) == (1, 0, 0)


def _page_result(work):
    """Two pages: on p1 one mention of C1 is no exact name (a piece), so the
    simple answers miss it and the enhanced ones find it; p2 is right under
    all. One gold NIL mention."""
    def row(pid, etype, gold, lexical, best, score=0.9, source="exact"):
        return {"page_id": pid, "type": etype, "gold": gold, "lexical": lexical,
                "broader": False, "aligned": True, "mention_id": "m1", "folder": "f",
                "language": "en",
                "candidates": [[best, source, True, score, None, 0]] if best != "NIL" else []}

    rows = [row("p1", "microorganism", "C1", "NIL", "C1", source="subspan"),
            row("p1", "microorganism", "C1", "C1", "C1"),
            row("p1", "procedure", "NIL", "NIL", "NIL"),
            row("p2", "antibiotic", "C2", "C2", "C2")]
    gold = {"p1": [{"type": "microorganism", "concept_id": "C1"},
                   {"type": "microorganism", "concept_id": "C1"},
                   {"type": "procedure", "concept_id": "NIL"}],
            "p2": [{"type": "antibiotic", "concept_id": "C2"}]}
    return L.LinkResult("dev", rows, [], gold, L.settings_from(work),
                        pages={"p1": {"folder": "a", "language": "en", "batch": 1},
                               "p2": {"folder": "b", "language": "en", "batch": 2}})


def test_the_page_level_counts_sets_once_and_occurrences_with_counts(work):
    result = _page_result(work)
    scores = L.page_scores(result, "gold spans")
    d, g = L._total(scores["simple dictionary"]), L._total(scores["enhanced GLinker"])
    # the simple dictionary finds C1 on p1 once of twice: the set is right, the count is not
    assert (d.tp, d.fp, d.fn, d.hit, d.gold) == (2, 0, 0, 2, 3)
    assert (g.tp, g.fp, g.fn, g.hit, g.gold) == (2, 0, 0, 3, 3)
    lines = L.page_level_lines(result, "gold spans")
    body = "\n".join(lines)
    assert "2 pages; gold: 2 concepts on pages" in body and "from 3 mentions" in body
    assert "1 unlinkable (NIL) mentions" in body
    assert "batch 2 (1 pages)" in body and "folder a (1 pages)" in body
    assert ("answered NIL: simple dictionary 2, simple GLinker 2, enhanced dictionary 1, "
            "enhanced GLinker 1") in body
    assert "enhanced GLinker - simple dictionary:" in body          # the headline
    assert "enhanced GLinker - enhanced dictionary:" in body        # the model, enhanced


def test_precision_and_recall_are_given_for_each_type_that_has_gold_concepts(work):
    result = _page_result(work)
    body = "\n".join(L.page_level_lines(result, "gold spans"))
    assert "precision and recall by entity type" in body
    lines = L.type_prf_lines(result, "gold spans")
    assert any(x.lstrip().startswith("microorganism (1)") for x in lines)
    assert any(x.lstrip().startswith("antibiotic (1)") for x in lines)
    assert not any(x.lstrip().startswith("procedure") for x in lines)   # its only gold is NIL
    # each line is the type's own concept sets: the same counts as page_scores for that type
    sub = L.page_scores(result, "gold spans", types=["microorganism"])
    row = next(x for x in lines if "microorganism (1)" in x)
    assert L._cells(L._total(sub["simple dictionary"])) in row
    assert sum("enhanced GLinker - simple dictionary: F1" in x for x in lines) == 2


def test_the_bootstrap_is_paired_repeatable_and_brackets_the_estimate():
    pages = [L.PageCounts(tp=k % 3, fp=k % 2, fn=1) for k in range(12)]
    ci, diffs = L.bootstrap({"a": pages, "b": pages})
    assert diffs == {("b", "a"): (0.0, 0.0)}              # the same approach twice: no difference
    assert L.bootstrap({"a": pages, "b": pages}) == (ci, diffs)
    lo, hi = ci["a"]
    assert lo <= L._f1(L._total(pages)) <= hi
    # A third approach changes no other interval: the pages drawn are the same.
    other = [L.PageCounts(tp=1, fp=k % 4, fn=k % 3) for k in range(12)]
    ci3, diffs3 = L.bootstrap({"a": pages, "b": other, "c": pages})
    ci2, diffs2 = L.bootstrap({"a": pages, "b": other})
    assert ci3["b"] == ci2["b"] and diffs3[("b", "a")] == diffs2[("b", "a")]
    assert set(diffs3) == {("b", "a"), ("c", "a"), ("c", "b")}


def test_the_page_detail_names_concepts_by_id_never_by_text(work):
    result = _page_result(work)
    result.rows[1]["candidates"][0][1] = "subspan"        # now no exact name of C1 on p1
    result.names = {"C1": "Staphylococcus aureus", "C2": "Vancomycin"}
    lines = L.page_detail_lines(result)
    assert any(x.startswith("  p1") and "simple dictionary: -C1 'Staphylococcus aureus'" in x
               for x in lines)
    assert not any(x.startswith("  p2") for x in lines)


def test_a_group_without_gold_concepts_shows_what_was_added_not_f1():
    # Safety data sheet pages can hold no concept at all: F1 there is 0 for a
    # perfect approach too, so the report shows the concepts added instead.
    assert L._group_cell(L.PageCounts(fp=3)).strip() == "3 added"
    assert L._group_cell(L.PageCounts()).strip() == "0 added"
    assert L._group_cell(L.PageCounts(tp=1, fp=1)).strip() == "66.7"


def _model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        from pipeline.config import DEFAULTS
        found = try_to_load_from_cache(DEFAULTS["link"]["model"], "pytorch_model.bin",
                                       revision=DEFAULTS["link"]["revision"])
        return isinstance(found, str)
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _model_cached(), reason="GLinker's model is not in this machine's cache")
def test_a_mention_past_the_models_cut_is_not_scored_and_stops_nothing():
    # GLiNER cuts a context after 512 words, punctuation marks counting as
    # words. A mention past the cut once got a word index beyond the end:
    # "index out of bounds", which on a GPU ends the process.
    from pipeline.config import DEFAULTS

    class Cfg:
        def get(self, sec, key):
            return "cpu" if (sec, key) == ("link", "device") else DEFAULTS[sec][key]

    score, _ = L.load_scorer(Cfg())
    labels = ["Vancomycin: A glycopeptide antibiotic.", "Penicillin: A beta-lactam antibiotic."]
    short = "Patients received vancomycin daily."
    a = short.index("vancomycin")
    pre = " ".join(["C-H,"] * 300) + " then "               # 601 words before the mention
    long = pre + "vancomycin was given."
    alone = score(short, a, a + 10, labels)
    assert alone and alone[0] > alone[1]
    assert score(long, len(pre), len(pre) + 10, labels) is None
    assert score.batch([(long, len(pre), len(pre) + 10, labels),
                        (short, a, a + 10, labels)]) == [None, alone]


def _cand(concept, source, fits, score, sim=None):
    return [concept, source, fits, score, sim, 0]


def test_each_group_of_the_cascade_decides_as_described():
    # E. coli: the exact name and the genus abbreviation both match the whole
    # mention; the model prefers the genus abbreviation's other genus, but
    # only the first rule that found a fitting concept counts.
    ecoli = {"candidates": [_cand("C_ENT", "genus_abbrev", True, 0.92), _cand("C_ECO", "exact", True, 0.85)]}
    assert L.answer(L.ENHANCED_GLINKER, ecoli, 0.5) == "C_ECO"
    # MALDI-TOF MS: a piece of the mention comes before a spelled-alike name,
    # even one the model scores higher.
    maldi = {"candidates": [_cand("C_MPX", "fuzzy", True, 0.88, 0.6), _cand("C_MAL", "subspan", True, 0.87)]}
    assert L.answer(L.ENHANCED_GLINKER, maldi, 0.5) == "C_MAL"
    # a spelled-alike name below the cascade's similarity is never the answer
    alike = {"candidates": [_cand("C_MPX", "fuzzy", True, 0.88, 0.55)]}
    assert L.answer(L.ENHANCED_GLINKER, alike, 0.5) == "NIL"
    # only a concept of another kind: NIL
    other = {"candidates": [_cand("C_X", "subspan", False, 0.9)]}
    assert L.answer(L.ENHANCED_GLINKER, other, 0.5) == "NIL"
    unscored = {"candidates": [_cand("C_X", "exact", True, None)]}
    assert L.answer(L.ENHANCED_GLINKER, unscored, 0.5) == "NIL"


def test_the_linking_names_why_it_misses_a_candidate_it_leaves_out():
    # A spelled-alike gold concept below 0.6, the only candidate: left out.
    row = {"gold": "C_G", "aligned": True,
           "candidates": [_cand("C_G", "fuzzy", True, 0.9, 0.55)]}
    assert L.answer(L.ENHANCED_GLINKER, row, 0.5) == "NIL"
    assert L.glinker_cause(row, 0.5) == "left_out"
    # Of another kind: never the answer.
    other = {"gold": "C_X", "aligned": True, "candidates": [_cand("C_X", "subspan", False, 0.9)]}
    assert L.glinker_cause(other, 0.5) == "left_out"
    groups = L.enhanced_groups(other)
    assert len(groups) == 3 and not any(g for _n, g in groups)


def test_the_enhanced_dictionary_is_enhanced_glinker_without_the_model(work, sn):
    # The same candidates and groups, and in the deciding group the lookup's
    # first instead of the best-scored candidate.
    ecoli = {"gold": "C_ECO", "aligned": True,
             "candidates": [[*_cand("C_ENT", "genus_abbrev", True, 0.92)[:5], 1],
                            [*_cand("C_ECO", "exact", True, 0.85)[:5], 0]]}
    assert (L.answer(L.ENHANCED_DICTIONARY, ecoli, 0.5) == "C_ECO"
            == L.answer(L.ENHANCED_GLINKER, ecoli, 0.5))
    # two pieces of the right kind: the model takes the better-scored, the rules the first
    pieces = {"gold": "C_A", "aligned": True,
              "candidates": [[*_cand("C_B", "subspan", True, 0.9)[:5], 3],
                             [*_cand("C_A", "subspan", True, 0.6)[:5], 2]]}
    assert L.answer(L.ENHANCED_DICTIONARY, pieces, 0.5) == "C_A"
    assert L.answer(L.ENHANCED_GLINKER, pieces, 0.5) == "C_B"
    assert L.rules_cause(pieces) == "right" and L.glinker_cause(pieces, 0.5) == "model"
    # no scores: the rules still answer, the model cannot
    unscored = {"gold": "C_A", "aligned": False, "candidates": [[*_cand("C_A", "exact", True, None)[:5], 0]]}
    assert L.answer(L.ENHANCED_DICTIONARY, unscored, 0.5) == "C_A"
    assert L.answer(L.ENHANCED_GLINKER, unscored, 0.5) == "NIL"
    _gold(work, sn)
    result = L.run_link(work, "dev", scorer=fake_scorer(prefer="Polymerase"), target=sn, progress=False)
    for r in result.rows:
        assert (L.rules_cause(r) == "right") == (L.answer(L.ENHANCED_DICTIONARY, r, 0.5) == r["gold"])
        assert (L.glinker_cause(r, 0.5) == "right") == (L.answer(L.ENHANCED_GLINKER, r, 0.5) == r["gold"])
    body = "\n".join(L.report_lines(result))
    assert "wrong answers of the dictionary" in body
    assert "enhanced GLinker - enhanced dictionary:" in body


def test_the_final_run_needs_the_frozen_settings(work, sn):
    s = L.settings_from(work)
    assert L.frozen_problems(s) == []                  # the defaults are the frozen settings
    assert s.ner_floor == 0.6
    work.raw.setdefault("link", {})["template"] = "{label}"
    assert any(p.startswith("fingerprint") for p in L.frozen_problems(L.settings_from(work)))
    with pytest.raises(L.NotFrozen):
        L.run_link(work, "test", scorer=fake_scorer(), target=sn, final=True, progress=False)


def test_the_test_report_holds_no_what_if_and_no_single_page(work, sn):
    _gold(work, sn)
    result = L.run_link(work, "dev", scorer=fake_scorer(prefer="Polymerase"), target=sn, progress=False)
    assert all(r["ner_score"] >= 0.6 for r in result.recognized)   # the recognizer floor
    body = "\n".join(L.report_lines(result))
    assert "what-if: a stricter recognizer" in body and "per page, linking alone" in body
    result.split = "test"
    body = "\n".join(L.report_lines(result))
    assert "what-if" not in body and "per page, linking alone" not in body
    assert "the four approaches" in body and "frozen for the test run: yes" in body
    assert "(the test split's report lists no single mention)" in body


def test_the_simple_answers_see_only_the_exact_names(work, sn):
    # The simple dictionary takes the first exact name of the right kind
    # (else of any kind), the simple GLinker the best-scored one (NIL below the
    # threshold); pieces and spelled-alike names do not exist for them.
    two = {"gold": "C_B", "aligned": True,
           "candidates": [[*_cand("C_B", "exact", True, 0.9)[:5], 1],
                          [*_cand("C_A", "exact", True, 0.7)[:5], 0],
                          [*_cand("C_P", "subspan", True, 0.99)[:5], 2]]}
    assert L.answer(L.SIMPLE_DICTIONARY, two, 0.5) == "C_A"     # the lookup's first
    assert L.answer(L.SIMPLE_GLINKER, two, 0.5) == "C_B"        # the best score
    assert L.answer(L.SIMPLE_GLINKER, two, 0.95) == "NIL"       # below the threshold
    other = {"gold": "C_Y", "aligned": True,
             "candidates": [[*_cand("C_Y", "exact", False, 0.8)[:5], 0]]}
    assert L.answer(L.SIMPLE_DICTIONARY, other, 0.5) == "C_Y" == L.answer(L.SIMPLE_GLINKER, other, 0.5)
    assert L.answer(L.ENHANCED_DICTIONARY, other, 0.5) == "NIL"   # never another kind
    piece = {"gold": "C_P", "aligned": True,
             "candidates": [[*_cand("C_P", "subspan", True, 0.99)[:5], 0]]}
    assert L.answer(L.SIMPLE_DICTIONARY, piece, 0.5) == "NIL" == L.answer(L.SIMPLE_GLINKER, piece, 0.5)
    assert L.glinker_cause(piece, 0.5, groups=L.simple_groups) == "left_out"
    assert L.rules_cause(piece, groups=L.simple_groups) == "left_out"
    assert L.answer(L.ENHANCED_GLINKER, piece, 0.5) == "C_P"


def test_a_stored_run_is_read_back_without_linking_again(work, sn):
    _gold(work, sn)
    result = L.run_link(work, "dev", scorer=fake_scorer(prefer="Polymerase"), target=sn, progress=False)
    L.write_links(work, result)
    back = L.stored_result(work, "dev", target=sn)
    t = result.settings.nil_threshold
    assert len(back.rows) == len(result.rows) and len(back.recognized) == len(result.recognized)
    for _name, f in L.approaches():
        assert [f(r, t) for r in back.rows] == [f(r, t) for r in result.rows]
    assert back.source in "\n".join(L.report_lines(back))
    with pytest.raises(L.TestSplitLocked):
        L.stored_result(work, "test", target=sn)
    work.raw.setdefault("link", {})["template"] = "{label}"            # other settings now
    with pytest.raises(L.NotFrozen):
        L.stored_result(work, "dev", target=sn)


@pytest.mark.skipif(not _model_cached(), reason="GLinker's model is not in this machine's cache")
def test_the_real_model_scores_every_candidate_on_its_own():
    # What makes reading all four approaches off one run valid: a candidate
    # gets the same score whatever else is scored with it.
    from pipeline.config import DEFAULTS

    class Cfg:
        def get(self, sec, key):
            return "cpu" if (sec, key) == ("link", "device") else DEFAULTS[sec][key]

    score, _ = L.load_scorer(Cfg())
    text = "Isolates of E. coli were grown overnight in LB medium."
    a = text.index("E. coli")
    labels = ["Escherichia coli: A species of bacteria.", "Entamoeba coli: A species of amoeba.",
              "Enterotoxigenic Escherichia coli: A strain of Escherichia coli."]
    together = score(text, a, a + 7, labels)
    alone = [score(text, a, a + 7, [lab])[0] for lab in labels]
    assert together == alone
