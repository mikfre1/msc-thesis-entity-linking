"""Recognition and coverage without a GPU: a fake predictor, three miniature
ontologies.

The fake predictor finds fixed strings, so every number below is known in
advance. The properties that matter most:

* offsets from windows land back on the right characters of the record;
* the stored NER output and the lookup file carry no text;
* each lookup rule fires where it should and only there.
"""

from __future__ import annotations

import json
import re

import pytest

from pipeline import coverage as C
from pipeline import ner as N
from pipeline.config import load_config
from pipeline.schema import Record, assemble, write_jsonl

# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

DOC_A = ("Staphylococcus aureus was isolated. Later S. aureus and Borrelia burgdorferi "
         "were tested by polymerase chain reaction (PCR). PCR confirmed it. "
         "Vancomycin was given. Klebsiella strains grew. Zorblax was seen. "
         "The immune response followed. Ibuprofen was given too. "
         "Proteus anguinus was mentioned. Cultures were grown.")
DOC_B = "Secret invented phrase about Escherichia coli and Blutkultur in German."

FAKE_FINDS = {
    "Staphylococcus aureus": "bacterium", "S. aureus": "bacterium",
    "Borrelia burgdorferi": "bacterium", "Klebsiella strains": "bacterium",
    "Proteus anguinus": "microorganism",
    "Escherichia coli": "bacterium", "Zorblax": "bacterium",
    "Vancomycin": "antibiotic", "Ibuprofen": "antibiotic", "PCR": "laboratory procedure",
    "immune response": "laboratory procedure", "Cultures": "laboratory procedure",
    "polymerase chain reaction": "laboratory procedure",
    "Blutkultur": "diagnostic test", "tested": "gene or protein",
}


def fake_predict(texts, labels, threshold):
    out = []
    for t in texts:
        ents = []
        for s, lab in FAKE_FINDS.items():
            for m in re.finditer(re.escape(s), t):
                ents.append({"start": m.start(), "end": m.end(), "label": lab, "score": 0.8})
        out.append(ents)
    return out


def _names_dmp(path):
    rows = [
        ("1280", "Staphylococcus aureus", "scientific name"),
        ("1279", "Staphylococcus", "scientific name"),
        ("99999", "Sericulus aureus", "scientific name"),
        ("64895", "Borreliella burgdorferi", "scientific name"),
        ("64895", "Borrelia burgdorferi Johnson et al. 1984", "authority"),
        ("562", "Escherichia coli", "scientific name"),
        ("570", "Klebsiella", "scientific name"),
        # an amphibian: the olm. Its genus name is also a bacterium genus, and
        # nothing in the taxonomy index says which kind of thing it is.
        ("210425", "Proteus anguinus", "scientific name"),
    ]
    path.write_text("".join(f"{a}\t|\t{b}\t|\t\t|\t{c}\t|\n" for a, b, c in rows),
                    encoding="utf-8")


def _nodes_dmp(path):
    """tax_id | parent | rank. 2 is Bacteria, 2759 Eukaryota, as in the real file."""
    rows = [("1", "1", "no rank"), ("2", "1", "superkingdom"), ("2759", "1", "superkingdom"),
            ("1279", "2", "genus"), ("1280", "1279", "species"), ("64895", "2", "species"),
            ("562", "2", "species"), ("570", "2", "genus"), ("99999", "2759", "species"),
            ("210425", "2759", "species")]
    path.write_text("".join(f"{a}\t|\t{b}\t|\t{c}\t|\n" for a, b, c in rows),
                    encoding="utf-8")


def _snomed(root):
    t = root / "Terminology"
    t.mkdir(parents=True)
    concept = "id\teffectiveTime\tactive\tmoduleId\tdefinitionStatusId\n"
    concepts = ["138875005", "71388002", "105590001", "64572001", "123038009", "116680003",
                "272394005", "9000001", "9000002", "9000003", "9000004", "768681000",
                "410607006", "3092008"]
    (t / "sct2_Concept_Snapshot_INT_20260801.txt").write_text(
        concept + "".join(f"{c}\t2026\t1\t0\t0\n" for c in concepts), encoding="utf-8")
    fsn = "900000000000003001"
    desc = [("71388002", "Procedure (procedure)"), ("105590001", "Substance (substance)"),
            ("64572001", "Disease (disorder)"), ("123038009", "Specimen (specimen)"),
            ("116680003", "Is a (attribute)"),
            ("9000001", "Vancomycin (substance)"),
            ("9000002", "Blood culture (procedure)"),
            ("9000003", "Ibuprofen (substance)"),
            ("272394005", "Technique (qualifier value)"),
            ("9000004", "Culture technique (qualifier value)"),
            ("410607006", "Organism (organism)"),
            ("3092008", "Staphylococcus aureus (organism)")]
    (t / "sct2_Description_Snapshot-en_INT_20260801.txt").write_text(
        "id\teffectiveTime\tactive\tmoduleId\tconceptId\tlanguageCode\ttypeId\tterm\tcs\n"
        + "".join(f"d{i}\t2026\t1\t0\t{c}\ten\t{fsn}\t{term}\tx\n"
                  for i, (c, term) in enumerate(desc)), encoding="utf-8")
    rel = "id\teffectiveTime\tactive\tmoduleId\tsourceId\tdestinationId\tgroup\ttypeId\tchar\tmod\n"
    rels = [("9000002", "71388002", "116680003"),
            ("9000004", "272394005", "116680003"),
            ("3092008", "410607006", "116680003"),
            ("9000003", "105590001", "116680003"),
            ("9000001", "105590001", "116680003"),
            ("9000001", "768681000", "726542003")]
    (t / "sct2_Relationship_Snapshot_INT_20260801.txt").write_text(
        rel + "".join(f"r{i}\t2026\t1\t0\t{s}\t{d}\t0\t{ty}\t0\t0\n"
                      for i, (s, d, ty) in enumerate(rels)), encoding="utf-8")
    (root / "kb_version.json").write_text('{"kb_version": "snomed-test"}', encoding="utf-8")


def _ncit(path, procedure_root_name="Intervention or Procedure"):
    """code, IRI, parents, synonyms, definition, display, status, semantic type."""
    rows = [("C25218", "", "", procedure_root_name, "", procedure_root_name, "", "Activity"),
            ("C1", "", "C25218", "Polymerase Chain Reaction|PCR", "",
             "Polymerase Chain Reaction", "", "Laboratory Procedure"),
            # a second "PCR", of another kind, with the lower code: without the
            # type as a tie-breaker it would be the first candidate
            ("C0999", "", "", "Pityriasis Circinata|PCR", "", "Pityriasis Circinata", "",
             "Disease or Syndrome"),
            ("C17930", "", "C17", "Immune Response", "", "Immune Response", "",
             "Organism Function"),
            # "Cultures" names an idea exactly; its singular names the procedure.
            # Only a search that goes on past the exact match finds the latter.
            ("C16478", "", "", "Cultures|Culture Idea", "", "Culture Idea", "",
             "Idea or Concept"),
            ("C25300", "", "C25218", "Culture|Microbial Culture Procedure", "",
             "Microbial Culture Procedure", "", "Laboratory Procedure"),
            ("C14250", "", "", "Organism", "", "Organism", "", "Organism"),
            ("C14290", "", "C14250", "Staphylococcus aureus", "", "Staphylococcus aureus", "",
             "Bacterium"),
            ("C258", "", "", "Antibiotic", "", "Antibiotic", "", "Pharmacologic Substance"),
            ("C52588", "", "", "Antibacterial Agent", "", "Antibacterial Agent", "",
             "Pharmacologic Substance"),
            ("C280", "", "", "Antitubercular Agent", "", "Antitubercular Agent", "",
             "Pharmacologic Substance"),
            ("C925", "", "C258", "Vancomycin", "A glycopeptide antibiotic.", "Vancomycin", "",
             "Antibiotic|Pharmacologic Substance")]
    path.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def work(tmp_path, corpus):
    w = tmp_path / "work"
    kb = tmp_path / "kb"
    kb.mkdir()
    _names_dmp(kb / "names.dmp")
    _nodes_dmp(kb / "nodes.dmp")
    _snomed(kb / "snomed")
    _ncit(kb / "Thesaurus.txt")
    (w / "outputs" / "records" / "auxiliary").mkdir(parents=True)
    recs = []
    for i, (doc, role) in enumerate([(DOC_A, "main"), (DOC_B, "main")]):
        text, blocks = assemble([("paragraph", doc, {})])
        recs.append(Record(doc_id=f"imm_{i:08x}", folder="IMM_Publication", format="pdf",
                           role=role, converter="t", tool={}, bundle_version="t",
                           status="ok", text=text, blocks=blocks, content_key=f"k{i}"))
    write_jsonl(w / "outputs" / "records" / "imm_publication.jsonl", recs)
    text, blocks = assemble([("table", "Escherichia coli | 1", {})])
    write_jsonl(w / "outputs" / "records" / "auxiliary" / "data_safety_sheets.jsonl",
                [Record(doc_id="sds_aux00001", folder="Data Safety Sheets", format="xlsx",
                        role="auxiliary", converter="t", tool={}, bundle_version="t",
                        status="ok", text=text, blocks=blocks, content_key="ka")])
    (w / "config.yaml").write_text(
        f"data_root: {corpus.as_posix()}\nwork_root: {w.as_posix()}\n"
        f"kb:\n  ncbi_names: {(kb / 'names.dmp').as_posix()}\n"
        f"  ncbi_nodes: {(kb / 'nodes.dmp').as_posix()}\n"
        f"  snomed_release: {(kb / 'snomed').as_posix()}\n"
        f"  ncit_thesaurus: {(kb / 'Thesaurus.txt').as_posix()}\n"
        "ner:\n  window_words: 12\n  window_overlap: 4\n  batch_size: 3\n"
        "", encoding="utf-8")
    return load_config(w / "config.yaml")


@pytest.fixture
def ran(work):
    N.run_ner(work, mode="full", predictor=fake_predict, progress=False)
    lookups = C.load_lookups(work)
    rows, labels = C.build_rows(work, lookups)
    return work, lookups, rows, labels


def surface_of(cfg, row):
    rec = C.load_records_by_id(cfg)[row.doc_id]
    return rec.text[row.start:row.end]


# --------------------------------------------------------------------------
# the recognizer
# --------------------------------------------------------------------------


def test_windows_overlap_and_cover_every_word():
    text = " ".join(f"w{i}" for i in range(30))
    ws = N.windows(text, 0, len(text), 10, 3)
    assert ws[0][0] == 0 and ws[-1][1] == len(text)
    assert len(ws) == 4                   # starts at words 0, 7, 14, 21


def test_a_block_without_words_has_no_windows():
    assert N.windows("   ", 0, 3, 10, 3) == []


def test_merge_keeps_the_best_of_overlapping_spans():
    m = N.merge([[0, 0, 10, "a", 0.6], [0, 5, 15, "b", 0.9], [0, 0, 10, "a", 0.6]])
    assert m == [[0, 5, 15, "b", 0.9]]


def test_offsets_point_at_the_right_characters(ran):
    cfg, _, rows, _ = ran
    got = {surface_of(cfg, r) for r in rows}
    assert {"Staphylococcus aureus", "S. aureus", "PCR", "Vancomycin"} <= got


def test_a_mention_across_a_window_boundary_is_found_once(ran):
    cfg, _, rows, _ = ran
    n = sum(1 for r in rows if surface_of(cfg, r) == "Staphylococcus aureus")
    assert n == 1


def test_ner_output_holds_no_text(work):
    N.run_ner(work, mode="full", predictor=fake_predict, progress=False)
    body = "".join(p.read_text(encoding="utf-8") for p in N.ner_dir(work).glob("*.jsonl"))
    assert "Staphylococcus" not in body and "Secret invented" not in body


def test_auxiliary_records_are_run_into_their_own_file(work):
    N.run_ner(work, mode="full", predictor=fake_predict, progress=False)
    assert (N.ner_dir(work) / "data_safety_sheets.auxiliary.jsonl").is_file()


def test_a_second_run_resumes_everything(work):
    N.run_ner(work, mode="full", predictor=fake_predict, progress=False)
    r = N.run_ner(work, mode="full", predictor=fake_predict, progress=False)
    assert r.run == 0 and r.resumed == 3


def test_a_label_change_reruns_everything(work):
    N.run_ner(work, mode="full", predictor=fake_predict, progress=False)
    work.raw.setdefault("ner", {})["threshold"] = 0.6
    r = N.run_ner(work, mode="full", predictor=fake_predict, progress=False)
    assert r.run == 3


def test_a_killed_run_keeps_its_partial_work(work):
    calls = {"n": 0}

    def dies(texts, labels, threshold):
        calls["n"] += 1
        if calls["n"] > 2:
            raise KeyboardInterrupt
        return fake_predict(texts, labels, threshold)

    with pytest.raises(KeyboardInterrupt):
        N.run_ner(work, mode="full", predictor=dies, progress=False)
    r = N.run_ner(work, mode="full", predictor=fake_predict, progress=False)
    assert r.resumed >= 1


def test_the_default_label_set_is_the_thesis_set(work):
    labels = work.get("ner", "labels")
    assert len(labels) == 13 and "gene or protein" in labels
    assert set(work.get("ner", "types").values()) == {"microorganism", "antibiotic", "procedure"}


# --------------------------------------------------------------------------
# the coverage step
# --------------------------------------------------------------------------


def _hit(cfg, rows, surface, ont, method="general"):
    for r in rows:
        if surface_of(cfg, r) == surface and (ont, method) in r.hits:
            return r.hits[(ont, method)]
    raise AssertionError(surface)


def test_exact_match(ran):
    cfg, _, rows, _ = ran
    assert _hit(cfg, rows, "Staphylococcus aureus", "ncbi_taxonomy", "exact").concepts == ("1280",)


def test_genus_abbreviation_uses_the_document_context(ran):
    cfg, _, rows, _ = ran
    assert _hit(cfg, rows, "S. aureus", "ncbi_taxonomy", "exact").rule == "none"
    assert not _hit(cfg, rows, "S. aureus", "ncbi_taxonomy").covered      # general
    h = _hit(cfg, rows, "S. aureus", "ncbi_taxonomy", "abbrev")
    assert h.rule == "genus_abbrev" and h.concepts[0] == "1280"


def test_a_generic_tail_is_removed(ran):
    cfg, _, rows, _ = ran
    assert _hit(cfg, rows, "Klebsiella strains", "ncbi_taxonomy").rule == "variant"


def test_an_abbreviation_defined_in_the_document_is_expanded(ran):
    cfg, _, rows, _ = ran
    # SNOMED has no "PCR" and no "polymerase chain reaction"; NCIt has both.
    assert _hit(cfg, rows, "PCR", "ncit").rule == "exact"
    assert not _hit(cfg, rows, "PCR", "snomed_ct").covered


def test_an_antibiotic_with_the_disposition_fits(ran):
    cfg, _, rows, _ = ran
    h = _hit(cfg, rows, "Vancomycin", "snomed_ct", "exact")
    assert h.concepts == ("9000001",) and h.fits and h.kinds == ("substance",)


def test_a_made_up_organism_is_not_covered(ran):
    cfg, _, rows, _ = ran
    assert not _hit(cfg, rows, "Zorblax", "ncbi_taxonomy").covered


def test_competitors_are_counted_but_never_looked_up(ran):
    cfg, _, rows, labels = ran
    assert labels["gene or protein"] >= 1
    assert all(r.label != "gene or protein" for r in rows)


def test_the_table_has_both_methods_and_a_folder_row_for_auxiliary(ran):
    cfg, _, rows, _ = ran
    table = C.aggregate(rows, cfg)
    assert {r["method"] for r in table} == {"exact", "general", "abbrev"}
    assert "Data Safety Sheets (auxiliary)" in {r["value"] for r in table if r["dimension"] == "folder"}
    d = [r for r in table if r["threshold"] == 0.5 and r["dimension"] == "all"
         and r["entity_type"] == "microorganism" and r["method"] == "general"][0]
    e = [r for r in table if r["threshold"] == 0.5 and r["dimension"] == "all"
         and r["entity_type"] == "microorganism" and r["method"] == "exact"][0]
    assert d["covered"] > e["covered"]


# --- the whole ontology, and the kind of every match ----------


def _row(cfg, rows, surface):
    return next(r for r in rows if surface_of(cfg, r) == surface)


def _cell(table, etype, ont, method="general", dim="all", threshold=0.5):
    return next(x for x in table if x["dimension"] == dim and x["threshold"] == threshold
                and x["entity_type"] == etype and x["ontology"] == ont and x["method"] == method)


def test_a_match_of_another_kind_is_covered_and_says_so(ran):
    """NCIt names "immune response", but not as a procedure: it is covered,
    of another kind."""
    cfg, _, rows, _ = ran
    h = _row(cfg, rows, "immune response").hits[("ncit", "general")]
    assert h.covered and h.fits is False
    assert h.concepts == ("C17930",) and h.kinds == ("Organism Function",)


def test_a_substance_without_the_disposition_is_covered_but_does_not_fit(ran):
    cfg, _, rows, _ = ran
    h = _row(cfg, rows, "Ibuprofen").hits[("snomed_ct", "general")]
    assert h.covered and h.fits is False and h.kinds == ("substance",)


def test_the_type_decides_between_two_senses(ran):
    """"PCR" is a procedure and a disease here. The disease has the lower code,
    so it would come first; the label puts the procedure first."""
    cfg, _, rows, _ = ran
    h = _row(cfg, rows, "PCR").hits[("ncit", "exact")]
    assert h.concepts == ("C1", "C0999")
    assert h.kinds == ("Laboratory Procedure", "Disease or Syndrome")
    assert h.fits and h.n_fitting == 1


def test_the_dictionary_prefers_a_fitting_match_from_a_later_rule():
    """An exact match of the wrong kind no longer ends the search."""
    class Index:
        def lookup(self, s):
            return {"cultures": ["X1"], "culture": ["P1"]}.get(s.casefold(), [])

    lk = C.Lookup("x", Index())
    assert lk.general("cultures", {}).concepts == ("X1",)     # no kind asked for
    h = lk.general("cultures", {}, members={"P1"})
    assert (h.rule, h.concepts) == ("variant", ("P1",))
    h = lk.general("cultures", {}, members={"Z9"})
    assert (h.rule, h.concepts) == ("exact", ("X1",))    # nothing fits: the first match stays


def test_fit_is_exactly_what_the_restricted_index_would_have_covered(ran):
    """Fitting on the whole ontology, for both
    methods, is covered on the old restricted index -- mention for mention."""
    from pipeline.ontology import NcitKB, SnomedKB

    cfg, lookups, rows, _ = ran
    restricted = {
        ("procedure", "ncit"): NcitKB.load(cfg.kb_path("ncit_thesaurus"),
                                           root_name="Intervention or Procedure"),
        ("antibiotic", "snomed_ct"): SnomedKB.from_disposition(cfg.kb_path("snomed_release")),
    }
    for (etype, ont), index in restricted.items():
        old, _ = C.build_rows(cfg, {ont: C.Lookup(ont, index)}, {etype: [ont]},
                              {(etype, ont): None})
        old = [r for r in old if r.etype == etype]
        new = [r for r in rows if r.etype == etype]
        assert len(old) == len(new) > 0
        for a, b in zip(old, new):
            for method in ("exact", "general"):
                assert a.hits[(ont, method)].covered == b.hits[(ont, method)].fits, \
                    (etype, ont, method, surface_of(cfg, b))


def test_a_plural_finds_the_procedure_behind_an_idea(ran):
    cfg, _, rows, _ = ran
    h = _row(cfg, rows, "Cultures").hits[("ncit", "general")]
    assert (h.rule, h.concepts, h.fits) == ("variant", ("C25300",), True)
    assert not _row(cfg, rows, "Cultures").hits[("ncit", "exact")].fits


# --- three methods: exact, general for all, abbrev for organisms


def test_every_organism_ontology_reads_a_genus_abbreviation_the_same_way(ran):
    """"S. aureus": not covered by general in any ontology, covered by abbrev
    in all three, each from its own species names."""
    cfg, _, rows, _ = ran
    r = _row(cfg, rows, "S. aureus")
    for ont, concept in (("snomed_ct", "3092008"), ("ncit", "C14290"),
                         ("ncbi_taxonomy", "1280")):
        assert not r.hits[(ont, "general")].covered, ont
        h = r.hits[(ont, "abbrev")]
        assert (h.rule, h.concepts[0], h.fits) == ("genus_abbrev", concept, True), ont
    assert r.hits[("snomed_ct", "abbrev")].how == "context"


def test_ncbi_builds_its_abbreviations_like_the_others(tmp_path):
    from pipeline.ontology import GenusAbbreviations, NcbiKB

    _names_dmp(tmp_path / "names.dmp")
    x = GenusAbbreviations.from_index(NcbiKB.load(tmp_path / "names.dmp"))
    assert x.abbreviation("S. aureus") == ("1280", "99999")      # lower taxid first


def test_only_organisms_get_the_abbrev_method(ran):
    cfg, lookups, rows, _ = ran
    assert all(lk.abbrevs is None for lk in lookups.values())   # plain lookups
    assert all(("snomed_ct", "abbrev") not in r.hits for r in rows if r.etype != "microorganism")
    assert all(("ncbi_taxonomy", "abbrev") in r.hits for r in rows if r.etype == "microorganism")


def test_general_uses_the_same_three_rules_everywhere(ran):
    cfg, _, rows, _ = ran
    table = C.aggregate(rows, cfg)
    assert all(r["rule_genus_abbrev"] == 0 for r in table if r["method"] != "abbrev")
    assert C.RULES == ("exact", "variant", "doc_abbrev")


def test_the_authority_rule_is_gone(ran):
    """NCBI stores "Borrelia burgdorferi" only with an author citation; no
    other ontology has citations, so the rule that read them was dropped."""
    cfg, _, rows, _ = ran
    r = _row(cfg, rows, "Borrelia burgdorferi")
    assert not r.hits[("ncbi_taxonomy", "general")].covered
    assert not r.hits[("ncbi_taxonomy", "abbrev")].covered


def test_the_abbreviation_index_is_built_from_organism_names_only():
    from pipeline.ontology import GenusAbbreviations

    class Index:
        preferred = {"1": "Staphylococcus aureus (organism)", "3": "Sericulus aureus (bird)"}

        def canonical_key(self, c):
            return {"1": "staphylococcus aureus", "3": "sericulus aureus"}[c]

    assert GenusAbbreviations.from_index(Index(), members={"1"}).abbreviation("S. aureus") == ("1",)
    assert GenusAbbreviations.from_index(Index()).abbreviation("S. aureus") == ("1", "3")


def test_the_abbreviation_block_of_the_report(ran):
    cfg, lookups, _, _ = ran
    body = "\n".join(C.abbreviation_lines(
        C.organism_lookups(cfg, lookups, C.load_fits(cfg, lookups))))
    assert "snomed_ct" in body and "ncit" in body and "aureus" not in body


def test_a_mention_nothing_names_is_still_uncovered(ran):
    cfg, _, rows, _ = ran
    r = _row(cfg, rows, "Blutkultur")
    assert all(not h.covered and h.fits is False for h in r.hits.values())


def test_every_organism_fits_and_its_kind_is_its_region(ran):
    cfg, _, rows, _ = ran
    h = _row(cfg, rows, "Staphylococcus aureus").hits[("ncbi_taxonomy", "general")]
    assert h.fits and h.kinds[0] == "bacteria"


def test_an_organism_outside_the_microbial_regions_is_visible(ran):
    """An amphibian in a bacterium's genus. It matches and it "fits" -- every
    concept in NCBI is an organism -- and its kind says what it is."""
    cfg, _, rows, _ = ran
    h = _row(cfg, rows, "Proteus anguinus").hits[("ncbi_taxonomy", "general")]
    assert h.concepts == ("210425",) and h.kinds == ("other_eukaryota",)


def test_fitting_coverage_and_kinds_reach_the_table(ran):
    cfg, _, rows, labels = ran
    table = C.aggregate(rows, cfg)
    r = _cell(table, "procedure", "ncit")
    # PCR twice, polymerase chain reaction, Cultures: fitting. Immune response: not.
    assert r["covered"] == 5 and r["covered_fitting"] == 4
    assert r["fitting_coverage_pct"] < r["mention_coverage_pct"]
    assert r["fit_decided"] == 2                     # both PCRs
    assert r["_kinds"] == {"Laboratory Procedure": 4, "Organism Function": 1}
    coverage_csv, kinds_csv, _ = C.write_table(cfg, table, labels)
    assert "_kinds" not in coverage_csv.read_text(encoding="utf-8")
    assert "Organism Function" in kinds_csv.read_text(encoding="utf-8")


def test_the_kind_block_of_the_report(ran):
    cfg, _, rows, _ = ran
    body = "\n".join(C.kind_lines(C.aggregate(rows, cfg)))
    assert "procedure / ncit: 5 covered, 80.0% of the fitting kind" in body
    assert "other_eukaryota" in body and "Proteus" not in body and "immune" not in body


def test_the_fit_regions_resolve_and_are_reported(ran):
    cfg, lookups, _, _ = ran
    fits = C.load_fits(cfg, lookups)
    assert fits[("microorganism", "ncbi_taxonomy")] is None
    assert fits[("microorganism", "snomed_ct")] == {"410607006", "3092008"}
    assert fits[("microorganism", "ncit")] == {"C14250", "C14290"}
    assert fits[("procedure", "ncit")] == {"C25218", "C1", "C25300"}
    assert fits[("antibiotic", "ncit")] == {"C258", "C52588", "C280", "C925"}
    assert {"9000002", "9000004"} <= fits[("procedure", "snomed_ct")]   # Technique too
    assert fits[("antibiotic", "snomed_ct")] == {"9000001"}
    body = "\n".join(C.fit_lines(cfg, lookups, fits))
    assert "branch C25218 Intervention or Procedure  -> 3 concepts" in body
    assert "every concept" in body


def test_a_fit_root_that_changed_its_meaning_is_refused(tmp_path):
    from pipeline.ontology import NcitKB, RestrictionError

    _ncit(tmp_path / "T.txt", procedure_root_name="Something Else")
    kb = NcitKB.load(tmp_path / "T.txt", whole=True)
    with pytest.raises(RestrictionError, match="expected 'Intervention or Procedure'"):
        kb.branch(("C25218",))


def test_a_restricted_target_name_is_refused_with_a_hint(work):
    work.raw.setdefault("coverage", {})["targets"] = {"procedure": ["snomed_procedure"]}
    problems = "\n".join(work.coverage_problems())
    assert "'snomed_ct'" in problems and "restricted index" in problems


def test_a_target_without_a_fit_entry_is_a_problem(work):
    work.raw.setdefault("coverage", {})["fit"] = {"procedure": {"ncit": "branch:C25218"}}
    problems = "\n".join(work.coverage_problems())
    assert "coverage.fit has no entry for procedure / snomed_ct" in problems


def test_a_work_root_without_nodes_dmp_still_runs(work):
    work.raw["kb"]["ncbi_nodes"] = "does/not/exist.dmp"
    N.run_ner(work, mode="full", predictor=fake_predict, progress=False)
    rows, _ = C.build_rows(work, C.load_lookups(work))
    h = _row(work, rows, "Staphylococcus aureus").hits[("ncbi_taxonomy", "general")]
    assert h.fits and h.kinds[0] == "organism"


def test_the_regions_can_be_switched_off(work):
    work.raw.setdefault("coverage", {})["ncbi_regions"] = False
    assert C.load_lookups(work)["ncbi_taxonomy"].index.regions is None


def test_every_node_gets_a_region(tmp_path):
    from pipeline.ontology import NcbiRegions

    _nodes_dmp(tmp_path / "nodes.dmp")
    reg = NcbiRegions.load(tmp_path / "nodes.dmp")
    assert reg.region("1280") == "bacteria"        # through its genus
    assert reg.region("99999") == "other_eukaryota"
    assert reg.region("1") == "other"              # the root itself
    assert reg.region("77777") == "other"          # a taxid this release lacks
    assert reg.region(None) == "other"


def test_a_higher_threshold_drops_mentions(ran):
    """The fake scores 0.8, so nothing survives 0.9."""
    cfg, _, rows, _ = ran
    table = C.aggregate(rows, cfg)
    assert any(r["threshold"] == 0.7 for r in table)
    assert not any(r["threshold"] == 0.9 for r in table)


def test_a_short_form_defined_in_the_document_is_looked_up_by_its_long_form():
    class Index:
        def lookup(self, s):
            return ["C9"] if s.casefold() == "whole genome sequencing" else []

    lk = C.Lookup("x", Index())
    hit = lk.general("WGS", {"wgs": "whole genome sequencing"})
    assert hit.rule == "doc_abbrev" and hit.concepts == ("C9",)
    assert lk.general("WGS", {}).rule == "none"


def test_lookup_file_and_tables_hold_no_text(ran):
    cfg, _, rows, labels = ran
    paths = [C.write_lookups(cfg, rows), *C.write_table(cfg, C.aggregate(rows, cfg), labels)]
    body = "".join(p.read_text(encoding="utf-8") for p in paths)
    for word in ("Staphylococcus", "Vancomycin", "Secret invented", "Zorblax", "PCR"):
        assert word not in body, word


def test_the_report_lines_hold_no_text(ran):
    cfg, lookups, rows, _ = ran
    table = C.aggregate(rows, cfg)
    body = "\n".join(C.summary_lines(table) + C.threshold_lines(table) + C.rule_lines(table)
                     + C.ontology_lines(lookups) + C.kind_lines(table)
                     + C.fit_lines(cfg, lookups, C.load_fits(cfg, lookups)))
    assert "Staphylococcus" not in body and "Zorblax" not in body


def test_coverage_refuses_to_start_without_its_ontologies(work):
    work.raw["kb"]["ncit_thesaurus"] = "does/not/exist.txt"
    problems = "\n".join(work.coverage_problems())
    assert "ncit: nothing at" in problems
    assert "fetch-kb --kb ncit" in problems        # and how to get it


def test_abbreviation_pairs():
    pairs = C.abbreviation_pairs("tested by polymerase chain reaction (PCR) and "
                                 "whole genome sequencing (WGS).")
    assert pairs == {"pcr": "polymerase chain reaction", "wgs": "whole genome sequencing"}


def test_variants():
    assert "Klebsiella" in C.variants("Klebsiella strains")
    assert "cephalosporin" in C.variants("cephalosporins")


# --------------------------------------------------------------------------
# running out of GPU memory
# --------------------------------------------------------------------------


class OomPredictor:
    """Fails with an out-of-memory error above ``fits`` texts per call."""

    def __init__(self, fits: int) -> None:
        self.fits = fits
        self.calls = []

    def __call__(self, texts, labels, threshold):
        self.calls.append(len(texts))
        if len(texts) > self.fits:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return fake_predict(texts, labels, threshold)


def test_a_batch_that_does_not_fit_is_halved_not_lost(work):
    predictor = OomPredictor(fits=1)
    result = N.run_ner(work, mode="full", predictor=predictor, progress=False)
    assert result.oom_retries > 0
    assert result.windows_skipped == 0
    assert min(predictor.calls) == 1          # it went all the way down to one
    rows = N.load_ner(work)
    assert sum(len(d["mentions"]) for d in rows) > 0


def test_a_single_window_that_never_fits_is_counted_not_raised(work):
    result = N.run_ner(work, mode="full", predictor=OomPredictor(fits=0), progress=False)
    assert result.windows_skipped > 0
    assert "windows skipped" in "\n".join(N.report_lines(result, work))


def test_any_other_error_still_stops_the_run(work):
    def broken(texts, labels, threshold):
        raise RuntimeError("the model file is corrupt")

    with pytest.raises(RuntimeError, match="corrupt"):
        N.run_ner(work, mode="full", predictor=broken, progress=False)


def test_the_batch_size_can_be_overridden_without_editing_config(work):
    predictor = OomPredictor(fits=99)
    N.run_ner(work, mode="full", predictor=predictor, progress=False, batch_size=1)
    assert max(predictor.calls) == 1


def test_main_and_auxiliary_are_their_own_breakdown(ran):
    """The auxiliary stock lists are dense with substance names and are not
    corpus documents: the overall figure must be separable from them."""
    cfg, _, rows, _ = ran
    table = C.aggregate(rows, cfg)
    roles = {r["value"] for r in table if r["dimension"] == "role"}
    assert roles == {"main", "auxiliary"}


def test_a_document_that_lost_a_window_is_named_and_can_be_redone(work):
    """One window skipped means text nobody looked at. The document must be
    identifiable, so it can be re-run alone at a smaller batch."""
    N.run_ner(work, mode="full", predictor=OomPredictor(fits=0), progress=False)
    hurt = N.incomplete_docs(work)
    assert hurt, "a skipped window must be recorded on its document"

    # the repair run: only those documents, and this time they fit
    result = N.run_ner(work, mode="full", predictor=fake_predict, progress=False,
                       only=hurt, batch_size=1)
    assert result.run == len(hurt) and result.resumed == 0
    assert N.incomplete_docs(work) == []
    assert sum(len(d["mentions"]) for d in N.load_ner(work)) > 0


def test_a_repair_run_leaves_the_other_documents_alone(work):
    N.run_ner(work, mode="full", predictor=fake_predict, progress=False)
    before = {d["doc_id"]: len(d["mentions"]) for d in N.load_ner(work)}
    one = sorted(before)[:1]
    N.run_ner(work, mode="full", predictor=fake_predict, progress=False, only=one)
    after = {d["doc_id"]: len(d["mentions"]) for d in N.load_ner(work)}
    assert before == after


def test_small_and_long_tail_values_are_summarised_not_printed(ran):
    """A language breakdown can run to dozens of values, most of them
    identifier noise, and would truncate the report."""
    cfg, _, rows, _ = ran
    table = C.aggregate(rows, cfg)
    # invent a long tail: one mention each in many "languages"
    tail = []
    for i in range(40):
        tail.append({**table[0], "dimension": "language", "value": f"xx{i}",
                     "mentions": 1, "small_cell": True})
    lines = C.summary_lines(table + tail, ("language",), max_values=5)
    body = "\n".join(lines)
    assert "not shown" in body
    assert sum(1 for line in lines if line.startswith("  ") and "xx" in line) == 0
    assert len(lines) < 20


def test_the_csv_still_has_every_cell(ran):
    cfg, _, rows, labels = ran
    table = C.aggregate(rows, cfg)
    paths = C.write_table(cfg, table, labels)
    body = (p for p in paths if p.name == "coverage.csv")
    rows_written = sum(1 for _ in next(body).read_text(encoding="utf-8").splitlines()) - 1
    assert rows_written == len(table)


def test_a_genus_abbreviation_records_how_it_resolved(ran):
    """The lowest-id fallback is the weakest step of the dictionary lookup, so
    how often it decides is counted separately."""
    cfg, _, rows, _ = ran
    table = C.aggregate(rows, cfg)
    org = [r for r in table if r["dimension"] == "all" and r["method"] == "abbrev"
           and r["entity_type"] == "microorganism"][0]
    assert org["rule_genus_abbrev"] == (org["genus_by_context"] + org["genus_by_prior"]
                                        + org["genus_by_unique"])
    assert org["genus_by_context"] >= 1        # "S. aureus" with Staphylococcus in the document


def test_folder_and_language_are_also_crossed(ran):
    """Language and document type are confounded; only the crossed cells hold
    one of them constant."""
    cfg, _, rows, _ = ran
    table = C.aggregate(rows, cfg)
    crossed = {r["value"] for r in table if r["dimension"] == "folder x language"}
    assert any(" / " in v for v in crossed)
    assert {r["value"] for r in table if r["dimension"] == "folder x references"}


def test_ncbi_candidates_are_in_numeric_id_order():
    from pipeline.ontology import _taxid_key
    assert sorted(["1280", "562", "110766"], key=_taxid_key) == ["562", "1280", "110766"]
