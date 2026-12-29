"""The exploratory analysis: counts of the gold chunks, the
recognizer's labels and the linked corpus.

What matters: every part runs on the stage outputs it reads, the four ways of
counting are reported, and nothing written or reported holds document text.
"""

from __future__ import annotations

import csv

from pipeline import explore as E
from pipeline import link_corpus as C
from tests.test_gold import sn, work  # noqa: F401 -- fixtures
from tests.test_link import _gold, fake_scorer

#: Words of the fixture documents that must never appear in a report or CSV.
TEXT = ("grown", "treated", "persisted", "blood culture", "S. aureus", ".src")


def _all(work, sn):
    _gold(work, sn)
    C.run_corpus(work, mode="full", scorer=fake_scorer(prefer="Polymerase"), target=sn, progress=False)
    return E.run_explore(work, target=sn)


def test_every_part_runs_and_says_how_it_counts(work, sn):
    lines, files = _all(work, sn)
    body = "\n".join(lines)
    for heading in ("THE GOLD CHUNKS", "THE RECOGNIZER'S 13 LABELS", "THE LINKED CORPUS",
                    "concepts per chunk = each concept once per chunk", "long tail",
                    "spellings per concept", "where the gold concepts sit in NCIt",
                    "which recognizer label the gold mentions received",
                    "agreement baseline / enhanced GLinker", "document frequency"):
        assert heading in body, heading
    names = {f.name for f in files}
    assert {"gold_chunks.csv", "gold_concepts.csv", "gold_labels.csv", "ner_labels.csv",
            "corpus_chunks.csv", "corpus_concepts.csv", "corpus_rank_frequency.csv"} <= names
    with open(E.explore_dir(work) / "gold_chunks.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and all(int(r["mentions"]) >= int(r["concepts"]) for r in rows)


def test_nothing_reported_or_written_holds_text(work, sn):
    lines, files = _all(work, sn)
    body = "\n".join(lines) + "".join(f.read_text(encoding="utf-8") for f in files)
    for word in TEXT:
        assert word not in body, word
    assert not list(E.explore_dir(work).glob("*.tsv"))


def test_a_corpus_run_without_the_four_approaches_is_named_not_misread(work, sn):
    _gold(work, sn)
    C.run_corpus(work, mode="full", scorer=fake_scorer(), target=sn, progress=False)
    for p in C.corpus_dir(work).glob("*.jsonl"):           # rename the answers as an older run had them
        p.write_text(p.read_text(encoding="utf-8").replace('"simple_dictionary"', '"dictionary_v1"'),
                     encoding="utf-8")
    lines, _files = E.corpus_part(work, sn, E.explore_dir(work))
    assert "run the link-corpus step again" in "\n".join(lines)


def test_how_a_name_is_written():
    assert E.surface_form("S. aureus") == "genus abbreviation"
    assert E.surface_form("MRSA") == "acronym" and E.surface_form("PCR") == "acronym"
    assert E.surface_form("Staphylococcus aureus") == "full name"
    assert E.surface_form("16S") == "acronym" and E.surface_form("2024") == "full name"
