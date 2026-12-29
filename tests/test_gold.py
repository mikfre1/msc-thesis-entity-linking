"""Chunks and the gold set, on synthetic records and a miniature NCIt.

What matters most: chunks are cut the same way every time, never across an
excluded reference list, and never longer than ``max_words``; and the gold
files hold offsets and ids, no text.

``write_gold_set`` writes a small gold set in the format of the README for
the other test modules: one chunk per document, two documents per folder,
the first a development chunk, and every recognized mention on a chunk
linked to the codes of ``IDS``.
"""

from __future__ import annotations

import json
import random
import re

import pytest

from pipeline import gold as G
from pipeline import ner as N
from pipeline.config import load_config
from pipeline.schema import Record, assemble, write_jsonl
from tests.test_coverage_stages import _ncit

SENTENCE = ("Staphylococcus aureus was grown in blood culture and treated with "
            "vancomycin while S. aureus persisted.")


def words(n: int) -> str:
    """Exactly n words of the sentence above, repeated."""
    base = SENTENCE.split()
    return " ".join(base[i % len(base)] for i in range(n))


FINDS = {"Staphylococcus aureus": "bacterium", "S. aureus": "bacterium",
         "vancomycin": "antibiotic", "blood culture": "laboratory procedure"}


def fake_predict(texts, labels, threshold):
    out = []
    for t in texts:
        out.append([{"start": m.start(), "end": m.end(), "label": lab, "score": 0.9}
                    for s, lab in FINDS.items() for m in re.finditer(re.escape(s), t)])
    return out


def record(doc_id, folder, fmt, parts):
    text, blocks = assemble(parts)
    return Record(doc_id=doc_id, folder=folder, format=fmt, role="main", converter="t",
                  tool={}, bundle_version="t", status="ok", text=text, blocks=blocks,
                  content_key=f"k-{doc_id}", rel_path=f"{folder}/{doc_id}.src")


def corpus_records():
    refs = {"section": "references"}
    imm = [
        record("imm_long", "IMM_Publication", "xml",
               [("paragraph", words(100), {"xpath": f"/p[{i}]"}) for i in range(12)]
               + [("paragraph", words(80), refs), ("paragraph", words(80), refs)]),
        record("imm_pdf", "IMM_Publication", "pdf",
               [("paragraph", words(80), {"page": 1 + i // 2, "pdf_block": i}) for i in range(4)]),
        record("imm_short", "IMM_Publication", "jsonl", [("abstract", words(60), {})]),
    ]
    sds = [
        record("sds_long", "Data Safety Sheets", "pdf",
               [("sds_section", "\n".join(words(60) for _ in range(20)),
                 {"section": 1, "page": 1, "end_page": 3})]),
        record("sds_two", "Data Safety Sheets", "pdf",
               [("paragraph", words(200), {"page": 1, "pdf_block": 0})]),
    ]
    slides = [
        record("sld_one", "Lecture_Slides", "pptx",
               [("slide_body", words(30), {"slide": 1}),
                ("slide_body", words(5), {"slide": 2}),
                ("slide_body", words(15), {"slide": 3}),
                ("slide_notes", words(15), {"slide": 3, "kind": "notes"}),
                ("slide_body", words(30), {"slide": 4})]),
        record("sld_two", "Lecture_Slides", "pptx",
               [("slide_body", words(25), {"slide": 1}), ("slide_body", words(25), {"slide": 2})]),
    ]
    return imm, sds, slides


@pytest.fixture
def work(tmp_path, corpus):
    w = tmp_path / "work"
    kb = tmp_path / "kb"
    kb.mkdir()
    _ncit(kb / "Thesaurus.txt")
    rdir = w / "outputs" / "records"
    rdir.mkdir(parents=True)
    imm, sds, slides = corpus_records()
    write_jsonl(rdir / "imm_publication.jsonl", imm)
    write_jsonl(rdir / "data_safety_sheets.jsonl", sds)
    write_jsonl(rdir / "lecture_slides.jsonl", slides)
    (w / "config.yaml").write_text(
        f"data_root: {corpus.as_posix()}\nwork_root: {w.as_posix()}\n"
        f"kb:\n  ncit_thesaurus: {(kb / 'Thesaurus.txt').as_posix()}\n"
        "ner:\n  window_words: 60\n  window_overlap: 10\n  batch_size: 8\n"
        "gold: {}\n",
        encoding="utf-8")
    cfg = load_config(w / "config.yaml")
    N.run_ner(cfg, mode="full", predictor=fake_predict, progress=False)
    return cfg


@pytest.fixture
def sn(work):
    return G.load_ontology(work)


def rec(work, doc_id):
    from pipeline.coverage import load_records_by_id

    return load_records_by_id(work)[doc_id]


# --------------------------------------------------------------------------
# pages
# --------------------------------------------------------------------------


def test_a_document_is_cut_into_pages_of_about_500_words(work):
    s = G.settings_from(work)
    r = rec(work, "imm_long")
    pages = G.pages_of(r, s)
    assert [p.words for p in pages] == [500, 500, 200]
    assert [p.unit for p in pages] == ["chunk 1/3", "chunk 2/3", "chunk 3/3"]
    for a, b in zip(pages, pages[1:]):
        assert a.end <= b.start
    refs_start = min(b.start for b in r.blocks if b.locator.get("section") == "references")
    assert pages[-1].end <= refs_start              # reference lists are left out


def test_pdf_pages_are_named_so_the_original_can_be_found(work):
    [p] = G.pages_of(rec(work, "imm_pdf"), G.settings_from(work))
    assert p.unit == "chunk 1/1 · pdf p. 1-2" and p.words == 320


def test_a_long_section_is_cut_at_line_breaks(work):
    r = rec(work, "sds_long")
    s = G.settings_from(work)
    pages = G.pages_of(r, s)
    assert len(pages) == 2
    assert all(p.words <= s.max_words + s.min_words_document for p in pages)
    for p in pages:
        assert p.start == r.blocks[0].start or r.text[p.start - 1] == "\n"
        assert p.unit.endswith("pdf p. 1-3")


def test_consecutive_slides_make_a_page_of_about_500_words(work):
    r = rec(work, "sld_one")
    [page] = G.pages_of(r, G.settings_from(work))   # 95 words: the whole deck
    assert page.unit == "slides 1-4" and page.words == 95
    assert len(page.blocks) == 5                    # the notes come with their slide
    work.raw["gold"]["target_words"] = 40
    work.raw["gold"]["min_words"] = {"document": 20, "slide": 20}   # a 30-word tail stands alone
    pages = G.pages_of(r, G.settings_from(work))
    assert [p.unit for p in pages] == ["slides 1-3", "slide 4"]   # never a cut slide


def test_a_document_below_the_minimum_has_no_page(work):
    assert G.pages_of(rec(work, "imm_short"), G.settings_from(work)) == []


# --------------------------------------------------------------------------
# the gold set
# --------------------------------------------------------------------------

#: The concept every recognized mention of a type is linked to in the gold set.
IDS = {"microorganism": "C14290", "antibiotic": "C925", "procedure": "NIL"}

FOLDER_CODES = {"IMM_Publication": "imm", "Lecture_Slides": "sld", "Data Safety Sheets": "sds"}


def write_gold_set(cfg, per_folder: int = 2, seed: int = 23) -> list[G.Page]:
    """pages.jsonl and gold_<split>.jsonl: ``per_folder`` chunks per folder,
    one per document, drawn with a fixed seed; the first of each folder a
    development chunk, the rest test chunks. Gold mentions: the recognizer's
    mentions of the three types on the chunk, linked by ``IDS``."""
    from pipeline.coverage import load_records_by_id

    s = G.settings_from(cfg)
    records = sorted(load_records_by_id(cfg).values(), key=lambda r: r.doc_id)
    types = cfg.get("ner", "types")
    ner = {d["doc_id"]: d["mentions"] for d in N.load_ner(cfg)}
    chosen, lines = [], {"dev": [], "test": []}
    for folder, code in FOLDER_CODES.items():
        pool = [p for r in records if r.folder == folder for p in G.pages_of(r, s)]
        order = list(range(len(pool)))
        random.Random(f"{seed}:{folder}").shuffle(order)
        taken: list[G.Page] = []
        for i in order:
            if pool[i].doc_id not in {p.doc_id for p in taken}:
                taken.append(pool[i])
            if len(taken) == per_folder:
                break
        for k, page in enumerate(taken):
            page.split = "dev" if k == 0 else "test"
            page.page_id = f"{page.split}-{code}-{(k if k == 0 else k - 1) + 1:02d}"
            page.language = "unlabelled"
            chosen.append(page)
            found = sorted((a, z, types[label]) for _b, a, z, label, _sc in ner.get(page.doc_id, [])
                           if label in types and page.start <= a and z <= page.end)
            mentions = [{"mention_id": f"m{i:03d}", "start": a, "end": z, "type": t,
                         "concept_id": IDS[t], "broader": False, "source": "prefill"}
                        for i, (a, z, t) in enumerate(found, 1)]
            lines[page.split].append({
                "page_id": page.page_id, "doc_id": page.doc_id, "split": page.split,
                "folder": page.folder, "start": page.start, "end": page.end,
                "language": page.language, "batch": 1, **G.page_concepts_json(mentions),
                "mentions": mentions})
    G.gold_dir(cfg).mkdir(parents=True, exist_ok=True)
    G.pages_path(cfg).write_text("".join(json.dumps(p.to_json()) + "\n" for p in chosen),
                                 encoding="utf-8")
    for split, rows in lines.items():
        (G.gold_dir(cfg) / f"gold_{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return chosen


def test_the_gold_set_is_one_chunk_per_document_split_by_folder(work):
    pages = write_gold_set(work)
    assert sorted(p.page_id for p in pages) == [
        "dev-imm-01", "dev-sds-01", "dev-sld-01", "test-imm-01", "test-sds-01", "test-sld-01"]
    assert [p.to_json() for p in G.read_pages(work)] == [p.to_json() for p in pages]


def test_the_gold_files_hold_no_text(work):
    write_gold_set(work)
    body = G.pages_path(work).read_text(encoding="utf-8")
    body += "".join((G.gold_dir(work) / f"gold_{s}.jsonl").read_text(encoding="utf-8")
                    for s in G.SPLITS)
    assert "aureus" not in body and "vancomycin" not in body and ".src" not in body


def test_a_chunks_concepts_are_counted_once_per_concept_and_nil_apart():
    mentions = [{"type": "antibiotic", "concept_id": "C925"},
                {"type": "antibiotic", "concept_id": "C925"},
                {"type": "procedure", "concept_id": G.NIL}]
    assert G.page_concepts_json(mentions) == {"concepts": {"antibiotic": {"C925": 2}},
                                              "unlinkable": {"procedure": 1}}


def test_a_partial_gold_section_keeps_the_other_defaults(work):
    s = G.settings_from(work)
    assert s.target_words == 500 and s.ontology == "ncit"
