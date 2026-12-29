"""Build the example: a small invented corpus and, once it is converted, its
gold set.

    python example/make_example.py corpus example/work/corpus
    python example/make_example.py gold --config example/config.yaml

``corpus`` writes the documents of ``example/texts.txt`` as the pipeline
expects to find them: publications as JATS XML (one as a PDF), lecture slides
as PPTX decks, safety data sheets as PDFs. ``gold`` runs after the conversion
(``python -m pipeline convert``): it cuts every gold document into chunks as
the pipeline does, finds the marked mentions in the converted text and writes
``outputs/gold/pages.jsonl`` and ``gold_dev.jsonl`` / ``gold_test.jsonl`` in
the format the linking and retrieval steps read (see the README).

Every text is invented; nothing here comes from a real document.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXTS = HERE / "texts.txt"

TYPES = {"m": "microorganism", "a": "antibiotic", "p": "procedure"}
FOLDER_CODES = {"IMM_Publication": "imm", "Lecture_Slides": "sld", "Data Safety Sheets": "sds"}
#: The one publication written as a PDF, to exercise that converter as well.
PDF_PUBLICATIONS = {"pub-19"}

_MARK = re.compile(r"\[([^\[\]|]+)\|([map])\|(C\d+|NIL)(?:\|([^\[\]|]*))?\]")


@dataclass
class Mention:
    surface: str
    type: str
    concept: str
    broader: bool


@dataclass
class Document:
    name: str
    folder: str
    split: str
    #: paragraphs with the marks removed
    paragraphs: list[str] = field(default_factory=list)
    mentions: list[Mention] = field(default_factory=list)


def read_texts(path: Path = TEXTS) -> list[Document]:
    docs: list[Document] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith("@ "):
            name, folder, split = (x.strip() for x in line[2:].split("|"))
            if folder not in FOLDER_CODES or split not in ("dev", "test", "-"):
                raise ValueError(f"line {n}: bad header {line!r}")
            docs.append(Document(name, folder, split))
            continue
        doc = docs[-1]
        for m in _MARK.finditer(line):
            doc.mentions.append(Mention(m.group(1), TYPES[m.group(2)], m.group(3),
                                        (m.group(4) or "").strip() == "broader"))
        doc.paragraphs.append(_MARK.sub(lambda m: m.group(1), line))
    return docs


# --------------------------------------------------------------------------
# corpus
# --------------------------------------------------------------------------

JATS = """<?xml version="1.0" encoding="UTF-8"?>
<article article-type="research-article">
  <front><article-meta><title-group>
    <article-title>Example publication {name}</article-title>
  </title-group></article-meta></front>
  <body>
    <sec><title>Text</title>
{paragraphs}
    </sec>
  </body>
</article>
"""


def write_xml(doc: Document, path: Path) -> None:
    paras = "\n".join(f"      <p>{html.escape(p, quote=False)}</p>" for p in doc.paragraphs)
    path.write_text(JATS.format(name=doc.name, paragraphs=paras), encoding="utf-8")


def write_pdf(paragraphs: list[str], path: Path, size: float = 10) -> None:
    """One paragraph per text box, top to bottom, as many pages as needed."""
    import pymupdf

    pdf = pymupdf.open()
    page, y = None, 0.0
    for para in paragraphs:
        height = 14 * (len(para) // 85 + 2)
        if page is None or y + height > 780:
            page, y = pdf.new_page(width=595, height=842), 60.0
        page.insert_textbox(pymupdf.Rect(60, y, 535, y + height), para, fontsize=size)
        y += height + 12
    pdf.set_metadata({})
    pdf.save(str(path), garbage=4, deflate=True, no_new_id=True)


def write_pptx(doc: Document, path: Path) -> None:
    """One slide per paragraph; "||" starts a new line on the slide."""
    from pptx import Presentation
    from pptx.util import Inches, Pt

    prs = Presentation()
    for para in doc.paragraphs:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        box = slide.shapes.add_textbox(Inches(0.5), Inches(0.5), Inches(9), Inches(6))
        frame = box.text_frame
        frame.word_wrap = True
        for i, line in enumerate(x.strip() for x in para.split("||")):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.text = line
            p.runs[0].font.size = Pt(28 if i == 0 else 18)
    prs.save(str(path))


def write_corpus(out: Path, docs: list[Document]) -> list[Path]:
    written = []
    for doc in docs:
        if doc.folder == "IMM_Publication":
            sub = "pdf" if doc.name in PDF_PUBLICATIONS else "xml"
            path = out / doc.folder / sub / f"{doc.name}.{sub}"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_pdf(doc.paragraphs, path) if sub == "pdf" else write_xml(doc, path)
        elif doc.folder == "Lecture_Slides":
            path = out / doc.folder / f"{doc.name}.pptx"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_pptx(doc, path)
        else:
            path = out / doc.folder / f"{doc.name}.pdf"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_pdf(doc.paragraphs, path, size=9)
        written.append(path)
    return written


# --------------------------------------------------------------------------
# gold set
# --------------------------------------------------------------------------


def _find(text: str, surface: str, start: int) -> tuple[int, int]:
    """The next occurrence of a surface from ``start``, allowing any run of
    whitespace where the surface has one (a line break in a PDF)."""
    pattern = r"\s+".join(re.escape(w) for w in surface.split())
    m = re.compile(pattern).search(text, start)
    if m is None:
        raise ValueError(f"{surface!r} not found in the converted text after offset {start}")
    return m.start(), m.end()


def write_gold(cfg, docs: list[Document]) -> list[Path]:
    from pipeline import gold as G
    from pipeline.coverage import load_block_languages, load_records_by_id

    records = {Path(r.rel_path).stem: r for r in load_records_by_id(cfg).values()}
    languages = load_block_languages(cfg)
    s = G.settings_from(cfg)
    pages: list = []
    lines: dict[str, list[dict]] = {"dev": [], "test": []}
    numbers: dict[tuple[str, str], int] = {}
    for doc in docs:
        if doc.split == "-":
            continue
        rec = records.get(doc.name)
        if rec is None:
            raise ValueError(f"no converted record for {doc.name}: run the convert step first")
        found, at = [], 0
        for m in doc.mentions:
            a, z = _find(rec.text, m.surface, at)
            found.append((a, z, m))
            at = z
        for page in G.pages_of(rec, s):
            key = (doc.split, FOLDER_CODES[doc.folder])
            numbers[key] = numbers.get(key, 0) + 1
            page.page_id = f"{doc.split}-{key[1]}-{numbers[key]:02d}"
            page.split = doc.split
            page.language = G.page_language(page, rec, languages.get(rec.doc_id, {}))
            pages.append(page)
            on_page = [(a, z, m) for a, z, m in found if page.start <= a and z <= page.end]
            mentions = [{"mention_id": f"m{i:03d}", "start": a, "end": z, "type": m.type,
                         "concept_id": m.concept, "broader": m.broader, "source": "added"}
                        for i, (a, z, m) in enumerate(on_page, 1)]
            lines[doc.split].append({
                "page_id": page.page_id, "doc_id": rec.doc_id, "split": page.split,
                "folder": page.folder, "start": page.start, "end": page.end,
                "language": page.language, "batch": page.batch,
                **G.page_concepts_json(mentions), "mentions": mentions})
        outside = [m.surface for a, z, m in found
                   if not any(p.doc_id == rec.doc_id and p.start <= a and z <= p.end for p in pages)]
        if outside:
            print(f"  {doc.name}: {len(outside)} marked mention(s) outside every chunk", file=sys.stderr)
    out = G.gold_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    written = [G.pages_path(cfg)]
    with open(G.pages_path(cfg), "w", encoding="utf-8", newline="\n") as fh:
        for p in pages:
            fh.write(json.dumps(p.to_json()) + "\n")
    for split, rows in lines.items():
        path = out / f"gold_{split}.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python example/make_example.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("corpus", help="write the invented documents")
    p.add_argument("out", type=Path)
    p = sub.add_parser("gold", help="write the gold set, after the convert step")
    p.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    docs = read_texts()
    if args.cmd == "corpus":
        for path in write_corpus(args.out, docs):
            print("wrote", path)
        return 0
    sys.path.insert(0, str(HERE.parent))
    from pipeline.config import load_config

    for path in write_gold(load_config(args.config), docs):
        print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
