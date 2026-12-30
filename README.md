# Entity Linking for Microbiology Text

Code for the MSc thesis *Entity Linking for Microbiology Text* (University of
Zurich, 2026). It reads an institute's research publications, lecture slides
and safety data sheets, in English and German, finds every mention of a
**microorganism**, an **antibiotic** or a **procedure**, links it to a concept
of the **NCI Thesaurus** (NCIt), and measures whether the linked concepts help
a retrieval system find the right passage.

The thesis asks three questions:

- **RQ1**: how accurately are the mentions linked?
- **RQ2**: does linking improve retrieval?
- **RQ3**: how should the linked concepts be represented in the index?

## What the pipeline does

Documents are converted to plain text with typed blocks, cleaned, labelled by
language and cut into chunks of about 500 words. GLiNER-BioMed recognizes the
mentions of the three types. A rule-based NCIt lookup proposes candidate
concepts, GLinker's bi-encoder scores them, and fixed rules choose one concept
or NIL. Varying the candidate search and the choice gives the **eight
approaches** compared for RQ1:

| approach | candidates | choice |
|---|---|---|
| simple dictionary (the baseline) | exact NCIt names | the lookup's order |
| simple GLinker | exact NCIt names | GLinker's model |
| simple SapBERT, simple BioLORD | all names of the fitting concepts | the nearest by the encoder's cosine similarity, NIL below 0.9 |
| enhanced dictionary | all rules and the cascade | the lookup's order |
| enhanced GLinker | all rules and the cascade | GLinker's model |
| enhanced GLinker + SapBERT, enhanced GLinker + BioLORD | the same, and the encoder's ten nearest concepts where the cascade finds none | GLinker's model |

The linked corpus is then searched with BM25, with and without the concepts of
each approach, and with the embedding models BGE-M3, SapBERT and BioLORD
(RQ2), and the representation of enhanced GLinker's concepts is varied one
property at a time (RQ3). `pipeline/link.py`, `pipeline/retrieval.py` and
`pipeline/representation.py` describe each part in detail at the top of the
file.

## What is not in this repository

- **The corpus.** The documents stay on the institute's storage; nothing here
  contains their text. Every output and report the pipeline writes holds ids,
  offsets, counts and NCIt codes, except the converted records, which hold
  the text and stay in the work directory.
- **The gold set and the question set.** Both were made by hand from the
  corpus. The pipeline reads them in the formats described below.
- **The ontologies and the models.** NCIt is downloaded by the `fetch-kb`
  step; the models come from the Hugging Face Hub at fixed revisions. NCBI
  Taxonomy is public; SNOMED CT needs a UMLS licence. Both are only used by
  the coverage study.

## Setup

Python 3.12 or 3.13. Install torch first. With an NVIDIA GPU on Linux or
Windows, take the build that matches it (the thesis ran torch 2.6.0 with CUDA
12.4 on a 16 GB GPU):

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

On a Mac with Apple silicon, or without a GPU:

```bash
pip install torch==2.6.0
```

Then the rest:

```bash
pip install -r requirements.txt
```

```bash
pip install -e .
```

The tests run without a GPU, a model or the corpus, on a synthetic corpus in
`tests/fixtures/` and a miniature NCIt. Two of them need GLinker's model and are
skipped until it has been downloaded:

```bash
python -m pytest tests
```

## Try it on the example

`example/` holds an invented corpus: 30 short documents in the style of the
three folders (24 publications, 3 slide decks, 3 safety data sheets), 25 of
them with gold mentions, and 10 questions. Every text was written for this
repository. The script builds the corpus files and runs every step:

```bash
bash example/run_example.sh ~/entity-linking-example
```

It downloads NCIt and the five models (about 10 GB) on the first run. On a CPU
it takes about an hour, most of it encoding NCIt's names for SapBERT and
BioLORD. The reports land in `~/entity-linking-example/reports/`. The numbers
describe the invented texts only; they are not the thesis results. The one
setting the example changes is the shortest chunk kept, 20 words instead of
150, because the invented documents are short.

## The NCIt release

The thesis used the NCIt build that was current on 20 September 2026 (213,083
concepts; sha256 of the archive `621eaf229a1351ad...`). NCI's archive does not
hold that build, so `fetch-kb` downloads release **26.08e**, the nearest
archived one that has every concept of it. It has 441 concepts more, and some
names and definitions differ, so single links can differ from those of the
thesis. `--ncit-release` takes another release, or `latest`; to use a
`Thesaurus.txt` already on disk, set `kb.ncit_thesaurus` in the configuration.
The release is recorded in `kb_version.json` beside the file and printed in the
`coverage` report.

## Running it on the corpus

Copy `config.example.yaml` to `config.yaml` and set `data_root` (the folder
that holds the corpus folders) and `work_root` (where everything is written,
outside this repository). Every other setting defaults to the value the thesis
used (`pipeline/config.py`). Then run the steps in order:

```bash
python -m pipeline --config config.yaml <step> [options]
```

| step | what it does | in the thesis |
|---|---|---|
| `convert` | inventory of the folders, then every document in scope to text with typed blocks | Data: the data set |
| `language` | two language identifiers for every block | Data: the data set |
| `stats` | the tables of the data chapter (`outputs/stats/`) | Data |
| `fetch-kb` | downloads NCIt 26.08e (`--kb ncbi snomed` for the coverage study) | |
| `ner` | GLiNER-BioMed over every record | Methods: entity recognition |
| `coverage` | how many mentions NCBI Taxonomy, SNOMED CT and NCIt can name | Data: ontologies |
| `link --split dev`, then `--split test --final` | the four approaches without an encoder on the gold chunks | Results: RQ1 |
| `link-encoders --splits dev test --final` | the four approaches with SapBERT or BioLORD | Results: RQ1 |
| `link-corpus` | every chunk of the corpus linked by the four approaches | Results: the whole corpus |
| `corpus-encoders` | the four encoder approaches on the whole corpus | Results: the whole corpus |
| `explore` | what the gold chunks and the linked corpus hold | Data: gold data; Results |
| `retrieval --split dev`, then `--split test --final` | conditions A to H: BM25 with each approach's concepts, BGE-M3 | Results: RQ2 |
| `retrieval-encoders` (dev, then test with `--final`) | conditions S and L: SapBERT and BioLORD as retrievers | Results: RQ2 |
| `representation` (dev, then test with `--final`) | the RQ3 variants of condition E | Results: RQ3 |

Before the `link` step, put the gold files in `<work_root>/outputs/gold/`;
before `retrieval`, set `retrieval.questions` to the question file.

Every step prints a report and saves it in `<work_root>/reports/`, and most
steps resume where they stopped. `--mode sample` runs `convert`, `ner` and
`link-corpus` on a few documents per folder, to check a setup first.

Recognition and the corpus run take hours on a GPU; `link-corpus` and `ner`
can be stopped and started again without losing work.

**The test split is run once.** `link`, `link-encoders`, `retrieval`,
`retrieval-encoders` and `representation` refuse the test split without
`--final`, and all but `link` refuse a second test run in the same work
directory, so that no setting is ever tuned on the test chunks. One setting was
added after the first test run: the NIL threshold of simple SapBERT and simple
BioLORD, chosen on the development chunks and applied to the stored test answers.
The `link-encoders` report gives both, as the thesis does. `link` would run
again and overwrite its stored test run, so run it on the test split only once.
`--read-back` prints the report of a
stored run again without running anything. The `link` step also refuses a
final run whose linking settings differ from those of the thesis
(`link.FROZEN`).

## The gold set

`<work_root>/outputs/gold/pages.jsonl` lists the gold chunks, one per line
(`gold.Page`: `doc_id`, `folder`, `format`, `start`, `end`, `blocks`, `unit`,
`words`, `page_id`, `split`, `language`, `batch`). The code calls a chunk a
*page*. `gold_dev.jsonl` and `gold_test.jsonl` hold the gold mentions, one
chunk per line:

```json
{"page_id": "test-imm-01", "doc_id": "imm_1a2b3c4d", "split": "test",
 "folder": "IMM_Publication", "start": 0, "end": 2950, "language": "en", "batch": 1,
 "concepts": {"antibiotic": {"C1160": 2}}, "unlinkable": {},
 "mentions": [{"mention_id": "m001", "start": 120, "end": 129, "type": "antibiotic",
               "concept_id": "C1160", "broader": false, "source": "added"}]}
```

Offsets are into the converted record's text; `concept_id` is an NCIt code or
`NIL`; `concepts` and `unlinkable` are the counts of the mentions.
A chunk's `start` and `end` must be those the pipeline cuts (`gold.pages_of`),
so that the gold chunks are also chunks of the corpus run.
`example/make_example.py gold` shows how the files are written.

## The question set

One question per line (`retrieval.read_questions`):

```json
{"id": "q-01", "chunk": "test-imm-01", "split": "test",
 "question_en": "Which method was used to test the K. pneumoniae isolates for meropenem resistance?",
 "question_w2": "Which method was used to test the Klebsiella pneumoniae isolates for meropenem resistance?",
 "concepts": [{"type": "antibiotic", "concept": "C1160", "name": "Meropenem", "surface": "meropenem"}],
 "evidence": "The isolates were tested for resistance to meropenem"}
```

`chunk` is the gold chunk the question was written from, `question_w2` the
second wording (the entity names swapped between standard name and short
form), `concepts` the gold concepts the question names, and `evidence` the
words of the chunk that answer it (spans separated by ` | `, ` ... ` skipping
text). Any other chunk that holds the whole evidence also counts as relevant.

## The code

```
pipeline/
  __main__.py          the steps above
  config.py            settings and their defaults (the thesis values)
  inventory.py, run.py, converters/, normalize.py, schema.py, ids.py
                       conversion: documents -> records with typed blocks
  langid.py, stats.py, imm_manifest.py
                       languages and the data chapter's numbers
  ner.py               recognition (GLiNER-BioMed)
  ontology.py, fetchkb.py, coverage.py
                       NCIt, SNOMED CT and NCBI Taxonomy; the coverage study
  gold.py              chunks, the gold files, the linking ontology
  link.py              candidates, GLinker's scores, the four approaches, RQ1
  link_encoders.py     SapBERT and BioLORD in the linking
  link_corpus.py       the corpus run
  explore.py           counts of the gold chunks and the linked corpus
  retrieval.py         BM25, BGE-M3, the question linker, RQ2
  encoders.py          SapBERT and BioLORD as retrievers
  representation.py    the RQ3 variants
  report.py            the report block every step writes
tests/                 the test suite and its synthetic corpus
example/               the invented example and its runner
```

## Licences of what the code uses

PyMuPDF is AGPL-3.0. NCIt and NCBI Taxonomy are freely available; SNOMED CT is licensed
(UMLS) and must not be redistributed. The models are used as published on the
Hugging Face Hub, under their own licences.
