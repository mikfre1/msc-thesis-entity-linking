"""Configuration loading, path resolution and the checks that stop a bad run.

Where the configuration comes from
----------------------------------

In order:

1. an explicit path (``python -m pipeline --config ...``);
2. ``$CORPUS_PIPELINE_CONFIG``;
3. ``config.yaml`` in the current directory.

There is no built-in ``data_root``: a pipeline that guesses where the corpus
is will eventually guess right on the wrong machine. Every other setting has
a default in ``DEFAULTS`` -- the settings of the thesis -- so a config.yaml
needs only the paths and whatever it changes.

The check that matters
----------------------

``work_root`` must lie outside this repository and outside ``data_root``.
Everything the pipeline writes -- converted text included -- goes under
``work_root``: inside the repository it could be committed by accident, and
inside the corpus it would become an input of the next run.
:func:`Config.validate` reports both.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:  # pragma: no cover - environment problem, not logic
    raise SystemExit(
        "pyyaml is not installed. Run: pip install -r requirements.txt"
    ) from exc

#: The repository, i.e. the parent of pipeline/.
REPO_ROOT = Path(__file__).resolve().parent.parent

ENV_VAR = "CORPUS_PIPELINE_CONFIG"

#: Looked for in the current directory when no path is given.
DEFAULT_CONFIG = Path("config.yaml")

#: Folders that carry microbiology text and get converted. Everything else in
#: the corpus is counted by the inventory and never opened.
DEFAULT_FOLDERS_IN_SCOPE = ["IMM_Publication", "Lecture_Slides", "Data Safety Sheets"]

#: Defaults for everything except the paths. A key missing from config.yaml
#: takes its value from here, so an old config file keeps working when a new
#: setting is added -- and the report prints the effective values, not the file.
DEFAULTS: dict[str, Any] = {
    "folders_in_scope": DEFAULT_FOLDERS_IN_SCOPE,
    # The safety data sheets' phrase lists (.docx) and chemical inventories
    # (.xlsx) are converted and counted, but kept out of the corpus: they are
    # reference material about documents rather than documents.
    "include_auxiliary": False,
    "imm": {
        # Reference lists are kept in the text and marked (PDF blocks after the
        # references heading carry locator.after_references, JATS reference
        # lists locator.section "references"); the chunking leaves them out.
        "drop_references": False,
        # Only with drop_references: a references heading is believed only this
        # far into a document, so a dissertation with a bibliography per chapter
        # is not cut at the first one.
        "references_min_fraction": 0.5,
    },
    "slides": {
        # Fraction of slide height within which two shapes count as being on
        # the same line. Two boxes side by side are never at exactly the same
        # top, so a plain (top, left) sort interleaves columns; this is the
        # slack that keeps a column together. 2% of a 7.5in slide is ~0.15in.
        "band_tolerance": 0.02,
        # False: a slide's tables are folded into its slide_body, with rows
        # separated by " || ". True: each table becomes its own `table` block.
        "tables_as_blocks": False,
        # Drop footer/date/slide-number placeholders, and any short shape whose
        # text (digits masked) repeats on at least half the deck's slides.
        # Otherwise a talk's name, speakers and date appear once per slide.
        "drop_footers": True,
    },
    "pdf": {
        # The line-level running header/footer pass for both PDF converters: a
        # line in the two outermost rows, within the outer 8% of the page,
        # recurring on half the pages. Catches footers merged into a larger
        # block, which the block-level pass cannot see.
        "edge_furniture": True,
        # A line with a page-number phrase ("Seite 3 von 9") that recurs,
        # digits masked, on half the pages is removed wherever it sits, with
        # recurring lines on its row.
        "page_number_lines": True,
    },
    "sds": {
        # "ABSCHNITT 1:", "SECTION 1:", or a bare "1." at line start. Anchored
        # at the start of a line because a cross-reference mid-paragraph
        # ("siehe Abschnitt 8") must not open a new section.
        "section_patterns_de": [
            r"^\s*ABSCHNITT\s+(\d{1,2})[.:\s]",
            r"^\s*Abschnitt\s+(\d{1,2})[.:\s]",
        ],
        "section_patterns_en": [
            r"^\s*SECTION\s+(\d{1,2})[.:\s]",
            r"^\s*Section\s+(\d{1,2})[.:\s]",
        ],
        "section_patterns_bare": [
            r"^\s*(\d{1,2})\.\s+\S",
        ],
        # Tried only when everything above found nothing. Each needs eight
        # headings numbered upward from 1 before it is believed.
        #
        # "1 Bezeichnung" -- number, space, capital; optional revision asterisk
        "section_patterns_number_title": [
            r"^\s*\*?\s*(\d{1,2})\s+[A-ZÄÖÜ]",
        ],
        # "1." alone on its line, the title on the next line
        "section_patterns_number_alone": [
            r"^\s*(\d{1,2})\.?\s*$",
        ],
        # the first "n.m" subsection of each section, followed by a capital or
        # by the end of the line; "2.5 mg" does not match
        "section_patterns_subsection": [
            r"^\s*(\d{1,2})\.\d{1,2}\.?(?:\s+[A-ZÄÖÜ]|\s*$)",
        ],
    },
    # Each rule can be switched off on its own; the report counts how often
    # each one fired.
    "normalize": {
        "nfc": True,            # Unicode canonical composition
        "ligatures": True,      # the fi/fl/ffi family, which NFC does not expand
        "soft_hyphen": True,    # soft hyphens and zero-width characters
        "control_chars": True,  # vertical tab (pptx line break) and other controls
        "dehyphenate": True,    # join words split across a line break
        "collapse_ws": True,    # whitespace runs; newlines survive inside tables
    },
    "langid": {
        # Blocks shorter than this are labelled too_short rather than guessed
        # at: a Latin binomial is French to one identifier and Yoruba to the
        # other. Applied at aggregation only; changing it re-labels nothing.
        "min_chars": 50,
        # Two identifiers on purpose: different methods fail differently, so
        # their agreement (Cohen's kappa) is evidence.
        "identifiers": ["lingua", "py3langid"],
        # Each identifier sees at most this much of a block.
        "max_chars": 2000,
        # Blocks this long and up are labelled, so the report can show how the
        # results move between these thresholds from a single pass.
        "sensitivity_floor": 20,
        "sensitivity_thresholds": [20, 30, 40, 50, 75, 100],
    },
    # --mode sample: this many files per format, with this seed.
    "sample": {
        "per_format": 20,
        "seed": 13,
    },
    # --- recognition -----------------------------------------------------------
    "ner": {
        "model": "Ihor/gliner-biomed-large-v1.0",
        # Pinned: an unpinned checkpoint can change under a re-run.
        "revision": "f79771210ab2111a2081ef31620fdb7342f602e9",
        # The label set of the thesis. Labels compete for each span, so this
        # list is part of the method: counts are only comparable within one
        # list.
        "labels": ["microorganism", "bacterium", "fungus", "virus",
                   "antibiotic", "antimicrobial agent", "chemical substance",
                   "gene or protein",
                   "medical procedure", "laboratory procedure", "diagnostic test",
                   "disease", "specimen"],
        # label -> entity type. Labels not listed here are competitors: they
        # absorb spans that would otherwise land on a target label, and are
        # counted but never linked.
        "types": {
            "microorganism": "microorganism", "bacterium": "microorganism",
            "fungus": "microorganism", "virus": "microorganism",
            "antibiotic": "antibiotic", "antimicrobial agent": "antibiotic",
            "medical procedure": "procedure", "laboratory procedure": "procedure",
            "diagnostic test": "procedure",
        },
        # Spans are stored from this score up; higher thresholds are applied
        # afterwards from the stored scores (link.ner_floor).
        "threshold": 0.5,
        # Blocks are cut into windows of this many words, overlapping by
        # window_overlap words so a mention on a boundary is seen whole once.
        "window_words": 250,
        "window_overlap": 50,
        "batch_size": 8,
        "device": "auto",          # auto | cuda | cpu
        # --mode sample: this many documents per folder.
        "sample_docs": 20,
        # Auxiliary records (phrase and stock lists) are run too and reported
        # as their own rows.
        "include_auxiliary": True,
    },
    # --- the ontologies ----------------------------------------------------------
    "kb": {
        # Paths, relative to config.yaml or absolute. Unset: where
        # `python -m pipeline fetch-kb` puts them, under <work_root>/kb.
        "ncbi_names": None,        # .../names.dmp
        "ncbi_nodes": None,        # .../nodes.dmp, from the same taxdump archive
        "snomed_release": None,    # directory containing Terminology/ (or Snapshot/Terminology/)
        "ncit_thesaurus": None,    # .../Thesaurus.txt
    },
    # --- the coverage study --------------------------------------------------
    "coverage": {
        # entity type -> ontologies looked up, each one whole. The entity type
        # comes from the recognizer's label; restricting the ontology as well
        # would count the same choice twice and hide recognition errors as
        # ontology gaps.
        "targets": {
            "microorganism": ["ncbi_taxonomy", "snomed_ct", "ncit"],
            "antibiotic": ["snomed_ct", "ncit"],
            "procedure": ["snomed_ct", "ncit"],
        },
        # What counts as the FITTING kind of concept for each entity type. A
        # match outside it still counts as covered; it is reported as "of
        # another kind", and when a surface has several candidates the fitting
        # ones go first. See ontology.fit_members for the syntax.
        "fit": {
            "microorganism": {"ncbi_taxonomy": "all",
                              "snomed_ct": "hierarchy:410607006",         # Organism
                              "ncit": "branch:C14250"},                   # Organism
            "antibiotic": {"snomed_ct": "disposition:768681000+768684008",
                           # Antibiotic + Antibacterial Agent + Antitubercular
                           # Agent: the NCIt counterpart of the two dispositions
                           "ncit": "branch:C258+C52588+C280"},
            # SNOMED: Procedure + Technique. SNOMED files laboratory methods
            # -- PCR, culture technique, Gram stain technique -- as qualifier
            # values under Technique, not as procedures.
            "procedure": {"snomed_ct": "hierarchy:71388002+272394005",
                          "ncit": "branch:C25218"},                        # Intervention or Procedure
        },
        # exact: the name itself. general: exact + word variants + document
        # abbreviations, the same for every type and ontology. abbrev: general
        # + genus abbreviations, organisms only, built alike for every ontology.
        "methods": ["exact", "general", "abbrev"],
        # Label every NCBI organism match with its region of the tree of life
        # -- bacteria, archaea, viruses, fungi, other eukaryota -- as the kind.
        # Needs nodes.dmp; without it the kind is plain "organism".
        "ncbi_regions": True,
        "thresholds": [0.5, 0.7, 0.9, 0.95],
        # A breakdown cell with fewer mentions than this is shown but marked,
        # never read as a coverage figure.
        "min_cell": 30,
    },
    # --- chunks and the gold set ---------------------------------------------
    "gold": {
        # A chunk is consecutive slides, or about this many words of
        # consecutive text cut at block boundaries -- roughly one printed page.
        "target_words": 500,
        "max_words": 750,
        # Shorter chunks are left out: a title slide or a stub says nothing.
        "min_words": {"document": 150, "slide": 20},
        "exclude_references": True,
        # The linking ontology.
        "ontology": "ncit",
    },
    # --- linking -------------------------------------------------------------
    "link": {
        # GLinker's disambiguation model (its layer L3): scores a mention in its
        # context against each candidate concept's name and definition.
        # Pinned like the recognizer.
        "model": "knowledgator/gliner-linker-large-v1.0",
        "revision": "2196232bad4aa76a06a93226d68d6820d91d0e85",
        # How a candidate concept is shown to the model. Fields: {label} the
        # NCIt display name, {description} its definition, {aliases} its other
        # names, {kind} its semantic type. Empty fields and their separators
        # are dropped, so a concept without a definition is just its name.
        "template": "{label}: {description}",
        # Label text beyond this many tokens is cut (long definitions).
        "label_tokens": 128,
        # Candidates scored per model call. Changes speed, not scores: each
        # candidate is scored on its own. 25 is the most the model saw per
        # call in training.
        "label_batch": 25,
        # Encode each candidate's text once and keep it: the same concepts
        # come up again and again, and the label encoder is most of the time
        # of a call. Same scores; about 4 KB of GPU memory per concept.
        "label_cache": True,
        # Corpus runs: mentions with the same candidates are scored together,
        # this many contexts per call. Speed only.
        "context_batch": 16,
        # The model sees this many words on each side of the mention, within
        # its block.
        "context_words": 60,
        # Candidates per mention, at most (the lookup's order decides which).
        # They come from the dictionary rules on the whole mention and on its
        # pieces, and from the spelled-alike names.
        "max_candidates": 30,
        # Also look up the shorter pieces of a mention: "S. aureus RN4220"
        # offers S. aureus -- the closest broader concept, as the gold set
        # links a strain.
        "subspans": True,
        # Also offer the concepts of the type's region whose names are spelled
        # most alike (character trigrams, Dice >= fuzzy_min): another wording,
        # a Latin plural, a class written as a plural. This many at most; 0 off.
        "fuzzy": 10,
        "fuzzy_min": 0.5,
        # A candidate fits a type when it is in the type's NCIt branch
        # (coverage.fit) or has one of these semantic types -- the table the
        # gold set is annotated by.
        "kinds": {
            "microorganism": ["Bacterium", "Virus", "Fungus", "Eukaryote", "Organism"],
            "antibiotic": ["Antibiotic", "Pharmacologic Substance"],
            "procedure": ["Laboratory Procedure", "Diagnostic Procedure",
                          "Therapeutic or Preventive Procedure",
                          "Molecular Biology Research Technique", "Health Care Activity"],
        },
        # GLinker's chosen candidate is linked when its score reaches this,
        # else NIL. The report shows the whole sweep over `thresholds`.
        "nil_threshold": 0.5,
        # Recognized mentions are linked from this recognizer score on: it
        # drops many of the recognizer's false marks for little recall. The
        # recognizer keeps its spans from ner.threshold, so this can change
        # without recognizing again. Shared by all approaches.
        "ner_floor": 0.6,
        "thresholds": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        "device": "auto",          # auto | cuda | cpu
    },
    # --- linking the whole corpus --------------------------------------------
    "link_corpus": {
        # --mode sample links this many documents per records file.
        "sample_docs": 20,
        # Documents prepared and scored together: the same names across them
        # share model calls. Speed only.
        "docs_per_chunk": 25,
    },
    # --- retrieval over the linked corpus ------------------------------------
    "retrieval": {
        # The question file, both wordings in it (see the README). Relative
        # paths are under work_root.
        "questions": "outputs/questions/questions_final.jsonl",
        # BM25 as Lucene sets it by default.
        "k1": 1.2,
        "b": 0.75,
        # Another chunk counts as relevant when it holds the question's whole
        # evidence -- only for evidence of at least this many words.
        "min_evidence_words": 8,
        # Resamples of the source chunks for the intervals.
        "bootstrap": 1000,
        # The embedding model of conditions G and H: multilingual, and it
        # reads up to 8,192 tokens, so a 500-word chunk is read whole.
        "dense": True,
        "dense_model": "BAAI/bge-m3",
        # Pinned, so development and test read the same model. Its weights are
        # a .bin file: torch 2.6 or newer.
        "dense_revision": "5617a9f61b028005a4858fdac845db406aefb181",
        # Longer inputs are cut (the report counts them). Scientific text runs
        # at about 1.9 tokens per word, so a 500-word chunk has about 1,000.
        "dense_max_tokens": 2048,
        # Texts are encoded shortest first, so the last batches are the long
        # ones; 4 keeps the peak well inside a 16 GB GPU next to the
        # recognizer and GLinker. Speed only.
        "dense_batch": 4,
        "device": "auto",          # auto | cuda | cpu
        # RQ3, variant R: the concepts removed on both sides -- the 17 generic
        # concepts of the thesis, which name an entity type, a role or a
        # purpose rather than a kind of thing. Empty: variant R is not run.
        "rq3_removed": ["C14187", "C14329", "C258", "C459", "C14419", "C179771", "C50922",
                        "C15368", "C49236", "C18020", "C15220", "C25294", "C217436",
                        "C16341", "C60819", "C174330", "C15329"],
    },
    # --- two biomedical encoders for retrieval, conditions S and L -----------
    # A section of its own, not in `retrieval`: the retrieval fingerprint
    # covers that section, so its stored runs stay readable when this changes.
    "encoders": {
        # Each model is a condition beside G (BGE-M3), text only on both
        # sides. Pinned; both ship model.safetensors, the only weights loaded.
        # pooling: "cls" the first token of the last layer, "mean" the mean
        # over the tokens with the attention mask; normalized either way.
        "models": [
            {"key": "S", "name": "SapBERT",
             "model": "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
             "revision": "090663c3ae57bf35ffe4d0d468a2a88d03051a4d", "pooling": "cls"},
            {"key": "L", "name": "BioLORD-2023",
             "model": "FremyCompany/BioLORD-2023",
             "revision": "167aab527b238a50ca65224e6319215d2ff4fc9f", "pooling": "mean"},
        ],
        # Both read at most 512 tokens, special tokens included, while a chunk
        # has about 1,000. A chunk is cut into windows of the rest, consecutive
        # windows sharing `overlap` tokens, and scores its best window (MaxP).
        "max_tokens": 512,
        "overlap": 64,
        # Windows are encoded shortest first. Speed only: not in the
        # fingerprint.
        "batch": 32,
        "device": "auto",          # auto | cuda | cpu
    },
}

#: Path keys every config.yaml must give.
#:
#: ``data_root`` is NOT here: every step after the conversion reads the
#: records under work_root, not the corpus, so a machine that has the records
#: copied to it needs no corpus path. The conversion steps refuse to run
#: without it and say why.
REQUIRED_PATHS = ("work_root",)


class ConfigError(RuntimeError):
    """Configuration is missing, malformed, or points somewhere unusable."""


@dataclass
class Config:
    """Resolved configuration. Paths are absolute; everything else is as given."""

    path: Path
    #: None in a configuration without the corpus; see REQUIRED_PATHS.
    data_root: Path | None
    work_root: Path
    raw: dict[str, Any] = field(default_factory=dict)

    # --- derived work-directory layout ------------------------------------

    @property
    def records_dir(self) -> Path:
        return self.work_root / "outputs" / "records"

    @property
    def stats_dir(self) -> Path:
        return self.work_root / "outputs" / "stats"

    @property
    def manifest_path(self) -> Path:
        return self.work_root / "outputs" / "manifest.csv"

    @property
    def inventory_path(self) -> Path:
        return self.work_root / "outputs" / "inventory.csv"

    @property
    def reports_dir(self) -> Path:
        return self.work_root / "reports"

    # --- settings ---------------------------------------------------------

    def get(self, *keys: str, default: Any = None) -> Any:
        """Read a possibly nested setting, falling back through DEFAULTS.

        ``cfg.get("langid", "min_chars")`` returns the file's value if it has
        one and the default otherwise, so a partial config.yaml is valid rather
        than a source of KeyErrors three stages later.
        """
        node: Any = self.raw
        for k in keys:
            if isinstance(node, dict) and k in node:
                node = node[k]
            else:
                node = None
                break
        if node is not None:
            return node
        node = DEFAULTS
        for k in keys:
            if isinstance(node, dict) and k in node:
                node = node[k]
            else:
                return default
        return node

    @property
    def folders_in_scope(self) -> list[str]:
        return list(self.get("folders_in_scope", default=DEFAULT_FOLDERS_IN_SCOPE))

    @property
    def include_auxiliary(self) -> bool:
        return bool(self.get("include_auxiliary", default=False))

    @property
    def normalize_rules(self) -> dict[str, bool]:
        """Every rule, with config.yaml's values over the defaults. Merged
        rather than replaced, so a config.yaml that lists some rules still
        gets, reports and fingerprints the others."""
        own = self.raw.get("normalize") if isinstance(self.raw, dict) else None
        return {**DEFAULTS["normalize"], **(own if isinstance(own, dict) else {})}

    # --- validation -------------------------------------------------------

    def validate(self, require_data: bool = True) -> list[str]:
        """Return a list of problems. Empty means the configuration is usable.

        Returns rather than raises, so every problem is printed at once.
        """
        problems: list[str] = []

        if require_data and not self.coverage_only and not self.data_root.is_dir():
            problems.append(f"data_root does not exist or is not a directory: {self.data_root}")

        for folder in self.folders_in_scope:
            if require_data and not self.coverage_only and self.data_root.is_dir():
                if not (self.data_root / folder).is_dir():
                    problems.append(
                        f"folders_in_scope lists {folder!r}, which is not a directory "
                        "under data_root (check the on-disk spelling)"
                    )

        problems.extend(self._check_patterns())
        problems.extend(self._check_langid())

        bad = set(self.normalize_rules) - set(DEFAULTS["normalize"])
        if bad:
            problems.append(f"unknown normalize rules in config: {sorted(bad)}")

        # Last, because it creates work_root: a refused configuration must not
        # leave a directory behind.
        problems.extend(self._check_work_root(create=not problems))
        return problems

    def _check_langid(self) -> list[str]:
        """Identifier names are known, and min_chars is not below the floor.

        Blocks shorter than the floor are never labelled, so a min_chars below
        it would silently count them as too short rather than judging them.
        """
        problems: list[str] = []
        names = self.get("langid", "identifiers", default=[]) or []
        unknown = [n for n in names if n not in ("lingua", "py3langid")]
        if unknown:
            problems.append(f"langid.identifiers has unknown names: {unknown}")
        try:
            floor = int(self.get("langid", "sensitivity_floor", default=20))
            min_chars = int(self.get("langid", "min_chars", default=50))
        except (TypeError, ValueError):
            return problems + ["langid.min_chars and sensitivity_floor must be integers"]
        if min_chars < floor:
            problems.append(
                f"langid.min_chars ({min_chars}) is below langid.sensitivity_floor "
                f"({floor}); blocks under the floor are never labelled")
        return problems

    def _check_patterns(self) -> list[str]:
        """Every SDS heading pattern must compile and capture the section number.

        An invalid pattern would otherwise raise inside the converter and turn
        every safety data sheet into an error record with the same stem.
        """
        import re

        problems: list[str] = []
        for key in ("section_patterns_de", "section_patterns_en",
                    "section_patterns_bare", "section_patterns_number_title",
                    "section_patterns_number_alone",
                    "section_patterns_subsection"):
            patterns = self.get("sds", key, default=[]) or []
            if not isinstance(patterns, list):
                problems.append(f"sds.{key} must be a list of patterns")
                continue
            for i, pattern in enumerate(patterns):
                try:
                    compiled = re.compile(str(pattern))
                except re.error as exc:
                    problems.append(f"sds.{key}[{i}] is not a valid regex: {exc.msg}")
                    continue
                if compiled.groups < 1:
                    problems.append(
                        f"sds.{key}[{i}] has no capture group for the section number")
        return problems

    def _check_work_root(self, create: bool = True) -> list[str]:
        problems: list[str] = []
        if is_within(self.work_root, REPO_ROOT):
            problems.append(
                "work_root is inside the code repository. Its outputs hold "
                f"document text and could be committed. Move it outside {REPO_ROOT}."
            )

        if (not self.coverage_only and self.data_root.is_dir()
                and is_within(self.work_root, self.data_root)):
            problems.append(
                "work_root is inside data_root. Outputs would be written into the "
                "corpus and picked up as inputs by the next run."
            )
        if problems or not create:
            return problems
        try:
            self.work_root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return [f"work_root cannot be created: {type(exc).__name__}"]
        if not os.access(self.work_root, os.W_OK):
            problems.append(f"work_root is not writable: {self.work_root}")
        return problems

    @property
    def coverage_only(self) -> bool:
        """No ``data_root``: this machine has the records but not the corpus."""
        return self.data_root is None

    def require_data_root(self, stage: str) -> Path:
        """The corpus, or a clear refusal. The conversion steps call this."""
        if self.data_root is None:
            raise ConfigError(
                f"{stage} needs the corpus, and {self.path} sets no data_root. "
                "Add data_root to config.yaml.")
        return self.data_root

    def resolve(self, value: str | Path | None) -> Path | None:
        """A path from config, relative to config.yaml as everywhere else."""
        if value in (None, ""):
            return None
        p = Path(str(value)).expanduser()
        return p.resolve() if p.is_absolute() else (self.path.parent / p).resolve()

    #: Where `python -m pipeline fetch-kb` puts each ontology, relative to
    #: work_root. A config.yaml that says nothing about `kb:` finds them.
    KB_DEFAULTS = {"ncbi_names": "kb/ncbi/names.dmp", "ncbi_nodes": "kb/ncbi/nodes.dmp",
                   "snomed_release": "kb/snomed", "ncit_thesaurus": "kb/ncit/Thesaurus.txt"}

    def kb_path(self, key: str) -> Path | None:
        configured = self.get("kb", key)
        if configured:
            return self.resolve(configured)
        default = self.KB_DEFAULTS.get(key)
        if not default:
            return None
        return self.work_root / default

    def kb_present(self, key: str) -> bool:
        """Whether an ontology is on disk. An empty directory, as a failed
        download leaves behind, does not count."""
        path = self.kb_path(key)
        return path is not None and (path.is_file() or (path.is_dir() and any(path.iterdir())))

    def coverage_problems(self) -> list[str]:
        """What stops the coverage step before it starts: every ontology a
        target names must have its file on disk."""
        from .ontology import LEGACY_TARGETS, legacy_hint

        need = {"ncbi_taxonomy": "ncbi_names", "snomed_ct": "snomed_release",
                "ncit": "ncit_thesaurus"}
        problems = []
        types = set(self.get("ner", "types").values())
        fit = self.get("coverage", "fit") or {}
        for etype, onts in self.get("coverage", "targets").items():
            if etype not in types:
                problems.append(f"coverage.targets names {etype!r}, which no ner.types label maps to")
            for ont in onts:
                if ont in LEGACY_TARGETS:
                    problems.append(legacy_hint(ont))
                    continue
                if ont not in (fit.get(etype) or {}):
                    problems.append(f"coverage.fit has no entry for {etype} / {ont}: say "
                                    "which concepts fit, or 'all'")
                if ont not in need:
                    problems.append(f"unknown ontology {ont!r}; known: {sorted(need)}")
                    continue
                path = self.kb_path(need[ont])
                if path is None:
                    problems.append(f"kb.{need[ont]} is not set (needed for {ont})")
                elif not self.kb_present(need[ont]):
                    how = ("python -m pipeline fetch-kb --kb snomed --api-key ..."
                           if need[ont] == "snomed_release" else
                           f"python -m pipeline fetch-kb --kb {ont.split('_')[0]}")
                    problems.append(f"{ont}: nothing at {path}\n"
                                    f"    download it with:  {how}")
        for m in self.get("coverage", "methods"):
            if m not in ("exact", "general", "abbrev"):
                problems.append(f"unknown coverage method {m!r}; known: exact, general, abbrev")
        unknown = set(self.get("ner", "types")) - set(self.get("ner", "labels"))
        if unknown:
            problems.append(f"ner.types maps labels that are not in ner.labels: {sorted(unknown)}")
        return problems

    def ensure_dirs(self) -> None:
        """Create the work-directory tree. Idempotent."""
        for d in (self.records_dir, self.stats_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)


def is_within(child: Path, parent: Path) -> bool:
    """True if ``child`` is ``parent`` or sits underneath it.

    Not ``str(child).startswith(str(parent))``: "pipeline_work" starts with
    "pipeline", so the naive form reports a sibling directory as inside.
    ``resolve()`` on both, so a symlinked or ``..``-laden work_root cannot
    sneak inside and pass the check either.
    """
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def find_config(explicit: str | Path | None = None) -> Path:
    """Locate config.yaml. Raises ConfigError naming every place it looked."""
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise ConfigError(f"config file not found: {p}")
        return p.resolve()

    env = os.environ.get(ENV_VAR)
    if env:
        p = Path(env).expanduser()
        if not p.is_file():
            raise ConfigError(f"{ENV_VAR} points at a file that does not exist: {p}")
        return p.resolve()

    fallback = DEFAULT_CONFIG.resolve()
    if fallback.is_file():
        return fallback

    raise ConfigError(
        "No configuration found. Looked at:\n"
        f"  1. --config                           (none given)\n"
        f"  2. ${ENV_VAR}                         ({env or 'unset'})\n"
        f"  3. {fallback}\n"
        "Copy config.example.yaml to config.yaml and fill in data_root and work_root."
    )


def load_config(explicit: str | Path | None = None) -> Config:
    """Load and resolve, without validating. Call ``.validate()`` after."""
    path = find_config(explicit)
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if not isinstance(raw, dict):
        raise ConfigError(f"{path} does not contain a YAML mapping")

    missing = [k for k in REQUIRED_PATHS if not raw.get(k)]
    if missing:
        raise ConfigError(
            f"{path} is missing required key(s): {', '.join(missing)}. "
            "See config.example.yaml."
        )

    base = path.parent

    def _resolve(value: str) -> Path:
        # Relative paths resolve against the config file, not the working
        # directory, so one config file works wherever the command is run.
        p = Path(str(value)).expanduser()
        return p.resolve() if p.is_absolute() else (base / p).resolve()

    return Config(
        path=path,
        data_root=_resolve(raw["data_root"]) if raw.get("data_root") else None,
        work_root=_resolve(raw["work_root"]),
        raw=raw,
    )
