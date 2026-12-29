"""Ontology indexes: SNOMED CT, the NCI Thesaurus and NCBI Taxonomy.

NCIt is the linking ontology. SNOMED CT and NCBI Taxonomy are loadable as
well, because the coverage study compares all three.

Every ontology reduces to one shape, ``TermIndex``: normalized term -> concept
ids, a preferred name per concept, and a release identifier. The lookups in
``coverage.py`` only ever talk to that shape.

Two lookup methods sit on top of it (``coverage.py``):

* **exact** -- ``TermIndex.lookup``: the normalized surface is a name in the
  index. Can the ontology *name* this string, with no help?
* **general** -- exact, then word variants (plurals, hyphens, generic tails)
  and abbreviations the same document defines. The same for every entity
  type and every ontology.
* **abbrev** -- general, then genus abbreviations ("S. aureus"). Organisms
  only, built the same way from each ontology's own names.
"""

from __future__ import annotations

import json
import re
from array import array
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

# --- concept ids, verified against SnomedCT_InternationalRF2 20260801 -------
IS_A = "116680003"
PROCEDURE_ROOT = "71388002"
SUBSTANCE_ROOT = "105590001"
ORGANISM_ROOT = "410607006"
#: Technique (qualifier value). SNOMED files laboratory methods here, not under
#: Procedure: "polymerase chain reaction technique", "culture technique",
#: "Gram stain technique".
TECHNIQUE_ROOT = "272394005"
HAS_DISPOSITION = "726542003"
ANTIBACTERIAL_DISPOSITION = "768681000"
ANTIMYCOBACTERIAL_DISPOSITION = "768684008"

# The default antibiotic restriction. Antibacterial alone (592 substances)
# misses the antituberculars -- rifampicin, isoniazid, ethambutol, streptomycin
# are all Substances but carry only the Antimycobacterial disposition (40 more).
# On the real IMM_Publication sample the union lifts coverage 25.7% -> 30.8%.
ANTIBIOTIC_DISPOSITIONS = (ANTIBACTERIAL_DISPOSITION, ANTIMYCOBACTERIAL_DISPOSITION)

FSN = "900000000000003001"       # fully specified name
SYNONYM = "900000000000013009"

# Asserted on load. A release where these ids meant something else would
# silently restrict to the wrong subtree, and every concept id downstream would
# be wrong in a way nothing else catches.
_EXPECTED_FSN = {
    PROCEDURE_ROOT: "Procedure (procedure)",
    SUBSTANCE_ROOT: "Substance (substance)",
    IS_A: "Is a (attribute)",
}


class SnomedHierarchyError(RuntimeError):
    """The release does not match the concept ids this module assumes."""


def kb_normalize(text: str) -> str:
    """Casefold, collapse whitespace, drop wrapper punctuation.

    Applied identically to ontology terms and to mention surfaces, so the two
    sides always agree. Deliberately minimal: it must not merge things that are
    genuinely distinct.
    """
    text = text.replace("[", "").replace("]", "")
    text = " ".join(text.split()).casefold()
    return text.strip(" \t,;:()\"'").rstrip(".")


class TermIndex:
    """Normalized term -> concept ids.

    The shared shape of every ontology here: a term index, a preferred name
    per concept, and a release identifier. ``lookup`` is a raw exact match on
    the normalized term -- no abbreviation expansion, no disambiguation, no
    fuzzy fallback. Everything cleverer is built on top, in ``coverage.py``
    (the rule-based lookup) or in the linker.
    """

    def __init__(self, by_name, preferred, version, restriction, n_names,
                 restriction_id=None, restriction_resolved_name=None, canonical=None):
        self.by_name = by_name
        self.preferred = preferred
        # concept id -> the NORMALIZED form of the term this KB indexed as that
        # concept's canonical name. Not derivable from `preferred`: SNOMED keeps
        # the semantic tag there for display ("Biopsy (procedure)") while
        # indexing the bare term, so normalizing `preferred` would report every
        # SNOMED surface as non-canonical. Populated by each loader with exactly
        # what it put in the index.
        self.canonical = canonical or {}
        self.version = version
        self.restriction = restriction
        self.n_names = n_names
        # What the restriction resolved to, recorded so the manifest can show
        # that `root_name: antibacterial agent` meant CHEBI:33282 on this release.
        self.restriction_id = restriction_id
        self.restriction_resolved_name = restriction_resolved_name

    def lookup(self, surface: str) -> list[str]:
        """Exact match on the normalized surface. Deterministic order."""
        return list(self.by_name.get(kb_normalize(surface), ()))

    def preferred_name(self, concept_id: str) -> Optional[str]:
        return self.preferred.get(concept_id)

    def kind(self, concept_id: str) -> str:
        """What sort of thing the concept is, in the ontology's own vocabulary. Each ontology overrides it; this default says nothing."""
        return "concept"

    def definition(self, concept_id: str) -> str:
        """The concept's written definition, or "" -- only NCIt carries them
        for most concepts."""
        return ""

    def canonical_key(self, concept_id: str) -> Optional[str]:
        """The concept's canonical term, normalized, as it sits in the index.

        Falls back to normalizing the display name, which is right for every KB
        whose display name is the indexed one.
        """
        if concept_id in self.canonical:
            return self.canonical[concept_id]
        name = self.preferred.get(concept_id)
        return kb_normalize(name) if name else None

    def summary(self) -> dict:
        return {
            "restriction": self.restriction,
            "restriction_id": self.restriction_id,
            "restriction_resolved_name": self.restriction_resolved_name,
            "version": self.version,
            "concepts": len(self.preferred),
            "names": self.n_names,
            "lookup_keys": len(self.by_name),
        }


class SnomedKB(TermIndex):
    """SNOMED CT: the whole terminology (the coverage target), or one
    hierarchy or disposition.

    ``lookup``, ``preferred_name`` and ``summary`` moved to ``TermIndex`` when
    the other four ontologies arrived. The implementations are identical and no
    previously reported SNOMED number changes.
    """

    def kind(self, concept_id: str) -> str:
        """The semantic tag of the FSN: ``procedure``, ``observable entity``..."""
        m = _SEMANTIC_TAG.search(self.preferred.get(concept_id) or "")
        return m.group(1) if m else "(no tag)"

    # -- construction -----------------------------------------------------

    @classmethod
    def from_hierarchy(
        cls,
        release_dir: str | Path,
        root: str = PROCEDURE_ROOT,
        include_synonyms: bool = True,
    ) -> "SnomedKB":
        """Concepts under ``root``, by transitive closure of active Is-a edges.

        Snapshot is used rather than Full: Full carries every historical version
        of every component, so indexing it would treat retired terms as current.
        """
        snapshot = _snapshot(Path(release_dir))
        allowed = _descendants(_isa_children(_f(snapshot, "sct2_Relationship_Snapshot")), root)
        allowed &= _active_concepts(_f(snapshot, "sct2_Concept_Snapshot"))
        if not allowed:
            raise SnomedHierarchyError(
                f"no active descendants of {root}. Note that some obvious roots are "
                "retired in current releases -- 41000005 |Antibiotic (substance)| among "
                "them. For antibiotics use from_disposition() instead."
            )
        return cls._index(
            release_dir,
            snapshot,
            allowed,
            include_synonyms,
            _EXPECTED_FSN.get(root, root),
            restriction_id=root,
        )

    @classmethod
    def from_all(cls, release_dir: str | Path, include_synonyms: bool = True) -> "SnomedKB":
        """Every active concept, unrestricted: the coverage target.

        What used to be the restriction -- Procedure, the antibiotic
        dispositions -- is now only used to say whether a match *fits* the
        entity type; see :func:`fit_members`.
        """
        snapshot = _snapshot(Path(release_dir))
        allowed = _active_concepts(_f(snapshot, "sct2_Concept_Snapshot"))
        return cls._index(release_dir, snapshot, allowed, include_synonyms,
                          "whole terminology", restriction_id=None)

    @classmethod
    def from_disposition(
        cls,
        release_dir: str | Path,
        disposition: "str | tuple[str, ...]" = ANTIBIOTIC_DISPOSITIONS,
        include_synonyms: bool = True,
    ) -> "SnomedKB":
        """Substances carrying any of the given dispositions.

        **Why antibiotics need this and not a hierarchy.** "Descendants of
        Substance" does not mean "antibiotic": enzymes, amino acids, vitamins and
        salts are all Substances, so the restriction constrains almost nothing
        and turns recognition false positives into confident-looking links.
        Narrowing the root does not help -- ``41000005 |Antibiotic (substance)|``
        and ``346325008 |Medicinal product acting as antibacterial agent|`` are
        both inactive. SNOMED models therapeutic role as a *disposition* attached
        by an attribute, not by subsumption, so this is an attribute query.

        **Antibacterial alone is not enough.** It holds 592 substances but omits
        the antituberculars: rifampicin, isoniazid, ethambutol and streptomycin
        are Substances carrying only *Antimycobacterial*. The default is
        therefore the union of both, which on the real IMM_Publication sample
        lifted antibiotic coverage from 25.7% to 30.8%.
        """
        dispositions = {disposition} if isinstance(disposition, str) else set(disposition)
        snapshot = _snapshot(Path(release_dir))
        members = _disposition_members(snapshot, dispositions)
        if not members:
            raise SnomedHierarchyError(
                f"no active substances carry disposition(s) {sorted(dispositions)}"
            )
        label = "+".join(sorted(dispositions))
        return cls._index(release_dir, snapshot, members, include_synonyms,
                          f"disposition {label}", restriction_id=label)

    @classmethod
    def _index(cls, release_dir, snapshot, allowed, include_synonyms, restriction,
               restriction_id=None):
        desc_f = _f(snapshot, "sct2_Description_Snapshot-en")
        _verify_roots(desc_f)

        wanted = {FSN, SYNONYM} if include_synonyms else {FSN}
        by_name: dict[str, set[str]] = defaultdict(set)
        preferred: dict[str, str] = {}
        canonical: dict[str, str] = {}
        n_names = 0
        with desc_f.open("r", encoding="utf-8") as fh:
            next(fh)
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if f[2] != "1" or f[4] not in allowed or f[6] not in wanted:
                    continue
                term = f[7]
                # The FSN's trailing semantic tag -- "Biopsy (procedure)" -- is
                # disambiguation metadata that never appears in running text.
                # Index the bare term, keep the tagged form for display.
                if f[6] == FSN:
                    preferred.setdefault(f[4], term)
                    term = _strip_tag(term)
                    canonical.setdefault(f[4], kb_normalize(term))
                by_name[kb_normalize(term)].add(f[4])
                n_names += 1

        return cls(
            by_name={k: tuple(sorted(v)) for k, v in by_name.items()},
            preferred=preferred,
            version=_version(Path(release_dir)),
            restriction=_strip_tag(restriction),
            n_names=n_names,
            restriction_id=restriction_id,
            restriction_resolved_name=_strip_tag(restriction),
            canonical=canonical,
        )


# --------------------------------------------------------------------------
# RF2 parsing helpers
# --------------------------------------------------------------------------


def _snapshot(release_dir: Path) -> Path:
    for candidate in (release_dir / "Snapshot", release_dir):
        if (candidate / "Terminology").is_dir():
            return candidate
    raise FileNotFoundError(
        f"no Snapshot/Terminology under {release_dir}. Point SNOMED_RELEASE at the "
        "extracted SnomedCT_InternationalRF2_PRODUCTION_<date> directory."
    )


def _f(snapshot: Path, prefix: str) -> Path:
    hits = sorted(p for p in (snapshot / "Terminology").glob("*.txt") if p.name.startswith(prefix))
    if not hits:
        raise FileNotFoundError(f"no file starting {prefix!r} under {snapshot}")
    return hits[0]


def _active_concepts(path: Path) -> set[str]:
    active = set()
    with path.open("r", encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            f = line.split("\t")
            if f[2] == "1":
                active.add(f[0])
    return active


def _isa_children(path: Path) -> dict[str, list[str]]:
    """destinationId -> sourceIds. An RF2 Is-a row reads "source IS-A destination",
    so inverting it gives a parent -> children map to walk downwards."""
    children = defaultdict(list)
    with path.open("r", encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[2] == "1" and f[7] == IS_A:
                children[f[5]].append(f[4])
    return children


def _descendants(children: dict[str, list[str]], root: str) -> set[str]:
    """Transitive closure downwards. Iterative, so deep trees cannot blow the stack."""
    seen, stack = {root}, [root]
    while stack:
        for child in children.get(stack.pop(), ()):
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return seen


def _verify_roots(desc_path: Path) -> None:
    found, remaining = {}, set(_EXPECTED_FSN)
    with desc_path.open("r", encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[2] != "1" or f[6] != FSN:
                continue
            if f[4] in remaining:
                found[f[4]] = f[7]
                remaining.discard(f[4])
                if not remaining:
                    break
    bad = [
        f"  {cid}: expected {want!r}, release says {found.get(cid)!r}"
        for cid, want in _EXPECTED_FSN.items()
        if found.get(cid) != want
    ]
    if bad:
        raise SnomedHierarchyError("SNOMED release does not match expected ids:\n" + "\n".join(bad))


def _disposition_members(snapshot: Path, dispositions: set[str]) -> set[str]:
    """Concepts with an active Has-disposition edge to any of ``dispositions``."""
    members: set[str] = set()
    with _f(snapshot, "sct2_Relationship_Snapshot").open("r", encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[2] == "1" and f[7] == HAS_DISPOSITION and f[5] in dispositions:
                members.add(f[4])
    return members


#: The trailing "(procedure)" of an FSN.
_SEMANTIC_TAG = re.compile(r"\(([^()]+)\)\s*$")


def _strip_tag(fsn: str) -> str:
    """``"Biopsy (procedure)"`` -> ``"Biopsy"``. Leaves untagged terms alone."""
    return fsn[: fsn.rindex(" (")] if fsn.endswith(")") and " (" in fsn else fsn


def _version(release_dir: Path) -> str:
    """Release identity, which is what makes an SCTID interpretable at all.

    Normally read from the release directory's dated name. A directory assembled
    by hand or by ``python -m pipeline fetch-kb`` need not carry the date in its
    name -- ``kb/snomed`` would yield "snomed-ct-international-snomed" and
    silently lose the release -- so a kb_version.json written beside the files
    wins.
    """
    meta = release_dir / "kb_version.json"
    if meta.is_file():
        try:
            recorded = json.loads(meta.read_text(encoding="utf-8")).get("kb_version")
        except (ValueError, OSError):
            recorded = None
        if recorded:
            return recorded
    for token in release_dir.name.replace("-", "_").split("_"):
        if len(token) >= 8 and token[:8].isdigit():
            return f"snomed-ct-international-{token[:8]}"
    return f"snomed-ct-international-{release_dir.name}"


def _recorded_version(path: Path, fallback: str) -> str:
    """Read ``kb_version.json`` beside a dump, else fall back.

    Every fetcher writes one. The release identifier is what makes a concept id
    interpretable at all, so a run that cannot state it is not reportable.
    """
    meta = (path if path.is_dir() else path.parent) / "kb_version.json"
    if meta.is_file():
        try:
            recorded = json.loads(meta.read_text(encoding="utf-8")).get("kb_version")
        except (ValueError, OSError):
            recorded = None
        if recorded:
            return recorded
    return fallback


class RestrictionError(RuntimeError):
    """A configured restriction does not resolve against this release."""


def _resolve_root(
    names: dict[str, str],
    root: Optional[str],
    root_name: Optional[str],
    expect: Optional[str],
    ontology: str,
) -> tuple[str, str]:
    """Settle a restriction to (code, name), failing loudly rather than quietly.

    Two ways to name a subtree root, and the difference matters:

    ``root`` + ``expect``  -- the code is already verified against a real
        release. The ontology's own name for it is asserted, so a release where
        that code meant something else stops the run instead of silently
        restricting to the wrong subtree.

    ``root_name``  -- the code is *not* verified here. The name is resolved
        against this release and the code it found is recorded in the manifest.
        Ambiguity is an error, never a silent pick of the first match: two
        concepts sharing a name is exactly the case where guessing is wrong.
    """
    if root:
        found = names.get(root)
        if found is None:
            raise RestrictionError(f"{ontology}: no concept {root!r} in this release")
        if expect and kb_normalize(found) != kb_normalize(expect):
            raise RestrictionError(
                f"{ontology}: {root} is {found!r} in this release, expected {expect!r}.\n"
                "Restricting to the wrong subtree would make every number below it wrong.\n"
                "Look the concept up in the ontology's browser and pin the right code."
            )
        return root, found

    if not root_name:
        raise RestrictionError(f"{ontology}: restriction needs either `root` or `root_name`")

    wanted = kb_normalize(root_name)
    hits = sorted(code for code, name in names.items() if kb_normalize(name) == wanted)
    if not hits:
        raise RestrictionError(
            f"{ontology}: no concept named {root_name!r} in this release.\n"
            "Look it up in the ontology's browser and pin it with `root:` plus `expect:`."
        )
    if len(hits) > 1:
        raise RestrictionError(
            f"{ontology}: {root_name!r} is ambiguous -- {len(hits)} concepts carry that "
            f"name ({', '.join(hits[:5])}). Pin one with `root:` plus `expect:`."
        )
    return hits[0], names[hits[0]]


def _closure(children: dict[str, list[str]], root: str) -> set[str]:
    """Transitive closure downwards, iteratively. Cycle-safe."""
    seen, stack = {root}, [root]
    while stack:
        for child in children.get(stack.pop(), ()):
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return seen


# --------------------------------------------------------------------------
# NCBI Taxonomy
# --------------------------------------------------------------------------


class NcbiKB(TermIndex):
    """NCBI Taxonomy names.dmp as a flat term index.

    Used by the coverage study only; the linking ontology is SNOMED CT.
    """

    #: Set by :func:`load_target` when nodes.dmp is on disk.
    regions: Optional["NcbiRegions"] = None

    def kind(self, concept_id: str) -> str:
        """The region of the tree of life, or plain ``organism`` without
        nodes.dmp. Every concept is an organism, so every one fits."""
        return self.regions.region(concept_id) if self.regions is not None else "organism"

    @classmethod
    def load(
        cls,
        names_path: str | Path,
        name_classes: Optional[list[str]] = None,
        version: Optional[str] = None,
    ) -> "NcbiKB":
        path = Path(names_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"NCBI names.dmp not found at {path}. Fetch it with: python -m pipeline fetch-kb --kb ncbi"
            )
        wanted = {c.casefold() for c in name_classes} if name_classes else None

        by_name: dict[str, set[str]] = defaultdict(set)
        preferred: dict[str, str] = {}
        canonical: dict[str, str] = {}
        n_names = 0
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                # names.dmp separates fields with "\t|\t" and ends rows "\t|".
                fields = line.rstrip("\n").rstrip("\t|").split("\t|\t")
                if len(fields) < 4:
                    continue
                taxid, name, _unique, name_class = (f.strip() for f in fields[:4])
                if name_class.casefold() == "scientific name":
                    preferred.setdefault(taxid, name)
                    canonical.setdefault(taxid, kb_normalize(name))
                if wanted is not None and name_class.casefold() not in wanted:
                    continue
                by_name[kb_normalize(name)].add(taxid)
                n_names += 1

        return cls(
            # Ascending NUMERIC taxid: the same weak prior the genus-abbreviation
            # rule states (lower id = longer-studied taxon). Plain sorted() would
            # order the strings, putting "1280" before "562".
            by_name={k: tuple(sorted(v, key=_taxid_key)) for k, v in by_name.items()},
            preferred=preferred,
            version=version or _recorded_version(path, "ncbi-taxonomy-unknown"),
            restriction="whole taxonomy",
            n_names=n_names,
            restriction_id=None,
            restriction_resolved_name="whole taxonomy",
            canonical=canonical,
        )


# --------------------------------------------------------------------------
# NCI Thesaurus
# --------------------------------------------------------------------------

# Column layout of the flat Thesaurus.txt distribution. Asserted on load: a
# release that changed its column order would otherwise index the wrong field
# and produce a plausible-looking but meaningless index.
NCIT_CODE = 0
NCIT_PARENTS = 2
NCIT_SYNONYMS = 3
NCIT_DISPLAY = 5
NCIT_DEFINITION = 4
NCIT_SEMTYPE = 7       # optional: "Laboratory Procedure", "Pharmacologic Substance"...
NCIT_MIN_COLUMNS = 6

#: Fit roots and the display names they must carry. Checked on use, like the
#: SNOMED roots: a code that meant something else in a later release would
#: silently label the wrong concepts as fitting.
NCIT_FIT_ROOTS = {
    "C14250": "Organism",
    "C25218": "Intervention or Procedure",
    "C258": "Antibiotic",
    "C52588": "Antibacterial Agent",
    "C280": "Antitubercular Agent",
}


#: The regions the taxonomy is reported in. Fixed order: the report prints
#: them in it and the CSV column names come from it.
NCBI_REGIONS = ("bacteria", "archaea", "viruses", "fungi", "other_eukaryota", "other")

#: Region -> the node every member descends from. Viroids (12884) are counted
#: with the viruses; there are about fifty of them and they are infectious
#: agents, not organisms in their own right.
NCBI_REGION_ROOTS = {"2": "bacteria", "2157": "archaea", "10239": "viruses",
                     "12884": "viruses", "4751": "fungi", "2759": "other_eukaryota"}


class NcbiRegions:
    """Which part of the tree of life a taxid sits in.

    NCBI Taxonomy is **not** restricted to a branch the way SNOMED CT and NCIt
    are, and it cannot sensibly be: "microorganism" is not a clade. Bacteria,
    Archaea, Viruses and Fungi are, but the protozoan parasites -- Plasmodium,
    Toxoplasma, Leishmania, Trypanosoma, Entamoeba, Cryptosporidium -- sit in
    plain Eukaryota, in the same region as the mosquitoes and the mice, with no
    node that separates them. Restricting to the four microbial clades would
    silently drop every one of them.

    So the index stays whole and this says where the links actually landed. A
    covered microorganism mention that resolved into ``other_eukaryota`` is
    either a parasite (right) or a plant, animal or insect name the recognizer
    called a microorganism (wrong) -- either way something the manual review
    should see, and something a branch restriction would have hidden rather
    than fixed.

    Implementation: a bytearray indexed by taxid. 3.6 MB for three million
    nodes, built in about ten seconds, so it costs nothing to leave on.
    """

    def __init__(self, code: bytearray):
        self._code = code

    @classmethod
    def load(cls, nodes_path: str | Path) -> "NcbiRegions":
        path = Path(nodes_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"NCBI nodes.dmp not found at {path}. It ships in the same taxdump "
                "archive as names.dmp; `python -m pipeline fetch-kb --kb ncbi` keeps both."
            )
        src, dst = array("i"), array("i")
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                a, _, rest = line.partition("\t|\t")
                b = rest.partition("\t|")[0]
                try:
                    src.append(int(a))
                    dst.append(int(b))
                except ValueError:                      # a malformed line, not a node
                    if len(src) > len(dst):
                        src.pop()
        if not src:
            raise RestrictionError(f"NCBI: no nodes parsed from {path}")

        size = max(src) + 1
        parent = array("i", bytes(4 * size))
        for t, p in zip(src, dst):
            parent[t] = p
        code = bytearray(size)                          # 0 = not decided yet
        index = {name: i + 1 for i, name in enumerate(NCBI_REGIONS)}
        other = index["other"]
        for t, name in NCBI_REGION_ROOTS.items():
            if int(t) < size:
                code[int(t)] = index[name]
        # Climb once per node, remembering the path, so every node is visited a
        # constant number of times. Recursion would be three million deep in the
        # worst case; this is a loop.
        for start in src:
            if code[start]:
                continue
            path_up, t = [], start
            while not code[t]:
                path_up.append(t)
                p = parent[t]
                if p == t or p >= size or p == 0:       # reached the root
                    code[t] = other
                    break
                t = p
            seen = code[t]
            for node in path_up:
                code[node] = seen
        return cls(code)

    def region(self, taxid: str | int) -> str:
        """The region name, or ``"other"`` for anything unplaced."""
        try:
            t = int(taxid)
        except (TypeError, ValueError):
            return "other"
        c = self._code[t] if 0 <= t < len(self._code) else 0
        return NCBI_REGIONS[c - 1] if c else "other"


class NcitKB(TermIndex):
    """NCI Thesaurus from the flat Thesaurus.txt: whole (the coverage and
    linking target) or restricted to one branch.

    The flat file carries each concept's parent codes, so the hierarchy is
    derivable without the OWL. A branch is the transitive closure downwards
    from a root, exactly as for SNOMED.
    """

    kinds: dict = {}
    definitions: dict = {}
    synonyms: dict = {}
    children: dict = {}
    _names: dict = {}

    def definition(self, concept_id: str) -> str:
        return self.definitions.get(concept_id, "")

    def names(self, concept_id: str) -> list[str]:
        """Every name of the concept as the release writes it, deduplicated
        case-insensitively, in the release's order."""
        seen, out = set(), []
        for term in self.synonyms.get(concept_id, ()):
            key = term.casefold()
            if key not in seen:
                seen.add(key)
                out.append(term)
        return out

    def kind(self, concept_id: str) -> str:
        """The semantic type column, e.g. ``Laboratory Procedure``."""
        return self.kinds.get(concept_id) or "(no type)"

    def branch(self, codes: "tuple[str, ...]") -> set[str]:
        """Every concept under any of ``codes``, the roots included."""
        for code in codes:
            name = self._names.get(code)
            if name is None:
                raise RestrictionError(f"NCIt: no concept {code} in this release")
            want = NCIT_FIT_ROOTS.get(code)
            if want is not None and name != want:
                raise RestrictionError(f"NCIt: {code} is {name!r} in this release, "
                                       f"expected {want!r}")
        out: set[str] = set()
        for code in codes:
            out |= _closure(self.children, code)
        return out & set(self.preferred)

    @classmethod
    def load(
        cls,
        thesaurus_path: str | Path,
        root: Optional[str] = None,
        root_name: Optional[str] = None,
        expect: Optional[str] = None,
        version: Optional[str] = None,
        whole: bool = False,
    ) -> "NcitKB":
        path = Path(thesaurus_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"NCIT Thesaurus.txt not found at {path}. Fetch it with: python -m pipeline fetch-kb --kb ncit"
            )

        names: dict[str, str] = {}
        synonyms: dict[str, list[str]] = {}
        semtypes: dict[str, str] = {}
        definitions: dict[str, str] = {}
        children: dict[str, list[str]] = defaultdict(list)
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                fields = line.rstrip("\n").split("\t")
                if len(fields) < NCIT_MIN_COLUMNS:
                    continue
                code = fields[NCIT_CODE].strip()
                if not code:
                    continue
                terms = [t.strip() for t in fields[NCIT_SYNONYMS].split("|") if t.strip()]
                display = fields[NCIT_DISPLAY].strip()
                names[code] = display or (terms[0] if terms else code)
                synonyms[code] = terms or ([display] if display else [])
                if len(fields) > NCIT_SEMTYPE:
                    semtypes[code] = fields[NCIT_SEMTYPE].strip()
                definition = fields[NCIT_DEFINITION].strip()
                if definition:
                    definitions[code] = definition
                for parent in fields[NCIT_PARENTS].split("|"):
                    parent = parent.strip()
                    if parent:
                        children[parent].append(code)

        if not names:
            raise RestrictionError(
                f"NCIT: no rows parsed from {path}. Expected a tab-separated file with at "
                f"least {NCIT_MIN_COLUMNS} columns (code, IRI, parents, synonyms, "
                "definition, display name)."
            )

        if whole:
            code, resolved, allowed = None, "whole thesaurus", set(names)
        else:
            code, resolved = _resolve_root(names, root, root_name, expect, "ncit")
            allowed = _closure(children, code)

        by_name: dict[str, set[str]] = defaultdict(set)
        preferred: dict[str, str] = {}
        canonical: dict[str, str] = {}
        n_names = 0
        for concept in allowed:
            if concept not in names:
                continue  # a parent code referenced by a row that has none of its own
            preferred[concept] = names[concept]
            canonical[concept] = kb_normalize(names[concept])
            for term in synonyms[concept]:
                by_name[kb_normalize(term)].add(concept)
                n_names += 1

        kb = cls(
            by_name={k: tuple(sorted(v)) for k, v in by_name.items()},
            preferred=preferred,
            version=version or _recorded_version(path, "ncit-unknown"),
            restriction=resolved if whole else f"branch {resolved}",
            n_names=n_names,
            restriction_id=code,
            restriction_resolved_name=resolved,
            canonical=canonical,
        )
        kb.kinds = {c: semtypes.get(c, "") for c in preferred}
        kb.definitions = {c: definitions[c] for c in preferred if c in definitions}
        kb.synonyms = {c: synonyms[c] for c in preferred}
        kb.children = children
        kb._names = names
        return kb



# --------------------------------------------------------------------------
# genus abbreviations, for every organism ontology alike
# --------------------------------------------------------------------------


def split_abbreviation(surface: str) -> Optional[tuple[str, str]]:
    """``"S. aureus"`` -> ``("s", "aureus")``; None when not an abbreviated binomial."""
    m = re.match(r"^([A-Za-z])\.\s*([A-Za-z][A-Za-z\-]+)$", " ".join(surface.split()))
    return (m.group(1).casefold(), m.group(2).casefold()) if m else None


class GenusAbbreviations:
    """``S. aureus`` for any ontology, built from its own organism names.

    There is no list of abbreviations anywhere. Every two-word canonical
    organism name -- NCBI's scientific name, SNOMED's FSN without its tag,
    NCIt's display name -- is stored under (genus initial, epithet):
    *Staphylococcus aureus* under ``("s", "aureus")``. A mention "S. aureus"
    is split the same way and looked up. The construction is identical for
    all three ontologies, which is what makes the rule fair between them. Restricted to the concepts that fit the organism type.

    Candidates are ordered by id, numerically where the ids are numbers. For
    NCBI that is a weak prior (older taxa have lower ids); for SNOMED and NCIt
    only a deterministic tie-break.
    """

    def __init__(self, by_abbrev: dict) -> None:
        self.by_abbrev = by_abbrev
        self.n_abbrev = len(by_abbrev)

    @classmethod
    def from_index(cls, index: "TermIndex",
                   members: Optional[set[str]] = None) -> "GenusAbbreviations":
        by_abbrev: dict[tuple[str, str], set[str]] = defaultdict(set)
        for concept in (members if members is not None else index.preferred):
            key = index.canonical_key(concept)
            tokens = key.split() if key else []
            if len(tokens) == 2 and tokens[0] and tokens[1]:
                by_abbrev[(tokens[0][0], tokens[1])].add(concept)
        return cls({k: tuple(sorted(v, key=_taxid_key)) for k, v in by_abbrev.items()})

    def abbreviation(self, surface: str) -> tuple[str, ...]:
        parsed = split_abbreviation(surface)
        return self.by_abbrev.get(parsed, ()) if parsed else ()


def _taxid_key(taxid: str) -> tuple[int, str]:
    """Lower taxid first: NCBI ids are assigned roughly in order of entry, so the
    long-studied organism of a homonym pair holds the smaller number (562
    *Escherichia coli* against 110766 *Entamoeba coli*). A stated, weak,
    deterministic prior."""
    return (int(taxid), taxid) if taxid.isdigit() else (1 << 62, taxid)


# --------------------------------------------------------------------------
# the targets the coverage stage looks up
# --------------------------------------------------------------------------

#: Verified against the releases the thesis used. NCIt is resolved by name and
#: must be unambiguous; the code it resolved to is reported.
NCIT_PROCEDURE_ROOT_NAME = "Intervention or Procedure"

NCBI_NAME_CLASSES = ["scientific name", "synonym", "equivalent name",
                     "genbank common name", "common name"]


#: Target names of a restricted index. A config that names one gets told what
#: to use instead rather than a bare error.
LEGACY_TARGETS = {"snomed_procedure": "snomed_ct", "snomed_antibiotic": "snomed_ct",
                  "ncit_procedure": "ncit"}


def legacy_hint(name: str) -> str:
    return (f"{name!r} is a restricted index. The whole ontology is "
            f"looked up as {LEGACY_TARGETS[name]!r}, and the old restriction only "
            "says whether a match fits (coverage.fit). Delete coverage.targets "
            "from config.yaml to use the defaults.")


def load_target(name: str, cfg: Any) -> "TermIndex":
    """The index for one ontology target named in ``coverage.targets``.

    Every target is a whole ontology. NCBI gets its region map when
    nodes.dmp is there, so each match can say which part of the tree of life
    it is in.
    """
    if name == "ncbi_taxonomy":
        index = NcbiKB.load(cfg.kb_path("ncbi_names"), NCBI_NAME_CLASSES)
        nodes = cfg.kb_path("ncbi_nodes")
        if cfg.get("coverage", "ncbi_regions") and nodes is not None and nodes.exists():
            index.regions = NcbiRegions.load(nodes)
        return index
    if name == "snomed_ct":
        return SnomedKB.from_all(cfg.kb_path("snomed_release"))
    if name == "ncit":
        return NcitKB.load(cfg.kb_path("ncit_thesaurus"), whole=True)
    if name in LEGACY_TARGETS:
        raise ValueError(legacy_hint(name))
    raise ValueError(f"unknown ontology target {name!r}")


#: SNOMED roots a fit spec may name, with the FSN each must carry.
SNOMED_FIT_ROOTS = {PROCEDURE_ROOT: "Procedure (procedure)",
                    TECHNIQUE_ROOT: "Technique (qualifier value)",
                    ORGANISM_ROOT: "Organism (organism)",
                    SUBSTANCE_ROOT: "Substance (substance)"}


def fit_members(ontology: str, spec: str, index: "TermIndex", cfg: Any) -> Optional[set[str]]:
    """The concepts that fit an entity type in one ontology.

    ``spec`` is one of::

        all                               every concept fits (NCBI: all organisms)
        hierarchy:<sctid>[+<sctid>]       SNOMED, by Is-a closure
        disposition:<sctid>[+<sctid>]     SNOMED, substances with the disposition
        branch:<code>[+<code>]            NCIt, by parent closure

    These are the regions the ontologies used to be *restricted* to. They no
    longer decide what is looked up -- the whole ontology is -- only whether a
    match is of the kind the recognizer's label asked for. Returns None for
    ``all``.
    """
    how, _, arg = spec.partition(":")
    if how == "all":
        return None
    ids = tuple(a.strip() for a in arg.split("+") if a.strip())
    if not ids:
        raise ValueError(f"fit spec {spec!r} names no concept")
    if ontology == "snomed_ct" and how in ("hierarchy", "disposition"):
        snapshot = _snapshot(Path(cfg.kb_path("snomed_release")))
        if how == "hierarchy":
            for root in ids:
                name = index.preferred_name(root)
                want = SNOMED_FIT_ROOTS.get(root)
                if name is None or (want is not None and name != want):
                    raise SnomedHierarchyError(
                        f"fit root {root} is {name!r} in this release"
                        + (f", expected {want!r}" if want else ""))
            children = _isa_children(_f(snapshot, "sct2_Relationship_Snapshot"))
            members = set().union(*(_descendants(children, r) for r in ids))
            members &= set(index.preferred)
        else:
            members = _disposition_members(snapshot, set(ids)) & set(index.preferred)
    elif ontology == "ncit" and how == "branch":
        members = index.branch(ids)
    else:
        raise ValueError(f"fit spec {spec!r} does not apply to {ontology!r}")
    if not members:
        raise RestrictionError(f"fit spec {spec!r} selects no concept in {ontology}")
    return members
