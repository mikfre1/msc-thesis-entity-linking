"""The converter interface, its tool metadata, and the error capture around it.

A converter's whole job is to turn one file into ``(type, text, locator)``
triples plus a ``meta`` dict of non-content facts. It does not normalize, it
does not compute offsets, it does not build a ``Record``, and it does not
handle its own exceptions. :meth:`Converter.convert` does all four, identically
for every format, which is the only way the invariants hold everywhere rather
than in the converters somebody remembered to check.

Docstring contract
------------------

Every converter module's docstring must state, as ``Library:``, ``Keeps:``,
``Drops:``, ``Blocks:`` and ``Limitations:`` lines; a converter without them
fails a test.

Error capture
-------------

=========================== DATA-SAFETY BOUNDARY ===========================
Library exceptions routinely quote the input that broke them. pypdf puts font
names in messages, lxml puts the offending XML fragment in ``SyntaxError``,
zipfile puts archive member names in ``BadZipFile``. Every one of those is
document content or a filename.

So :meth:`convert` catches ``Exception``, keeps only the exception *class*, and
passes the message through ``report.sanitize_message`` before it is stored.
The traceback is discarded entirely. If you need the traceback, you need it on
the data machine with a debugger, not in a report.
============================================================================
"""

from __future__ import annotations

import hashlib
import importlib.metadata
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable, Sequence

from .. import ids
from ..normalize import merge_counts, normalize_block
from ..report import sanitize_message
from ..schema import Record, assemble

#: A converter emits these: block type, raw text, locator.
Part = tuple[str, str, dict[str, Any]]


def library_version(dist: str) -> str:
    """Installed version of a distribution, or ``"not-installed"``.

    Never raises. A missing library is a fact for the report to state, not a
    reason to stop before the rest has been checked.
    """
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


class Converter(ABC):
    """One (folder, format) pair."""

    #: Module-style identifier, e.g. ``"slides_pptx"``. Goes in every record.
    name: str = ""

    #: Bumped when the extraction logic changes in a way that changes output.
    #: This is the resume key: after a code update, exactly the documents
    #: whose converter version moved are re-extracted, and everything else is
    #: read from the existing records. Forgetting to bump it means a stale
    #: output silently survives a fix.
    version: str = "0.1.0"

    #: Distribution name on PyPI, for the tool metadata. ``"stdlib"`` for
    #: converters that need nothing installed.
    library: str = "stdlib"

    #: File extensions this converter claims, lowercase and with the dot.
    extensions: tuple[str, ...] = ()

    #: ``main`` or ``auxiliary``; see schema.ROLES.
    role: str = "main"

    #: ``(section, key)`` pairs from config.yaml whose value changes this
    #: converter's output. They are mixed into the resume key, so editing one
    #: re-converts exactly the documents it affects and nothing else.
    #:
    #: A converter that reads a setting and does not declare it here will serve
    #: stale records after that setting changes -- silently, and reported as a
    #: successful resume, which is worse than an error.
    config_keys: tuple[tuple[str, str], ...] = ()

    def settings_fingerprint(self, cfg: Any) -> str:
        """Digest of every setting that changes this converter's output.

        Normalization is included for all converters, because every one of them
        runs its parts through it -- switching off de-hyphenation has to
        re-convert the corpus just as much as changing a converter would.
        """
        parts: list[str] = []
        for section, key in self.config_keys:
            value = cfg.get(section, key) if hasattr(cfg, "get") else None
            parts.append(f"{section}.{key}={value!r}")
        from ..normalize import RULES_VERSION

        rules = getattr(cfg, "normalize_rules", None) or {}
        parts.append("normalize=" + repr(sorted(rules.items())))
        parts.append("normalize_version=" + RULES_VERSION)
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]

    def tool(self) -> dict[str, str]:
        return {
            "name": self.library,
            "version": ("python-stdlib" if self.library == "stdlib"
                        else library_version(self.library)),
        }

    @abstractmethod
    def extract(self, path: Path, cfg: Any) -> tuple[list[Part], dict[str, Any]]:
        """Read the file. Return parts and non-content metadata.

        Implementations may raise anything; :meth:`convert` catches it. They
        must not print, and they must not put document text in ``meta`` --
        ``meta`` travels into reports.
        """

    # --- the wrapper every converter shares -------------------------------

    def convert(
        self,
        path: Path,
        folder: str,
        rel_path: str,
        cfg: Any,
        bundle_version: str,
        record_index: int | None = None,
        source_hash: str | None = None,
    ) -> Record:
        """File in, validated ``Record`` out. Never raises."""
        doc_id = ids.make_doc_id(folder, rel_path, record_index)
        fmt = path.suffix.lower().lstrip(".")
        rec = Record(
            doc_id=doc_id,
            folder=folder,
            format=fmt,
            role=self.role,
            converter=self.name,
            tool=self.tool(),
            bundle_version=bundle_version,
            status="ok",
            rel_path=rel_path,
            source_hash=source_hash or "",
        )
        fingerprint = self.settings_fingerprint(cfg)
        rec.content_key = ids.content_key(
            rec.source_hash, self.name, self.version, fingerprint)
        # The inventory's identity for the SOURCE FILE, which is not the same
        # as doc_id once a container expands: abstracts.jsonl is one file and
        # many records. Invariant 5 ("every in-scope file appears exactly once")
        # is checked by joining on this, so it has to survive the expansion.
        #
        # settings_fingerprint is kept visibly as well as inside content_key,
        # so the stats check can tell a record made with other settings from
        # one made with these without re-hashing the file.
        base_meta = {"file_id": ids.make_doc_id(folder, rel_path),
                     "converter_version": self.version,
                     "settings_fingerprint": fingerprint}

        try:
            parts, meta = self.extract(path, cfg)
        except Exception as exc:  # noqa: BLE001 -- deliberate; see module docstring
            rec.status = "error"
            rec.error_class = type(exc).__name__
            rec.meta = {**base_meta, "error_stem": sanitize_message(exc)}
            return rec

        rec.meta = {**base_meta, **meta}
        rec.text, rec.blocks = self.normalize_parts(parts, cfg, rec.meta)

        if not rec.blocks:
            rec.status = "empty"
            rec.text = ""
        return rec

    def normalize_parts(
        self,
        parts: Iterable[Part],
        cfg: Any,
        meta: dict[str, Any],
    ) -> tuple[str, list[Any]]:
        """Normalize each part, then assemble. Records rule counts into meta.

        ``table`` blocks keep their newlines -- those are row boundaries, not
        line wrapping. Everything else is flattened.
        """
        enabled = cfg.normalize_rules if hasattr(cfg, "normalize_rules") else None
        counts: dict[str, int] = {}
        normalized: list[Part] = []
        for btype, text, locator in parts:
            clean, fired = normalize_block(
                text, enabled=enabled, keep_newlines=(btype == "table")
            )
            merge_counts(counts, fired)
            normalized.append((btype, clean, locator))
        meta["normalization"] = counts
        return assemble(normalized)


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------

#: (folder, extension) -> converter name. Populated by register(); the runner
#: resolves a file through this rather than by sniffing its contents, because
#: policy is per folder: the same .pdf gets imm_pdf in one folder and sds_pdf
#: in another, and that is a decision, not a property of the file.
_REGISTRY: dict[str, Converter] = {}
_ROUTES: dict[tuple[str, str], str] = {}


def register(converter: Converter, folders: Sequence[str]) -> Converter:
    """Register a converter for its extensions within the given folders."""
    if not converter.name:
        raise ValueError(f"{type(converter).__name__} has no name")
    _REGISTRY[converter.name] = converter
    for folder in folders:
        for ext in converter.extensions:
            _ROUTES[(ids.slugify(folder), ext)] = converter.name
    return converter


def get(name: str) -> Converter:
    return _REGISTRY[name]


def route(folder: str, extension: str) -> Converter | None:
    """Which converter handles this file, or None if policy says skip it."""
    name = _ROUTES.get((ids.slugify(folder), extension.lower()))
    return _REGISTRY.get(name) if name else None


def registered() -> dict[str, Converter]:
    return dict(_REGISTRY)
