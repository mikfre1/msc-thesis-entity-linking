"""Publication full text from Europe PMC JATS XML.

Library:      lxml
Keeps:        article title, abstract, section titles, paragraphs, table-wrap
              tables linearized, figure and table captions
Drops:        author and
              affiliation metadata, funding and competing-interest statements,
              inline formatting markup
Blocks:       reference lists are KEPT by default as ``list_item`` blocks with
              ``locator.section: "references"``; ``imm.drop_references`` drops
              them instead.
              ``heading`` for the article title and each section title,
              ``abstract`` for the abstract, ``paragraph`` per <p>, ``table``
              per table-wrap, ``caption`` for fig and table captions,
              ``list_item`` per list-item or def-item
Limitations:  only JATS is understood in full; anything else falls back to
              collecting text-bearing leaf elements in document order

Why lxml, and how it is configured
----------------------------------

``Block.locator`` records an XPath for every block, which is what makes an
offset traceable back into the source document -- and ``xml.etree`` has only a
subset of XPath. lxml is the reason the locator can be exact.

The parser is built with ``resolve_entities=False`` and ``no_network=True``.
The repo's existing loaders use ``defusedxml`` for good reason: entity
expansion on publisher XML is a denial-of-service and a file-disclosure vector.
Those two flags restore that protection rather than trading it away for XPath.

References
----------

Dropped by default. They are citation metadata rather than prose, they would
inflate every character count, and they would hand the recogniser several
thousand author surnames to mistake for organism names -- *Klebs*, *Pasteur*
and *Koch* are all surnames and all also appear in taxonomy. The flag exists
because that is a decision and decisions get measured: the report states how
many characters were dropped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..normalize import linearize_table
from .base import Converter, Part, register

#: Elements whose text is never content: metadata, markup wrappers, and the
#: back matter that is not prose.
SKIP_TAGS = frozenset({
    "ref-list", "ref", "mixed-citation", "element-citation", "citation",
    "contrib-group", "aff", "author-notes", "funding-group", "conflict",
    "permissions", "history", "journal-meta", "article-id", "kwd-group",
    "processing-meta", "custom-meta-group", "notes", "fn-group",
})


class ImmXml(Converter):
    name = "imm_xml"
    version = "0.3.0"
    library = "lxml"
    extensions = (".xml",)
    role = "main"
    config_keys = (("imm", "drop_references"),)

    def extract(self, path: Path, cfg: Any) -> tuple[list[Part], dict[str, Any]]:
        from lxml import etree

        parser = etree.XMLParser(
            resolve_entities=False,   # entity expansion is a disclosure vector
            no_network=True,          # never fetch a DTD
            recover=False,            # a malformed file is an error, not a guess
            huge_tree=False,
        )
        tree = etree.parse(str(path), parser)
        root = tree.getroot()

        drop_refs = bool(_setting(cfg, "drop_references", True))
        meta: dict[str, Any] = {
            "root_tag": etree.QName(root).localname if root is not None else "(none)",
            "drop_references": drop_refs,
        }

        parts, flavour = _parse_jats(tree, root, drop_refs, meta)
        if not parts:
            parts = _parse_generic(tree, root, drop_refs, meta)
            flavour = "generic"
        meta["flavour"] = flavour
        return parts, meta

    # ------------------------------------------------------------------


def _setting(cfg: Any, key: str, default: Any) -> Any:
    getter = getattr(cfg, "get", None)
    return getter("imm", key, default=default) if getter else default


def _xpath_of(tree: Any, element: Any) -> str:
    """Absolute XPath to an element. The locator that makes a block traceable."""
    try:
        return tree.getpath(element)
    except Exception:  # noqa: BLE001
        return ""


def is_element(node: Any) -> bool:
    """True for a real element; False for a comment, processing instruction or
    entity reference.

    lxml puts all of those in the same tree and yields them from
    ``iterchildren()`` and ``iter()``, and their ``tag`` is a callable rather
    than a string -- which is the documented way to tell them apart.

    This guard is not defensive programming. Europe PMC JATS carries
    ``<?properties open_access?>`` as standard and publishers add XML comments
    freely, and calling ``itertext()`` on either raises ``ValueError``. Without
    this, one comment anywhere inside <body> loses the entire article.
    """
    return isinstance(getattr(node, "tag", None), str)


def _local(element: Any) -> str:
    """Tag name without its namespace. Publishers namespace JATS inconsistently,
    so matching on the local name is the only thing that works across all of
    JAMA, Wiley and Springer."""
    from lxml import etree

    if not is_element(element):
        return ""
    try:
        return etree.QName(element).localname
    except Exception:  # noqa: BLE001
        return str(element.tag)


def _text_of(element: Any) -> str:
    """All text under an element, including tails of nested inline markup.

    ``itertext`` rather than ``.text``: a paragraph containing italics is
    ``<p>Growth of <italic>E. coli</italic> was measured</p>``, and ``.text``
    would return "Growth of " and silently lose the organism name -- which is
    the one thing in the sentence that matters here.
    """
    if not is_element(element):
        return ""
    return " ".join(t for t in element.itertext() if t and t.strip())


def _skipped(element: Any) -> bool:
    return _local(element) in SKIP_TAGS


def _parse_jats(
    tree: Any, root: Any, drop_refs: bool, meta: dict[str, Any],
) -> tuple[list[Part], str]:
    """Map JATS elements onto block types. Returns ([], "") if this is not JATS."""
    parts: list[Part] = []
    counts = {"headings": 0, "paragraphs": 0, "tables": 0, "captions": 0}

    title = root.find(".//{*}article-meta/{*}title-group/{*}article-title")
    if title is None:
        title = root.find(".//{*}article-title")
    if title is not None:
        text = _text_of(title)
        if text:
            parts.append(("heading", text, {"xpath": _xpath_of(tree, title),
                                            "role": "article-title"}))
            counts["headings"] += 1

    for abstract in root.findall(".//{*}abstract"):
        text = _text_of(abstract)
        if text:
            parts.append(("abstract", text, {"xpath": _xpath_of(tree, abstract)}))

    body = root.find(".//{*}body")
    if body is not None:
        _walk_body(tree, body, parts, counts, drop_refs)

    # Back matter: acknowledgements and appendices, which carry method text in
    # this corpus, plus the reference list itself when it is being kept.
    back = root.find(".//{*}back")
    if back is not None:
        _walk_body(tree, back, parts, counts, drop_refs)

    if not drop_refs:
        for ref_list in root.findall(".//{*}ref-list"):
            for ref in ref_list.findall(".//{*}ref"):
                text = _text_of(ref)
                if text:
                    parts.append(("list_item", text,
                                  {"xpath": _xpath_of(tree, ref),
                                   "section": "references"}))

    n_refs = len(root.findall(".//{*}ref"))
    meta["non_element_nodes"] = sum(
        1 for n in root.iter() if not is_element(n))
    meta.update(counts)
    meta["references_in_file"] = n_refs
    meta["references_dropped"] = n_refs if drop_refs else 0

    if not parts:
        return [], ""
    return parts, "jats"


def _walk_body(
    tree: Any, node: Any, parts: list[Part], counts: dict[str, int], drop_refs: bool,
) -> None:
    """Depth-first over a JATS body, emitting blocks in document order."""
    for element in node.iterchildren():
        if not is_element(element):
            # A comment or processing instruction. Counted nowhere and skipped
            # here, at the single point where the walk meets the tree.
            continue
        tag = _local(element)

        if tag in SKIP_TAGS:
            continue

        if tag == "sec":
            sec_title = element.find("./{*}title")
            if sec_title is not None:
                text = _text_of(sec_title)
                if text:
                    parts.append(("heading", text,
                                  {"xpath": _xpath_of(tree, sec_title)}))
                    counts["headings"] += 1
            _walk_body(tree, element, parts, counts, drop_refs)
            continue

        if tag == "title":
            continue            # already emitted by the `sec` branch above

        if tag == "p":
            text = _text_of(element)
            if text:
                parts.append(("paragraph", text, {"xpath": _xpath_of(tree, element)}))
                counts["paragraphs"] += 1
            continue

        if tag in ("table-wrap", "table"):
            _emit_table(tree, element, parts, counts)
            continue

        if tag == "fig":
            caption = element.find("./{*}caption")
            label = element.find("./{*}label")
            text = " ".join(x for x in (_text_of(label) if label is not None else "",
                                        _text_of(caption) if caption is not None else "")
                            if x)
            if text:
                parts.append(("caption", text, {"xpath": _xpath_of(tree, element),
                                                "role": "figure"}))
                counts["captions"] += 1
            continue

        if tag in ("list", "def-list"):
            for item in element.iterdescendants():
                if _local(item) in ("list-item", "def-item"):
                    text = _text_of(item)
                    if text:
                        parts.append(("list_item", text,
                                      {"xpath": _xpath_of(tree, item)}))
            continue

        # Anything else that has children is descended into; a leaf with text
        # becomes a paragraph rather than being dropped silently.
        if len(element):
            _walk_body(tree, element, parts, counts, drop_refs)
        else:
            text = _text_of(element)
            if text:
                parts.append(("paragraph", text, {"xpath": _xpath_of(tree, element)}))
                counts["paragraphs"] += 1


def _emit_table(tree: Any, element: Any, parts: list[Part], counts: dict[str, int]) -> None:
    """A table-wrap becomes a caption block and a table block.

    Separately, because the caption is prose that describes the table and the
    table is a grid. Merging them would put a sentence and a column header in
    the same linearized row.
    """
    label = element.find("./{*}label")
    caption = element.find("./{*}caption")
    caption_text = " ".join(x for x in (
        _text_of(label) if label is not None else "",
        _text_of(caption) if caption is not None else "") if x)
    if caption_text:
        parts.append(("caption", caption_text,
                      {"xpath": _xpath_of(tree, element), "role": "table"}))
        counts["captions"] += 1

    table = element if _local(element) == "table" else element.find(".//{*}table")
    if table is None:
        return
    rows: list[list[str]] = []
    for tr in table.iterdescendants():
        if _local(tr) != "tr":
            continue
        cells = [_text_of(td) for td in tr.iterchildren()
                 if _local(td) in ("td", "th")]
        if cells:
            rows.append(cells)
    if rows:
        parts.append(("table", linearize_table(rows),
                      {"xpath": _xpath_of(tree, table)}))
        counts["tables"] += 1


def _parse_generic(
    tree: Any, root: Any, drop_refs: bool, meta: dict[str, Any],
) -> list[Part]:
    """Fallback for XML that is not JATS.

    The files are JATS in practice, so this exists so that an unexpected
    file yields text and a flavour label rather than an empty document that
    looks like a broken converter.
    """
    parts: list[Part] = []
    for element in root.iter():
        if not is_element(element):
            continue
        if _skipped(element) and drop_refs:
            continue
        if len(element):
            continue                      # only leaves, to avoid duplication
        text = (element.text or "").strip()
        if text:
            parts.append(("paragraph", text, {"xpath": _xpath_of(tree, element)}))
    meta["paragraphs"] = len(parts)
    return parts


register(ImmXml(), folders=["IMM_Publication"])
