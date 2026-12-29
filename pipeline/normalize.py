"""Shared text normalization, applied per block before offsets are assigned.

Order matters, and it runs exactly once
---------------------------------------

Every rule here runs on a block's text *before* :func:`pipeline.schema.assemble`
computes offsets, so offsets are always offsets into the final normalized
string. Nothing downstream ever "corrects" an offset, because there is nothing
to correct: the text an offset points into is the only text that ever existed.

The consequence, stated once and recorded in : a block's text is
**not** a substring of the source file. De-hyphenation and whitespace
collapsing both change length. Traceability back to the source is
``Block.locator`` (page, slide, shape, XPath, line) and is coarse by design.

Every rule is its own function
------------------------------

Each takes text and returns ``(text, n_fired)``. Three reasons:

* each one gets a unit test that can fail on its own;
* each one can be switched off in config, so a suspect rule can be excluded
  from a run without editing code;
* the firing counts go into the report, which is the only way to tell "the
  de-hyphenation rule never fired" apart from "the de-hyphenation rule fired
  and was wrong" when you cannot look at the text.

The German hyphenation trap
---------------------------

German forms elliptical compounds: *Blut- und Urinproben* means blood samples
and urine samples, and the trailing hyphen on *Blut-* is load-bearing. A naive
"hyphen at end of line, join with the next line" rule turns that into
*Blutund*, which is not a word in any language and which no downstream
recogniser will ever match. So the rule refuses to join when the next token is
a coordinating conjunction. Same problem in English with *pre- and post-*,
hence the English conjunctions in the same set.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Callable

# --------------------------------------------------------------------------
# character classes
# --------------------------------------------------------------------------

#: Ligatures Unicode NFC does *not* expand. NFC is canonical composition, and
#: these are compatibility characters: "ﬁ" (U+FB01) stays "ﬁ" under NFC and
#: only becomes "fi" under NFKC. Running full NFKC instead would be a much
#: bigger hammer -- it also rewrites superscripts, fractions and non-breaking
#: spaces -- so the five ligatures that actually occur in PDF text are listed
#: explicitly and nothing else is touched.
LIGATURES = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "ﬅ": "st",
    "ﬆ": "st",
}
_LIGATURE_RE = re.compile("[" + "".join(LIGATURES) + "]")

#: U+00AD SOFT HYPHEN plus the zero-width family. All invisible in an editor,
#: all fatal to string matching: a soft hyphen inside "Staphylo­coccus"
#: means no dictionary lookup will ever find it, and nobody will see why.
_SOFT_HYPHEN = "­"
_ZERO_WIDTH = re.compile("[​‌‍⁠﻿]")

#: Lone surrogates. Damaged PDFs produce them; they survive json.dumps and then
#: raise UnicodeEncodeError on write -- and Python helpfully embeds the
#: offending character in the exception message, which puts corpus text inside
#: a traceback. Replacing them closes that path. U+FFFD is deliberately visible
#: in the output so the damage is countable rather than hidden.
_SURROGATE = re.compile("[\ud800-\udfff]")

#: Control characters other than tab and newline: C0, DEL, C1, and the two
#: Unicode line/paragraph separators.
#:
#: Needed for slide text: python-pptx renders a soft line
#: break inside a paragraph (``<a:br/>``) as U+000B VERTICAL TAB. It is not in
#: ``_HSPACE_RUN``, so it survived into the text glued between two words, where
#: a recogniser reads the pair as one token.
#:
#: The line-breaking ones become a newline, so de-hyphenation still sees a
#: wrapped word, and whitespace collapsing then flattens it outside tables.
#: The rest become a space. None is deleted outright: a control character
#: between two words almost always stands in for a separator.
_LINE_BREAKING_CONTROLS = re.compile(r"[\x0b\x0c\r\x85\u2028\u2029]")
_OTHER_CONTROLS = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x84\x86-\x9f]")

#: Horizontal whitespace runs, including the non-breaking space and the
#: narrow/thin spaces that PDF extractors emit between words. Written as
#: escapes on purpose: a literal non-breaking space in source is a trap for
#: whoever edits this line next.
_HSPACE_RUN = re.compile("[ \t      ]+")

#: Blank-line runs. Three or more newlines collapse to the paragraph break that
#: BLOCK_SEP already means.
_VSPACE_RUN = re.compile("\n{2,}")

#: The hyphen characters a line break can end with. PDF extraction yields all
#: of these depending on the font's encoding.
_HYPHENS = "-‐‑"

#: Coordinating words that must never be glued to a preceding hyphen.
#: German first because the safety data sheets and SOPs are German.
CONJUNCTIONS = frozenset({
    "und", "oder", "bzw", "sowie", "beziehungsweise",
    "and", "or", "nor",
})

#: end-of-line hyphenation: word part, hyphen, line break, continuation.
#:
#: The horizontal whitespace either side of the newline is not optional. PDF
#: extraction routinely leaves a trailing space before the break and indents
#: the continuation line, so a pattern anchored tight to "\n" matches in a unit
#: test and almost never in the corpus. That is the worst kind of failure here:
#: the firing count in the report comes out as a plausible small number rather
#: than as a zero anyone would investigate.
#:
#: The continuation must start lowercase -- an uppercase continuation is far
#: more likely a new sentence or a proper noun than a split word, and joining
#: those does more damage than leaving the hyphen in.
_HYPHEN_BREAK = re.compile(
    r"(\w{2,})[" + _HYPHENS + r"][ \t]*\n[ \t]*(\w+)",
    re.UNICODE,
)


# --------------------------------------------------------------------------
# rules -- each returns (text, times_fired)
# --------------------------------------------------------------------------


def rule_surrogates(text: str) -> tuple[str, int]:
    """Replace lone surrogates with U+FFFD. Always on; not configurable.

    Not a style choice: leaving them in means a run dies hours later with
    corpus text in the exception message.
    """
    out, n = _SURROGATE.subn("�", text)
    return out, n


def rule_nfc(text: str) -> tuple[str, int]:
    """Unicode NFC. Fires once per block that was not already NFC.

    Counted as 0 or 1 rather than per character: the useful question in a
    report is "how many documents arrived decomposed", not how many combining
    marks there were.
    """
    out = unicodedata.normalize("NFC", text)
    return out, int(out != text)


def rule_ligatures(text: str) -> tuple[str, int]:
    """Expand the typographic ligatures NFC leaves alone."""
    n = len(_LIGATURE_RE.findall(text))
    if not n:
        return text, 0
    return _LIGATURE_RE.sub(lambda m: LIGATURES[m.group()], text), n


def rule_soft_hyphen(text: str) -> tuple[str, int]:
    """Strip soft hyphens and zero-width characters."""
    n = text.count(_SOFT_HYPHEN)
    out = text.replace(_SOFT_HYPHEN, "")
    out, nz = _ZERO_WIDTH.subn("", out)
    return out, n + nz


def rule_control_chars(text: str) -> tuple[str, int]:
    """Line-breaking control characters to a newline, the rest to a space.

    ``\\r\\n`` counts once and becomes one newline. Runs before
    de-hyphenation, which needs to see the line break.
    """
    out = text.replace("\r\n", "\n")
    n = len(text) - len(out)
    out, nb = _LINE_BREAKING_CONTROLS.subn("\n", out)
    out, no = _OTHER_CONTROLS.subn(" ", out)
    return out, n + nb + no


def rule_dehyphenate(text: str) -> tuple[str, int]:
    """Join words split across a line break, except before a conjunction.

    ``Staphylo-\\ncoccus``      -> ``Staphylococcus``   (joined)
    ``Blut-\\nund Urinproben``  -> ``Blut-\\nund ...``  (left alone)

    The second case is the German elliptical compound. See the module
    docstring; getting this wrong produces plausible-looking garbage words that
    are very hard to spot in an aggregate report.
    """
    fired = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal fired
        head, tail = m.group(1), m.group(2)
        if not tail[:1].islower():
            return m.group(0)
        if tail.lower().rstrip(".") in CONJUNCTIONS:
            return m.group(0)
        fired += 1
        return head + tail

    return _HYPHEN_BREAK.sub(repl, text), fired


def rule_collapse_ws(text: str) -> tuple[str, int]:
    """Collapse horizontal whitespace runs and strip each line.

    Newlines survive. Table blocks need them for their row structure, and by
    the time a non-table block reaches :func:`normalize_block` its newlines have
    already been turned into spaces by ``keep_newlines=False``.
    """
    out, n = _HSPACE_RUN.subn(" ", text)
    out = "\n".join(line.strip() for line in out.split("\n"))
    out, nv = _VSPACE_RUN.subn("\n", out)
    return out, n + nv


#: name -> (function, default_enabled). The name is the config key and the
#: report label, so renaming one changes both and nothing silently diverges.
#: Order is the application order and it is not incidental: ligatures must
#: expand before de-hyphenation (a ligature can sit either side of the break),
#: and de-hyphenation must run before whitespace collapsing (it matches on the
#: newline that collapsing would otherwise have removed).
RULES: dict[str, Callable[[str], tuple[str, int]]] = {
    "surrogates": rule_surrogates,
    "nfc": rule_nfc,
    "ligatures": rule_ligatures,
    "soft_hyphen": rule_soft_hyphen,
    "control_chars": rule_control_chars,
    "dehyphenate": rule_dehyphenate,
    "collapse_ws": rule_collapse_ws,
}

#: Bumped whenever a rule is added or changes behaviour. It is part of every
#: converter's settings fingerprint, so a rule change re-converts the corpus
#: even though config.yaml does not change.
RULES_VERSION = "2"

#: ``surrogates`` is absent on purpose -- it is not a toggle. Everything else
#: can be switched off from config.yaml.
CONFIGURABLE = tuple(k for k in RULES if k != "surrogates")

DEFAULTS: dict[str, bool] = {k: True for k in RULES}


def normalize_block(
    text: str,
    enabled: dict[str, bool] | None = None,
    keep_newlines: bool = False,
) -> tuple[str, dict[str, int]]:
    """Normalize one block. Returns the text and the per-rule firing counts.

    ``keep_newlines`` is what separates a table from prose. A ``table`` block
    means rows by newline and cells by " | ", so its newlines are structure. In
    every other block a newline is a line-wrapping artefact of the source
    format and carries no information, so it becomes a space -- after
    de-hyphenation has had its look at it.
    """
    enabled = {**DEFAULTS, **(enabled or {})}
    enabled["surrogates"] = True  # not negotiable; see rule_surrogates
    counts: dict[str, int] = {}

    for name, fn in RULES.items():
        if name == "collapse_ws" and not keep_newlines:
            # Newlines become spaces first, so collapse_ws sees one flat line
            # and squeezes "word \n  word" down to a single space in one pass.
            text = text.replace("\n", " ")
        if not enabled.get(name, True):
            counts[name] = 0
            continue
        text, fired = fn(text)
        counts[name] = fired

    return text.strip(), counts


def merge_counts(total: dict[str, int], add: dict[str, int]) -> dict[str, int]:
    """Accumulate rule-firing counts across the blocks of a document."""
    for k, v in add.items():
        total[k] = total.get(k, 0) + v
    return total


def linearize_table(rows: list[list[str]]) -> str:
    """Rows of cells -> one ``table`` block body.

    Cells by " | ", rows by newline. Empty trailing cells are kept:
    a missing value in a safety data sheet table is information, and dropping
    it silently shifts every column after it.
    """
    return "\n".join(" | ".join(c.strip() for c in row) for row in rows)
