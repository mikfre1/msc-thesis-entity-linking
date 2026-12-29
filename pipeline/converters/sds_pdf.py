"""Safety data sheets from PDF.

Library:      PyMuPDF
Keeps:        all page text in reading order; the numbered sections of the
              sheet as one block each
Drops:        running headers and footers (product name, revision date,
              "Seite x von y"), images and any text in them (no OCR)
Blocks:       one ``sds_section`` per detected numbered section, plus one
              ``paragraph`` for any text before the first section; when too
              few sections are found, one ``paragraph`` per PDF text block
Limitations:  sections are found by the heading patterns in config
              ``sds.section_patterns_*``, tried in five tiers of decreasing
              evidence. A sheet whose headings match no
              pattern falls back to paragraphs and is counted as
              ``sections_detected = 0``; a single missed heading merges that
              section into the one before it, visible as ``section_gaps``

What a safety data sheet looks like
-----------------------------------

EU sheets under REACH Annex II have sixteen numbered sections in a fixed order
-- identification, hazards, composition, first aid, ... disposal, transport,
regulatory, other. German sheets head them "ABSCHNITT 1: ...", English ones
"SECTION 1: ...", and older or non-EU sheets often just "1. ...". The section
is the natural unit here: section 2 is where hazard statements live, section 8
is exposure limits, and a recogniser or a retriever is better served by
"section 11 of this sheet" than by an arbitrary PDF block.

How headings are told apart from prose
--------------------------------------

Three rules, each closing a specific way of getting it wrong:

* **Numbers only go up**, and never past 16. A cross-reference in running text
  ("siehe Abschnitt 8") cannot reopen section 8 once section 9 has started, and
  a list numbered 1., 2., 3. inside section 4 cannot restart the count.
* **A heading starts its PDF block** -- unless its keyword is in capitals
  (ABSCHNITT, SECTION), which prose never uses. A German line that wraps so
  that "Abschnitt 8" lands at the start of a line is mid-block, and is ignored.
* **Bare numbers need more evidence.** "1. ..." is only trusted when named
  headings found nothing, it must start at 1, sit at the start of a block, and
  produce at least three sections.
* **Weaker conventions need much more.** Three further tiers -- "1 Title"
  without a dot, "1." alone with the title on the next line, and sections
  inferred from their first "n.m" subsection -- are tried only after everything
  above has failed, and need eight headings numbered upward from 1. They were
  added from measurements, not guessed.

Bundled sheets
--------------

Some PDFs hold several sheets. A section 1 after section 8 starts a new sheet
instead of being rejected, and each ``sds_section`` then carries
``locator.sheet``. Without this, the first sheet's section 16 ran to the end of
the file.

Fewer than two named sections is treated as detection failing, not as a
one-section sheet: one match is as likely to be a stray cross-reference as a
real heading.

Encryption
----------

Some sheets are encrypted with an owner password and an empty user
password. They open and extract normally. The flag comes from
``metadata["encryption"]``, not ``is_encrypted``, which PyMuPDF clears after
authenticating and which would report none of them.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from .base import Converter, Part, register

# The page-level machinery is shared with the publication converter rather than
# copied: column order, and furniture removal bounded by block size, live in
# one place.
from .imm_pdf import (
    _page_blocks,
    _reading_order,
    _strip_furniture,
    find_all_furniture,
    furniture_meta,
)

#: REACH Annex II has sixteen sections. Nothing numbered above this is a heading.
SDS_MAX_SECTION = 16

#: Named headings ("ABSCHNITT n", "SECTION n") needed before detection counts.
MIN_NAMED_SECTIONS = 2

#: Bare "n." headings needed before they are believed.
MIN_BARE_SECTIONS = 3

#: Sections the three extended tiers must find before their result is used.
#:
#: Number-then-title, number alone on its line, and subsection-derived. They
#: are weaker signals than a heading word, so the bar is high -- eight headings,
#: numbered upward from 1 -- which a list or a table does not produce by
#: accident.
MIN_EXTENDED_SECTIONS = 8

#: A section-1 heading after this section number starts a new sheet rather than
#: being rejected. Some files hold several sheets in one PDF, and without this
#: the first sheet's last section runs to the end of the file. Eight, so that a
#: cross-reference to section 1 from early in a sheet cannot start a phantom one.
RESTART_AFTER = 8

#: Heading formats the configured patterns do not cover, tried ONLY on sheets
#: where detection found nothing, and ONLY counted -- they never change output.
#:
#: Adding patterns blind would risk inventing sections in sheets without any,
#: so each hypothesis is scored first: how many undetected sheets it would take
#: to three or more sections, and how many to all sixteen, under the same rules
#: as the real detector. Only the report reads these counts.
CANDIDATE_PATTERNS: dict[str, tuple[str, str]] = {
    # "1 Bezeichnung des Stoffs" -- number, space, capital, no dot
    "num_space_Cap": (r"^\s*(\d{1,2})\s+[A-ZÄÖÜ]", "bare"),
    # "* 1 Bezeichnung" -- a leading asterisk marks a revised section
    "star_num": (r"^\s*\*\s*(\d{1,2})[.:\s]", "bare"),
    # either of the above, with or without a dot
    "star_opt_num_Cap": (r"^\s*\*?\s*(\d{1,2})\.?\s+[A-ZÄÖÜ]", "bare"),
    # the number alone on its line, the title in the next block
    "num_alone": (r"^\s*(\d{1,2})\.?\s*$", "bare"),
    # "1 - Bezeichnung", "1: Bezeichnung"
    "num_dash": (r"^\s*(\d{1,2})\s*[-–:]\s*\S", "bare"),
    # other heading words
    "other_keyword": (r"^\s*(?:RUBRIK|Rubrik|KAPITEL|Kapitel|PUNKT|Punkt)\s*(\d{1,2})",
                      "named"),
    # "ABSCHNITT1" with no space
    "keyword_glued": (r"^\s*(?:ABSCHNITT|Abschnitt|SECTION|Section)(\d{1,2})\b", "named"),
}

#: The run of characters before the first letter of a line.
_LEADING_NON_LETTERS = re.compile(r"^[^A-Za-zÀ-ɏ]*")


class SdsPdf(Converter):
    name = "sds_pdf"
    version = "0.5.0"
    library = "pymupdf"
    extensions = (".pdf",)
    role = "main"
    config_keys = (
        ("pdf", "edge_furniture"),
        ("pdf", "page_number_lines"),
        ("sds", "section_patterns_de"),
        ("sds", "section_patterns_en"),
        ("sds", "section_patterns_bare"),
        ("sds", "section_patterns_number_title"),
        ("sds", "section_patterns_number_alone"),
        ("sds", "section_patterns_subsection"),
    )

    def extract(self, path: Path, cfg: Any) -> tuple[list[Part], dict[str, Any]]:
        import pymupdf

        named = compile_patterns(
            [("de", p) for p in _setting(cfg, "section_patterns_de", [])]
            + [("en", p) for p in _setting(cfg, "section_patterns_en", [])])
        bare = compile_patterns(
            [("bare", p) for p in _setting(cfg, "section_patterns_bare", [])])
        extended = {
            tier: compile_patterns(
                [(tier, p) for p in _setting(cfg, f"section_patterns_{tier}", [])])
            for tier in ("number_title", "number_alone", "subsection")
        }

        doc = pymupdf.open(str(path))
        try:
            pages = [_page_blocks(page) for page in doc]
            sizes = [(page.rect.width, page.rect.height) for page in doc]
            images = [len(page.get_images(full=True)) for page in doc]
            encryption = (doc.metadata or {}).get("encryption")
        finally:
            doc.close()

        found = find_all_furniture(cfg, pages, sizes)
        furniture, edge = found["furniture"], found["edge"]
        fstats: Counter[str] = Counter()

        # (page, pdf block number, line index within its block, line text)
        lines: list[tuple[int, int, int, str]] = []
        # (page, pdf block number, block text) -- the fallback unit
        blocks: list[tuple[int, int, str]] = []
        stripped = 0
        for index, (page_blocks, (width, height)) in enumerate(zip(pages, sizes), 1):
            kept, removed = _strip_furniture(page_blocks, furniture, height,
                                             edge, fstats, found["numbered"],
                                             found["recurring"])
            stripped += removed
            ordered, _ = _reading_order(kept, width)
            for block in ordered:
                text = block["text"].strip()
                if not text:
                    continue
                blocks.append((index, block["number"], text))
                for li, line in enumerate(text.splitlines()):
                    if line.strip():
                        lines.append((index, block["number"], li, line))

        sections, scheme = detect_sections(lines, named, bare, extended)
        parts, preamble_chars = _build_parts(lines, blocks, sections)

        numbers = [n for _, n, _ in sections]
        runs = split_sheets(numbers)
        languages = {lang for _, _, lang in sections}
        pages_image_only = sum(
            1 for page_blocks, n in zip(pages, images)
            if n and not any(b["text"].strip() for b in page_blocks))

        diagnostics: dict[str, Any] = {
            "section_one_repeats": count_section_one_repeats(lines, named, sections),
        }
        if not sections:
            diagnostics["heading_prefix_shapes"] = heading_prefix_shapes(lines)
            diagnostics["candidate_sections"] = score_candidates(lines)

        meta: dict[str, Any] = {
            **diagnostics,
            "n_pages": len(pages),
            "sections_detected": len(sections),
            "section_scheme": scheme,
            "section_language": ("none" if not languages else
                                 "mixed" if len(languages) > 1 else
                                 next(iter(languages))),
            "first_section": numbers[0] if numbers else None,
            "last_section": numbers[-1] if numbers else None,
            # Numbers skipped inside each sheet's run: a heading that no
            # pattern caught, whose text is now inside the previous section.
            "section_gaps": sum(r[-1] - r[0] + 1 - len(r) for r in runs),
            "sheets_in_file": max(len(runs), 1) if sections else 0,
            "preamble_chars": preamble_chars,
            **furniture_meta(stripped, furniture, edge, fstats, pages),
            "encrypted": bool(encryption),
            "encrypted_and_readable": bool(encryption) and bool(blocks),
            "images": sum(images),
            "pages_with_images_no_text": pages_image_only,
            "likely_scanned": bool(pages) and pages_image_only >= len(pages) / 2,
        }
        return parts, meta


def _setting(cfg: Any, key: str, default: Any) -> Any:
    getter = getattr(cfg, "get", None)
    value = getter("sds", key, default=default) if getter else default
    return value if value is not None else default


def compile_patterns(pairs: list[tuple[str, str]]) -> list[tuple[str, re.Pattern[str]]]:
    """Compile config patterns. An invalid one is a config error, caught by
    ``Config.validate`` before a run; here it would fail every sheet."""
    return [(lang, re.compile(p)) for lang, p in pairs]


def _shouts(line: str) -> bool:
    """True if the line's first word is written in capitals (ABSCHNITT, SECTION).

    Running prose never capitalises a whole word like that, so a capitalised
    heading keyword is trusted even when it is not the first line of its PDF
    block -- which happens when a sheet is typeset tightly enough for PyMuPDF to
    merge the heading into the block above it.
    """
    words = line.split()
    if not words:
        return False
    letters = [c for c in words[0] if c.isalpha()]
    return len(letters) >= 4 and all(c.isupper() for c in letters)


def _title_follows(lines: list[tuple[int, int, int, str]], gi: int) -> bool:
    """The next line starts with a capital letter -- a section title."""
    if gi + 1 >= len(lines):
        return False
    return lines[gi + 1][3].lstrip()[:1].isupper()


def scan(
    lines: list[tuple[int, int, int, str]],
    patterns: list[tuple[str, re.Pattern[str]]],
    first_line_only: bool,
    start_at_one: bool,
    *,
    anywhere: bool = False,
    title_next: bool = False,
    restart_after: int | None = None,
) -> list[tuple[int, int, str]]:
    """Accepted headings as (line index, section number, tier or language).

    ``first_line_only``: the heading must open its PDF block. Otherwise a
    capitalised heading word is also accepted mid-block.
    ``anywhere``: position is not checked at all. Used only together with
    ``title_next`` -- a number alone on its line followed by a capitalised
    title is a heading wherever PyMuPDF happened to put the block boundary.
    ``restart_after``: a section 1 after this number starts a new sheet.
    """
    accepted: list[tuple[int, int, str]] = []
    last = 0
    for gi, (_, _, li, text) in enumerate(lines):
        for lang, rx in patterns:
            m = rx.match(text)
            if not m:
                continue
            try:
                n = int(m.group(1))
            except (IndexError, ValueError):
                break
            restart = (restart_after is not None and n == 1
                       and last >= restart_after)
            if not restart and not last < n <= SDS_MAX_SECTION:
                break                  # numbers only go up, and stop at 16
            if start_at_one and not accepted and n != 1:
                break
            if not anywhere and li != 0 and (first_line_only or not _shouts(text)):
                break                  # mid-block and not capitalised: prose
            if title_next and not _title_follows(lines, gi):
                break
            accepted.append((gi, n, lang))
            last = n
            break
    return accepted


def split_sheets(numbers: list[int]) -> list[list[int]]:
    """Section numbers split into one run per sheet, at each restart."""
    runs: list[list[int]] = []
    for n in numbers:
        if not runs or n <= runs[-1][-1]:
            runs.append([n])
        else:
            runs[-1].append(n)
    return runs


def detect_sections(
    lines: list[tuple[int, int, int, str]],
    named: list[tuple[str, re.Pattern[str]]],
    bare: list[tuple[str, re.Pattern[str]]],
    extended: dict[str, list[tuple[str, re.Pattern[str]]]] | None = None,
) -> tuple[list[tuple[int, int, str]], str]:
    """Try the tiers in order of evidence; the first that clears its bar wins.

    named          "ABSCHNITT 1", "SECTION 1"          >= 2
    bare           "1. Bezeichnung"                    >= 3, from 1, block start
    number_title   "1 Bezeichnung"                     >= 8, from 1, block start
    number_alone   "1." alone, title on the next line  >= 8, from 1, anywhere
    subsection     the first "n.1" of each section     >= 8, from 1, block start

    Every tier can restart at section 1 after section 8, for bundled PDFs.
    """
    extended = extended or {}
    tiers = [
        ("named", named, dict(first_line_only=False, start_at_one=False),
         MIN_NAMED_SECTIONS),
        ("bare", bare, dict(first_line_only=True, start_at_one=True),
         MIN_BARE_SECTIONS),
        ("number_title", extended.get("number_title", []),
         dict(first_line_only=True, start_at_one=True), MIN_EXTENDED_SECTIONS),
        ("number_alone", extended.get("number_alone", []),
         dict(first_line_only=False, start_at_one=True, anywhere=True,
              title_next=True), MIN_EXTENDED_SECTIONS),
        ("subsection", extended.get("subsection", []),
         dict(first_line_only=True, start_at_one=True), MIN_EXTENDED_SECTIONS),
    ]
    for scheme, patterns, rules, minimum in tiers:
        if not patterns:
            continue
        found = scan(lines, patterns, restart_after=RESTART_AFTER, **rules)
        if len(found) >= minimum:
            return found, scheme
    return [], "none"


def heading_prefix_shapes(lines: list[tuple[int, int, int, str]]) -> list[str]:
    """The shape of every numbered block opening in a sheet, with no letters.

    For each line that opens a PDF block and whose leading run of non-letters
    contains a digit, the shape is that run with digits masked to 9 and
    whitespace collapsed, followed by one character for the case of the first
    letter: "* 9 A", "9. A", "9 a", "9.9 A".

    It contains no letter of the document and no number from it, so it is safe
    to aggregate into a report, and it is enough to see which heading
    convention a sheet uses. Deduplicated per sheet and capped, so one long
    document cannot dominate the counts.
    """
    shapes: set[str] = set()
    for _, _, li, text in lines:
        if li != 0:
            continue
        prefix = _LEADING_NON_LETTERS.match(text).group(0)
        if not any(c.isdigit() for c in prefix) or len(prefix) > 12:
            continue
        rest = text[len(prefix):len(prefix) + 1]
        case = "A" if rest.isupper() else "a" if rest.islower() else ""
        masked = re.sub(r"\s+", " ", re.sub(r"\d", "9", prefix))
        shapes.add(masked + case)
    return sorted(shapes)[:20]


def score_candidates(lines: list[tuple[int, int, int, str]]) -> dict[str, int]:
    """Sections each candidate pattern WOULD find, under the detector's rules.

    Scored only, never applied. See CANDIDATE_PATTERNS.
    """
    scores: dict[str, int] = {}
    for name, (pattern, kind) in CANDIDATE_PATTERNS.items():
        compiled = compile_patterns([(kind, pattern)])
        bare = kind == "bare"
        scores[name] = len(scan(lines, compiled, first_line_only=bare,
                                start_at_one=bare))
    return scores


def count_section_one_repeats(
    lines: list[tuple[int, int, int, str]],
    named: list[tuple[str, re.Pattern[str]]],
    sections: list[tuple[int, int, str]],
) -> int:
    """Section-1 headings after the detected run has started.

    A PDF holding several sheets bundled together shows the numbering restart.
    The "only go up" rule would then keep section 16 of the first sheet open to
    the end of the file. Counted here so the report shows how often it happens.
    """
    if not sections:
        return 0
    first = sections[0][0]
    repeats = 0
    for gi, (_, _, li, text) in enumerate(lines):
        if gi <= first:
            continue
        for _, rx in named:
            m = rx.match(text)
            if not m:
                continue
            try:
                n = int(m.group(1))
            except (IndexError, ValueError):
                break
            if n == 1 and (li == 0 or _shouts(text)):
                repeats += 1
            break
    return repeats


def _build_parts(
    lines: list[tuple[int, int, int, str]],
    blocks: list[tuple[int, int, str]],
    sections: list[tuple[int, int, str]],
) -> tuple[list[Part], int]:
    """Sections if there are any, PDF blocks otherwise. Returns (parts, preamble chars)."""
    if not sections:
        return ([("paragraph", text, {"page": page, "pdf_block": number})
                 for page, number, text in blocks], 0)

    parts: list[Part] = []
    starts = [gi for gi, _, _ in sections]
    preamble_chars = 0

    if starts[0] > 0:
        pre = lines[:starts[0]]
        text = "\n".join(line for *_, line in pre)
        preamble_chars = len(text)
        parts.append(("paragraph", text, {"page": pre[0][0], "preamble": True}))

    sheet = 0
    previous = 0
    bundled = len(split_sheets([n for _, n, _ in sections])) > 1
    for k, (gi, n, _) in enumerate(sections):
        if k and n <= previous:
            sheet += 1                 # numbering restarted: the next sheet
        previous = n
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        chunk = lines[gi:end]
        locator = {"section": n, "page": chunk[0][0], "end_page": chunk[-1][0]}
        if bundled:
            locator["sheet"] = sheet
        parts.append(("sds_section", "\n".join(line for *_, line in chunk), locator))
    return parts, preamble_chars


register(SdsPdf(), folders=["Data Safety Sheets"])
