"""One test per normalization rule, plus the cases that make them tricky.

These are the tests most worth having. A normalization bug does not raise, does
not change a count, and does not show up in any aggregate -- it just quietly
mangles a few thousand words in a way nobody can see from a report.
"""

from __future__ import annotations

import pytest

from pipeline.normalize import (
    CONFIGURABLE,
    DEFAULTS,
    RULES,
    linearize_table,
    merge_counts,
    normalize_block,
)


# --- NFC -------------------------------------------------------------------


def test_nfc_composes_decomposed_umlauts():
    decomposed = "Prüfung"          # u + combining diaeresis
    out, counts = normalize_block(decomposed)
    assert out == "Prüfung"
    assert counts["nfc"] == 1
    assert len(out) == len(decomposed) - 1


def test_nfc_leaves_already_composed_text_alone():
    _, counts = normalize_block("Prüfung")
    assert counts["nfc"] == 0


# --- ligatures -------------------------------------------------------------


@pytest.mark.parametrize("lig,expanded", [
    ("ﬀ", "ff"), ("ﬁ", "fi"), ("ﬂ", "fl"),
    ("ﬃ", "ffi"), ("ﬄ", "ffl"),
])
def test_each_ligature_expands(lig, expanded):
    out, counts = normalize_block(f"a{lig}b")
    assert out == f"a{expanded}b"
    assert counts["ligatures"] == 1


def test_nfc_alone_does_not_expand_ligatures():
    """The reason a separate rule exists: NFC is canonical composition and
    leaves compatibility characters like the fi ligature untouched. If this
    ever fails, NFKC has crept in and is also rewriting superscripts."""
    import unicodedata
    assert unicodedata.normalize("NFC", "ﬁ") == "ﬁ"


# --- soft hyphen and zero width -------------------------------------------


def test_soft_hyphen_is_removed():
    out, counts = normalize_block("Staphylo­coccus")
    assert out == "Staphylococcus"
    assert counts["soft_hyphen"] == 1


@pytest.mark.parametrize("ch", ["​", "‌", "‍", "⁠", "﻿"])
def test_zero_width_characters_are_removed(ch):
    out, counts = normalize_block(f"Esche{ch}richia")
    assert out == "Escherichia"
    assert counts["soft_hyphen"] == 1


# --- de-hyphenation --------------------------------------------------------


def test_dehyphenation_joins_a_split_word():
    out, counts = normalize_block("Staphylo-\ncoccus aureus")
    assert out == "Staphylococcus aureus"
    assert counts["dehyphenate"] == 1


@pytest.mark.parametrize("conj", ["und", "oder", "bzw", "sowie", "and", "or", "nor"])
def test_dehyphenation_refuses_before_a_conjunction(conj):
    """The German elliptical compound. ``Blut- und Urinproben`` must not become
    ``Blutund``; the trailing hyphen carries the ellipsis and has to survive."""
    out, counts = normalize_block(f"Blut-\n{conj} Urinproben")
    assert out == f"Blut- {conj} Urinproben"
    assert counts["dehyphenate"] == 0


def test_dehyphenation_refuses_an_uppercase_continuation():
    """An uppercase continuation is far more often a new sentence or a proper
    noun than a split word, and joining those does more damage than leaving
    the hyphen."""
    out, counts = normalize_block("Institut-\nMikrobiologie")
    assert counts["dehyphenate"] == 0
    assert "Institut-" in out


@pytest.mark.parametrize("hyphen", ["-", "‐", "‑"])
def test_dehyphenation_handles_every_hyphen_character(hyphen):
    """PDF extraction yields all three depending on the font encoding."""
    out, _ = normalize_block(f"Resis{hyphen}\ntenz")
    assert out == "Resistenz"


def test_dehyphenation_needs_two_characters_before_the_hyphen():
    """A single letter before a break is far more likely an enumeration marker
    or a broken table cell than the first half of a word."""
    out, counts = normalize_block("a-\nbis")
    assert counts["dehyphenate"] == 0


# --- whitespace ------------------------------------------------------------


def test_collapse_whitespace_flattens_prose():
    out, counts = normalize_block("a   b\t\tc\n\n\nd")
    assert out == "a b c d"
    assert counts["collapse_ws"] > 0


@pytest.mark.parametrize("space", [" ", " ", " ", " ", " "])
def test_exotic_spaces_collapse_to_a_plain_space(space):
    out, _ = normalize_block(f"E.{space}coli")
    assert out == "E. coli"


def test_table_blocks_keep_their_newlines():
    """Rows are structure in a table block and line wrapping everywhere else."""
    out, _ = normalize_block("Stoff | CAS\nEthanol | 64-17-5", keep_newlines=True)
    assert out == "Stoff | CAS\nEthanol | 64-17-5"


def test_non_table_blocks_lose_their_newlines():
    out, _ = normalize_block("Stoff | CAS\nEthanol | 64-17-5", keep_newlines=False)
    assert "\n" not in out


# --- ordering --------------------------------------------------------------


def test_ligatures_expand_before_dehyphenation():
    """A ligature can sit either side of a line break. If de-hyphenation ran
    first it would see a word character it could not match."""
    out, counts = normalize_block("Identiﬁ-\nkation")
    assert out == "Identifikation"
    assert counts["ligatures"] == 1
    assert counts["dehyphenate"] == 1


def test_dehyphenation_runs_before_whitespace_collapsing():
    """Collapsing first would remove the newline the hyphen rule matches on,
    leaving ``Staphylo- coccus`` with a stray hyphen and a space."""
    out, _ = normalize_block("Staphylo-\n   coccus")
    assert out == "Staphylococcus"


# --- toggles ---------------------------------------------------------------


@pytest.mark.parametrize("rule", CONFIGURABLE)
def test_every_configurable_rule_can_be_switched_off(rule):
    disabled = {**DEFAULTS, rule: False}
    _, counts = normalize_block(
        "Staphylo-\ncoccus­ Identiﬁkation   Prüfung",
        enabled=disabled,
    )
    assert counts[rule] == 0


def test_surrogate_scrubbing_cannot_be_switched_off():
    """Not a style choice. A lone surrogate survives json.dumps and then raises
    UnicodeEncodeError on write, with the offending character embedded in the
    exception message -- corpus text inside a traceback."""
    out, counts = normalize_block("bad\ud800text", enabled={"surrogates": False})
    assert "\ud800" not in out
    assert counts["surrogates"] == 1


def test_output_always_encodes_to_utf8():
    """The property surrogate scrubbing exists to guarantee."""
    out, _ = normalize_block("a\ud800b\udfffc")
    out.encode("utf-8")  # must not raise


# --- plumbing --------------------------------------------------------------


def test_every_rule_reports_a_count():
    _, counts = normalize_block("anything at all")
    assert set(counts) == set(RULES)


def test_merge_counts_accumulates():
    total: dict[str, int] = {}
    merge_counts(total, {"nfc": 1, "ligatures": 2})
    merge_counts(total, {"nfc": 3})
    assert total == {"nfc": 4, "ligatures": 2}


def test_linearize_table_keeps_empty_cells():
    """A gap in a safety data sheet table is information. Dropping it silently
    shifts every column after it."""
    out = linearize_table([["Stoff", "CAS", "H-Satz"], ["Ethanol", "64-17-5", ""]])
    assert out == "Stoff | CAS | H-Satz\nEthanol | 64-17-5 | "
    assert out.count("|") == 4


def test_normalize_strips_the_result():
    out, _ = normalize_block("   padded   ")
    assert out == "padded"


# --- control characters ---------------------------------------------


def test_a_vertical_tab_between_words_becomes_a_space():
    """python-pptx renders a soft line break as U+000B; it glued two words."""
    out, counts = normalize_block("Labor\x0bIdentifikation")
    assert out == "Labor Identifikation"
    assert counts["control_chars"] == 1


def test_a_word_wrapped_at_a_vertical_tab_is_still_dehyphenated():
    out, _ = normalize_block("Staphylo-\x0bcoccus aureus")
    assert out == "Staphylococcus aureus"


def test_crlf_counts_once():
    out, counts = normalize_block("eins\r\nzwei")
    assert out == "eins zwei"
    assert counts["control_chars"] == 1


def test_other_control_characters_become_spaces():
    out, counts = normalize_block("a\x00b\x07c\x1fd\x85e")
    assert out == "a b c d e"
    assert counts["control_chars"] == 4


def test_a_table_keeps_its_rows_and_loses_its_control_characters():
    out, _ = normalize_block("A | B\x0c\nC | D", keep_newlines=True)
    assert "\x0c" not in out
    assert out.split("\n")[0] == "A | B"
    assert out.split("\n")[-1] == "C | D"


def test_tab_and_newline_are_not_touched():
    from pipeline.normalize import rule_control_chars

    assert rule_control_chars("a\tb\nc") == ("a\tb\nc", 0)
