"""The PPTX converter.

The deck in tests/fixtures was built to contain every case this converter has
to survive: shapes added out of reading order, a group shape, a table, speaker
notes, an image-only slide, and an empty slide.
"""

from __future__ import annotations

import pytest

from pipeline.config import DEFAULTS
from pipeline.converters import route
from pipeline.converters.slides_pptx import band_sort
from pipeline.schema import validate_record


class Cfg:
    """A config stand-in, so these tests do not need a config.yaml on disk."""

    def __init__(self, **overrides):
        self.overrides = overrides

    normalize_rules = DEFAULTS["normalize"]

    def get(self, *keys, default=None):
        if keys[:1] == ("slides",) and keys[1] in self.overrides:
            return self.overrides[keys[1]]
        node = DEFAULTS
        for k in keys:
            if isinstance(node, dict) and k in node:
                node = node[k]
            else:
                return default
        return node


@pytest.fixture
def deck(corpus):
    return corpus / "Lecture_Slides" / "deck_mixed.pptx"


def convert(deck, **overrides):
    return route("Lecture_Slides", ".pptx").convert(
        path=deck, folder="Lecture_Slides", rel_path="deck_mixed.pptx",
        cfg=Cfg(**overrides), bundle_version="test", source_hash="h",
    )


def body_of(rec, slide):
    for b in rec.blocks:
        if b.type == "slide_body" and b.locator.get("slide") == slide:
            return b.text_of(rec.text)
    return ""


# --- the basics ------------------------------------------------------------


def test_converter_is_routed_for_lecture_slides():
    assert route("Lecture_Slides", ".pptx").name == "slides_pptx"
    assert route("Lecture_Slides", ".pdf") is None      # policy, not capability
    assert route("Data Safety Sheets", ".pptx") is None


def test_record_passes_every_invariant(deck):
    assert validate_record(convert(deck)) == []


def test_tool_metadata_names_the_library(deck):
    rec = convert(deck)
    assert rec.tool["name"] == "python-pptx"
    assert rec.tool["version"][0].isdigit()
    assert rec.converter == "slides_pptx"


# --- reading order ---------------------------------------------------------


def test_title_comes_first_even_when_it_is_not_first_in_the_file(deck):
    """A title typed last is last in the XML. It is still the title."""
    assert body_of(deck and convert(deck), 1).startswith("Antibiotikaresistenz")


def test_shapes_are_ordered_by_position_not_document_order(deck):
    """Slide 1's boxes were added bottom-right, bottom-left, title, body."""
    text = body_of(convert(deck), 1)
    positions = [text.index(s) for s in
                 ("Antibiotikaresistenz", "Susceptibility", "Dritter", "Vierter")]
    assert positions == sorted(positions)


def test_the_title_is_not_repeated_in_the_body(deck):
    """It is emitted first AND removed from the geometric stream; a deck whose
    title box sits below its content would otherwise carry it twice."""
    text = body_of(convert(deck), 1)
    assert text.count("Antibiotikaresistenz im Ueberblick") == 1


def test_band_sort_keeps_side_by_side_columns_together():
    """The failure this exists to prevent: a plain (top, left) sort interleaves
    two columns line by line, turning a two-column slide into alternating
    fragments. Tops differ slightly, as they always do in a real deck."""
    tol = 100_000
    items = [
        (1_000_000, 500_000, 0, "left-1"),
        (1_020_000, 5_000_000, 1, "right-1"),
        (2_000_000, 520_000, 2, "left-2"),
        (2_010_000, 5_010_000, 3, "right-2"),
    ]
    assert [t for *_, t in band_sort(items, tol)] == [
        "left-1", "right-1", "left-2", "right-2"]


def test_band_sort_does_not_let_a_diagonal_run_collapse_into_one_band():
    """A band extends from the shape that OPENED it, not from a running maximum.

    The staircase below is the case that separates the two. Each shape is 90
    below the last, inside a tolerance of 100, and each is further left.

      anchored (what this does)   a and b share a band; c opens a new one at
                                  180 because 180 - 0 > 100. Two bands, each
                                  sorted left to right -> b a | d c
      running maximum (the bug)   every shape is within 100 of the previous, so
                                  all four collapse into one band and sort
                                  purely by left -> d c b a, i.e. a slide read
                                  bottom-up.
    """
    tol = 100
    items = [(0, 900, 0, "a"), (90, 800, 1, "b"), (180, 700, 2, "c"),
             (270, 600, 3, "d")]
    result = [t for *_, t in band_sort(items, tol)]
    assert result == ["b", "a", "d", "c"]
    assert result != ["d", "c", "b", "a"], "bands grew from a running maximum"


def test_band_sort_is_deterministic_for_identical_positions():
    """Two shapes at exactly the same point must not swap between runs; the
    sequence number is the tie-break that makes the sort total."""
    items = [(5, 5, 0, "first"), (5, 5, 1, "second")]
    assert [t for *_, t in band_sort(items, 10)] == ["first", "second"]
    assert [t for *_, t in band_sort(list(reversed(items)), 10)] == ["first", "second"]


def test_band_sort_handles_an_empty_slide():
    assert band_sort([], 100) == []


# --- groups ----------------------------------------------------------------


def test_text_inside_a_group_shape_is_extracted(deck):
    """Real decks nest shapes in groups, and text inside one is invisible to a
    converter that only iterates the top level."""
    text = body_of(convert(deck), 2)
    assert "Beta-Laktamasen" in text
    assert "Effluxpumpen" in text


def test_groups_are_counted(deck):
    assert convert(deck).meta["groups"] == 1


def test_group_children_keep_their_internal_order(deck):
    text = body_of(convert(deck), 2)
    assert text.index("Beta-Laktamasen") < text.index("Effluxpumpen")


# --- notes -----------------------------------------------------------------


def test_speaker_notes_become_their_own_block(deck):
    rec = convert(deck)
    notes = [b for b in rec.blocks if b.type == "slide_notes"]
    assert len(notes) == 1
    assert notes[0].locator == {"slide": 2, "kind": "notes"}
    assert "Sprechernotiz" in notes[0].text_of(rec.text)


def test_slides_without_notes_produce_no_notes_block(deck):
    rec = convert(deck)
    assert rec.meta["slides_with_notes"] == 1
    assert sum(1 for b in rec.blocks if b.type == "slide_notes") == 1


def test_notes_are_not_mixed_into_the_body(deck):
    assert "Sprechernotiz" not in body_of(convert(deck), 2)


# --- tables ----------------------------------------------------------------


def test_table_cells_are_linearized_into_the_slide_body(deck):
    text = body_of(convert(deck), 3)
    assert "Stamm | Substanz | MHK" in text


def test_table_rows_stay_separated_after_whitespace_collapsing(deck):
    """slide_body is not a `table` block, so its newlines collapse to spaces.
    A MIC table flattened that way reads "... MHK E. coli | Ampicillin ...",
    where "MHK E. coli" is a false span on exactly the label that matters most.
    Two pipes survive collapsing and cannot be confused with a cell boundary."""
    text = body_of(convert(deck), 3)
    assert "MHK || E. coli" in text
    assert "MHK E. coli" not in text


def test_tables_as_blocks_emits_a_real_table_block(deck):
    """The opt-out: proper row structure at the cost of one block per table."""
    rec = convert(deck, tables_as_blocks=True)
    tables = [b for b in rec.blocks if b.type == "table"]
    assert len(tables) == 1
    body = tables[0].text_of(rec.text)
    assert body == ("Stamm | Substanz | MHK\n"
                    "E. coli | Ampicillin | 8\n"
                    "S. aureus | Ampicillin | 0.5")
    assert validate_record(rec) == []


def test_table_text_is_not_duplicated_when_tables_are_blocks(deck):
    rec = convert(deck, tables_as_blocks=True)
    assert rec.text.count("S. aureus") == 1


# --- media, empty slides ---------------------------------------------------


def test_images_are_counted_never_read(deck):
    """OCR is out of scope. An image contributes to a count and nothing else."""
    meta = convert(deck).meta
    assert meta["media_total"] == 1
    assert meta["media_per_slide"] == [0, 0, 0, 1, 0]


def test_an_image_only_slide_produces_no_block(deck):
    rec = convert(deck)
    assert not any(b.locator.get("slide") == 4 for b in rec.blocks)


def test_an_empty_slide_produces_no_block(deck):
    rec = convert(deck)
    assert not any(b.locator.get("slide") == 5 for b in rec.blocks)


def test_slide_counts_reconcile(deck):
    meta = convert(deck).meta
    assert meta["n_slides"] == 5
    assert meta["slides_with_text"] == 3
    assert meta["slides_empty"] == 2
    assert meta["slides_with_text"] + meta["slides_empty"] == meta["n_slides"]


def test_locators_point_at_real_slide_numbers(deck):
    rec = convert(deck)
    slides = {b.locator["slide"] for b in rec.blocks}
    assert slides <= set(range(1, rec.meta["n_slides"] + 1))
    assert min(slides) >= 1     # one-based, as PowerPoint numbers them


# --- failure modes ---------------------------------------------------------


def test_a_deck_with_no_text_at_all_is_empty_not_an_error(tmp_path):
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    prs.slides.add_slide(prs.slide_layouts[6])
    p = tmp_path / "blank.pptx"
    prs.save(str(p))

    rec = route("Lecture_Slides", ".pptx").convert(
        path=p, folder="Lecture_Slides", rel_path="blank.pptx",
        cfg=Cfg(), bundle_version="test", source_hash="h")
    assert rec.status == "empty"
    assert rec.text == ""
    assert rec.error_class is None
    assert rec.meta["n_slides"] == 1


def test_a_corrupt_file_becomes_an_error_record_not_an_exception(tmp_path):
    """A batch of decks must not die on one bad file."""
    p = tmp_path / "broken.pptx"
    p.write_bytes(b"this is not a zip archive")

    rec = route("Lecture_Slides", ".pptx").convert(
        path=p, folder="Lecture_Slides", rel_path="broken.pptx",
        cfg=Cfg(), bundle_version="test", source_hash="h")
    assert rec.status == "error"
    assert rec.error_class
    assert "broken.pptx" not in rec.meta["error_stem"]


def test_the_legacy_ppt_is_not_routed_here(corpus):
    """Legacy binaries: conversion is out of scope."""
    assert route("Lecture_Slides", ".ppt") is None


# --- determinism -----------------------------------------------------------


def test_conversion_is_deterministic(deck):
    """Invariant 4. Two runs must produce identical bytes, or the resume check
    re-converts everything and the output hash means nothing."""
    assert convert(deck).to_json() == convert(deck).to_json()


# --- notes diagnostics -----------------------------------------------------
#
# "Slides with notes" can mean a notes part, or notes with text. These pin the
# distinction, so the report can answer which one it counts.


def _deck_with_notes_variants(tmp_path):
    """A deck holding all three notes states, which is what the corpus has.

    slide 1  no notes part at all
    slide 2  notes part with real text
    slide 3  notes part that exists and is EMPTY -- PowerPoint creates one when
             the user clicks into the notes pane and types nothing
    """
    from pptx import Presentation

    prs = Presentation()
    blank = prs.slide_layouts[6]
    for _ in range(3):
        prs.slides.add_slide(blank)
    slides = list(prs.slides)
    slides[1].notes_slide.notes_text_frame.text = "Hier die Resistenzlage erwaehnen."
    slides[2].notes_slide.notes_text_frame.text = "   "      # whitespace only
    p = tmp_path / "notes.pptx"
    prs.save(str(p))
    return p


def test_an_empty_notes_part_is_not_a_slide_with_notes(tmp_path):
    """A notes part existing is not the
    same claim as a slide carrying speaker notes, and only the second belongs
    in a Data chapter."""
    rec = route("Lecture_Slides", ".pptx").convert(
        path=_deck_with_notes_variants(tmp_path), folder="Lecture_Slides",
        rel_path="notes.pptx", cfg=Cfg(), bundle_version="t", source_hash="h")
    assert rec.meta["slides_with_notes"] == 1
    assert rec.meta["notes_parts_present"] == 2
    assert rec.meta["notes_parts_empty"] == 1


def test_only_slides_with_real_notes_get_a_notes_block(tmp_path):
    rec = route("Lecture_Slides", ".pptx").convert(
        path=_deck_with_notes_variants(tmp_path), folder="Lecture_Slides",
        rel_path="notes.pptx", cfg=Cfg(), bundle_version="t", source_hash="h")
    notes_blocks = [b for b in rec.blocks if b.type == "slide_notes"]
    assert len(notes_blocks) == 1
    assert notes_blocks[0].locator["slide"] == 2


def test_nothing_is_recovered_when_notes_live_where_they_should(tmp_path):
    """The ordinary case: notes in the notes placeholder, nothing to recover.

    The counter must stay at zero for a normal deck.
    """
    rec = route("Lecture_Slides", ".pptx").convert(
        path=_deck_with_notes_variants(tmp_path), folder="Lecture_Slides",
        rel_path="notes.pptx", cfg=Cfg(), bundle_version="t", source_hash="h")
    assert rec.meta["notes_recovered_outside_placeholder"] == 0


def test_reading_notes_does_not_create_a_notes_part(tmp_path):
    """python-pptx CREATES the part when you touch `.notes_slide`. Doing that
    would make every slide look like it has notes -- which is one way a
    count could come out far too high."""
    from pptx import Presentation

    prs = Presentation()
    prs.slides.add_slide(prs.slide_layouts[6])
    p = tmp_path / "nonotes.pptx"
    prs.save(str(p))

    rec = route("Lecture_Slides", ".pptx").convert(
        path=p, folder="Lecture_Slides", rel_path="nonotes.pptx",
        cfg=Cfg(), bundle_version="t", source_hash="h")
    assert rec.meta["notes_parts_present"] == 0
    assert rec.meta["slides_with_notes"] == 0


# --- media reconciliation --------------------------------------------------


def test_media_files_and_media_shapes_are_different_questions(deck):
    """Shapes and files are different counts: one logo on forty slides is one
    file and forty shapes. The converter reports both."""
    meta = convert(deck).meta
    assert meta["media_files_in_archive"] >= 1
    assert meta["media_total"] >= 1


def test_media_file_count_reads_only_the_archive_index(deck, monkeypatch):
    """Counted from the ZIP central directory, decompressing nothing.

    Scoped to ``_media_files_in_archive`` on purpose. python-pptx *does* read
    media members when it opens a presentation -- it loads them as image parts,
    which is how ``shape_type == PICTURE`` is knowable at all. That is the
    library's business and not something this converter controls. What is in
    scope is that our own counting adds no reads of its own, and that no image
    byte is ever interpreted: media is counted, never decoded, and OCR stays
    out of scope.
    """
    import zipfile

    from pipeline.converters.slides_pptx import _media_files_in_archive

    real_read = zipfile.ZipFile.read

    def guard(self, *a, **kw):
        raise AssertionError("_media_files_in_archive decompressed a member")

    monkeypatch.setattr(zipfile.ZipFile, "read", guard)
    assert _media_files_in_archive(deck) >= 1


def test_media_count_survives_a_file_that_is_not_a_zip(tmp_path):
    from pipeline.converters.slides_pptx import _media_files_in_archive

    p = tmp_path / "bad.pptx"
    p.write_bytes(b"not a zip")
    assert _media_files_in_archive(p) == -1


# --- notes recovered from outside the placeholder --------------------------
#
# A slide's notes part can exist with an empty notes placeholder and carry the
# text elsewhere.


def _deck_with_notes_in_the_wrong_box(tmp_path):
    """A notes slide whose text is in an added textbox, not the placeholder."""
    from pptx import Presentation
    from pptx.oxml.shapes.autoshape import CT_Shape
    from pptx.shapes.autoshape import Shape
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    notes = slide.notes_slide
    notes.notes_text_frame.text = ""          # placeholder deliberately empty

    # NotesSlideShapes has no public add_textbox -- python-pptx does not expect
    # anyone to put a shape on a notes slide, which is precisely why the two
    # real decks that do so were being missed.
    sp = CT_Shape.new_textbox_sp(99, "StrayNote", Inches(1), Inches(1),
                                 Inches(4), Inches(1))
    notes.shapes._spTree.append(sp)
    Shape(sp, None).text_frame.text = "Auf die Bouillon-Mikrodilution verweisen."

    p = tmp_path / "strays.pptx"
    prs.save(str(p))
    return p


def test_notes_outside_the_placeholder_are_recovered(tmp_path):
    rec = route("Lecture_Slides", ".pptx").convert(
        path=_deck_with_notes_in_the_wrong_box(tmp_path), folder="Lecture_Slides",
        rel_path="strays.pptx", cfg=Cfg(), bundle_version="t", source_hash="h")
    assert rec.meta["slides_with_notes"] == 1
    assert rec.meta["notes_recovered_outside_placeholder"] == 1
    notes = [b for b in rec.blocks if b.type == "slide_notes"]
    assert len(notes) == 1
    assert "Bouillon-Mikrodilution" in notes[0].text_of(rec.text)


def test_notes_slide_furniture_is_not_mistaken_for_a_note(tmp_path):
    """Every notes slide carries a slide image, a date, a footer, a page
    number. Appending "17.09.2026" to a document would be worse than the two
    missing notes it set out to fix, and invisible in any aggregate."""
    from pipeline.converters.slides_pptx import _recover_notes_text

    class FakePlaceholderFormat:
        def __init__(self, type_): self.type = type_

    class FakeFrame:
        def __init__(self, text): self.text = text

    class FakeShape:
        has_text_frame = True
        def __init__(self, text, ph=None):
            self.text_frame = FakeFrame(text)
            self.is_placeholder = ph is not None
            self.placeholder_format = FakePlaceholderFormat(ph)

    class FakeNotesSlide:
        def __init__(self, shapes): self.shapes = shapes

    from pptx.enum.shapes import PP_PLACEHOLDER

    slide = FakeNotesSlide([
        FakeShape("17.09.2026", PP_PLACEHOLDER.DATE),
        FakeShape("Institut fuer Medizinische Mikrobiologie", PP_PLACEHOLDER.FOOTER),
        FakeShape("12", PP_PLACEHOLDER.SLIDE_NUMBER),
        FakeShape("7"),                       # bare number, unplaceheld
    ])
    assert _recover_notes_text(slide) == ""


def test_recovery_keeps_a_real_note_that_shares_a_slide_with_furniture():
    from pipeline.converters.slides_pptx import _recover_notes_text
    from pptx.enum.shapes import PP_PLACEHOLDER

    class FakeFrame:
        def __init__(self, text): self.text = text

    class FakePF:
        def __init__(self, t): self.type = t

    class FakeShape:
        has_text_frame = True
        def __init__(self, text, ph=None):
            self.text_frame = FakeFrame(text)
            self.is_placeholder = ph is not None
            self.placeholder_format = FakePF(ph)

    class FakeNotesSlide:
        def __init__(self, shapes): self.shapes = shapes

    slide = FakeNotesSlide([
        FakeShape("17.09.2026", PP_PLACEHOLDER.DATE),
        FakeShape("Resistenzlage hier erwaehnen."),
        FakeShape("12", PP_PLACEHOLDER.SLIDE_NUMBER),
    ])
    assert _recover_notes_text(slide) == "Resistenzlage hier erwaehnen."


# --- media reconciliation --------------------------------------------------


def test_both_media_file_predicates_are_reported(deck):
    """Media files under ppt/media/, and any file with a media extension
    anywhere: both are reported."""
    meta = convert(deck).meta
    assert meta["media_files_any_extension"] >= meta["media_files_in_archive"]


def test_the_any_extension_predicate_matches_asset_profile_s_set():
    """Same extensions, so the reconciliation is exact rather than close."""
    from pipeline.converters.slides_pptx import MEDIA_EXTENSIONS

    august = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".emf", ".wmf",
              ".svg", ".mp4", ".wmv", ".avi", ".m4v", ".mov", ".wav", ".mp3"}
    assert MEDIA_EXTENSIONS == august
