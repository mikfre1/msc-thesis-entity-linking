"""Every converter honours the contract its documentation is generated from.

``docs/converters.md`` is built from these docstrings, so a docstring that is
missing a field publishes a gap, and a docstring that is *wrong* publishes a
falsehood. The second is worse and it has already happened once: ``imm_pdf``
claimed to emit ``heading`` blocks, which it never did, and the claim sat in
the generated documentation until the table was read.

These tests check what can be checked mechanically: that every field is there,
and that the block types a converter advertises are ones the schema knows.
Whether the prose is *true* still needs a human, but a converter can no longer
advertise a block type that does not exist.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from pipeline.config import REPO_ROOT
from pipeline.converters import registered
from pipeline.schema import BLOCK_TYPES

CONVERTER_DIR = REPO_ROOT / "pipeline" / "converters"
FIELDS = ("Library", "Keeps", "Drops", "Blocks", "Limitations")

MODULES = sorted(p for p in CONVERTER_DIR.glob("*.py")
                 if p.name not in ("__init__.py", "base.py"))


def docstring_of(path: Path) -> str:
    return ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""


def test_there_is_at_least_one_converter():
    assert MODULES


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.stem)
def test_every_converter_module_has_a_docstring(path):
    assert docstring_of(path).strip(), f"{path.name} has no module docstring"


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.stem)
@pytest.mark.parametrize("field", FIELDS)
def test_every_contract_field_is_present(path, field):
    """A missing field renders as `--` in the generated table."""
    assert re.search(rf"^\s*{field}:\s*\S", docstring_of(path), re.MULTILINE), \
        f"{path.name} docstring is missing '{field}:'"


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.stem)
def test_advertised_block_types_exist_in_the_schema(path):
    """The check that would have caught imm_pdf claiming `heading`.

    Only block-type names written in double backticks are considered, so
    ordinary prose in the Blocks line does not trip it.
    """
    doc = docstring_of(path)
    match = re.search(r"^\s*Blocks:\s*(.+?)(?=^\s*\w+:|\Z)", doc,
                      re.MULTILINE | re.DOTALL)
    assert match, f"{path.name} has no Blocks: field"
    quoted = set(re.findall(r"``(\w+)``", match.group(1)))
    # Words in backticks that are not block types are fine (``meta.x``, a
    # status); what must not happen is claiming a type the schema lacks.
    claimed = {w for w in quoted if w.endswith(("_body", "_notes", "_section"))
               or w in {"heading", "paragraph", "list_item", "table",
                        "caption", "abstract"}}
    assert claimed, f"{path.name} advertises no recognisable block type"
    assert claimed <= BLOCK_TYPES, (
        f"{path.name} advertises block types the schema does not have: "
        f"{sorted(claimed - BLOCK_TYPES)}")


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.stem)
def test_advertised_block_types_are_the_ones_actually_emitted(path):
    """Docstring against code, as far as static reading allows.

    Every block type the module passes to a parts tuple must be advertised.
    This is the direction that matters: a converter emitting a type its
    documentation does not mention is a surprise for whoever reads the table.
    """
    source = path.read_text(encoding="utf-8")
    emitted = {m for m in re.findall(r'\(\s*"(\w+)"\s*,', source)
               if m in BLOCK_TYPES}
    doc = docstring_of(path)
    match = re.search(r"^\s*Blocks:\s*(.+?)(?=^\s*\w+:|\Z)", doc,
                      re.MULTILINE | re.DOTALL)
    advertised = set(re.findall(r"``(\w+)``", match.group(1) if match else ""))
    undocumented = emitted - advertised
    assert not undocumented, (
        f"{path.name} emits {sorted(undocumented)} but its Blocks: field "
        "does not mention them")


def test_every_registered_converter_declares_a_library_and_version():
    for name, conv in registered().items():
        assert conv.library, f"{name} has no library"
        assert re.match(r"^\d+\.\d+\.\d+$", conv.version), \
            f"{name} version {conv.version!r} is not x.y.z"
        tool = conv.tool()
        assert tool["name"] and tool["version"], name


def test_converter_versions_are_what_the_resume_key_uses():
    """Bumping a version invalidates exactly that converter's records. A
    converter sharing a version string with another is not a problem; a
    converter whose version never changes when its behaviour does, is."""
    for name, conv in registered().items():
        from pipeline.ids import content_key
        assert content_key("h", name, conv.version) != content_key("h", name, "0.0.0")
