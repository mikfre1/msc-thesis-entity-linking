"""Shared fixtures. Builds the synthetic corpus once per session.

The package is importable without installation: a test run in a fresh clone
should not depend on ``pip install -e .`` having been run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BUNDLE_ROOT = Path(__file__).resolve().parent.parent
if str(BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(BUNDLE_ROOT))

from tests.make_fixtures import DEST_DEFAULT, build  # noqa: E402


@pytest.fixture(scope="session")
def corpus() -> Path:
    """The synthetic corpus tree.

    Built once and left on disk: it is committed, so a test run should not
    rewrite it and dirty the working tree unless something is actually missing.
    """
    if not (DEST_DEFAULT / "IMM_Publication" / "abstracts.jsonl").exists():
        build()
    return DEST_DEFAULT


@pytest.fixture
def work_root(tmp_path: Path) -> Path:
    d = tmp_path / "pipeline_work"
    d.mkdir()
    return d


@pytest.fixture
def config_file(tmp_path: Path, corpus: Path, work_root: Path) -> Path:
    """A minimal valid config.yaml pointing at the fixture corpus."""
    p = work_root / "config.yaml"
    p.write_text(
        f"data_root: {corpus.as_posix()}\n"
        f"work_root: {work_root.as_posix()}\n"
        "folders_in_scope: [IMM_Publication, Lecture_Slides, Data Safety Sheets]\n"
        "include_auxiliary: false\n",
        encoding="utf-8",
    )
    return p
