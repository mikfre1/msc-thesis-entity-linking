"""The command line: refusals are one clear message, never a traceback, and no
step reports success over nothing."""

from __future__ import annotations

import pytest

from pipeline.__main__ import main
from pipeline.config import REPO_ROOT


@pytest.mark.parametrize("step, first", [
    ("language", "convert"), ("stats", "convert"), ("ner", "convert"),
    ("coverage", "ner"), ("link-corpus", "ner")])
def test_a_step_without_its_input_names_the_step_to_run_first(config_file, capsys, step, first):
    assert main(["--config", str(config_file), step]) == 2
    assert f"run the {first} step first" in capsys.readouterr().err


def test_a_refused_work_root_is_not_created(tmp_path, corpus, capsys):
    inside = REPO_ROOT / "never_created"
    p = tmp_path / "c.yaml"
    p.write_text(f"data_root: {corpus.as_posix()}\nwork_root: {inside.as_posix()}\n",
                 encoding="utf-8")
    assert main(["--config", str(p), "convert"]) == 2
    assert "inside the code repository" in capsys.readouterr().err
    assert not inside.exists()


def test_a_missing_corpus_leaves_no_work_root_behind(tmp_path, capsys):
    p = tmp_path / "c.yaml"
    p.write_text("data_root: gone\nwork_root: w\n", encoding="utf-8")
    assert main(["--config", str(p), "convert"]) == 2
    assert "data_root does not exist" in capsys.readouterr().err
    assert not (tmp_path / "w").exists()
