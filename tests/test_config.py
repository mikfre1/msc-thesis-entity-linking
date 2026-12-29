"""Configuration resolution, and the checks that stop a run before it starts.

The work_root tests carry the most weight. Everything the pipeline writes goes
there, document text included -- so a work_root inside the repository puts
corpus text where it could be committed.
"""

from __future__ import annotations

import pytest

from pipeline.config import (
    REPO_ROOT,
    ENV_VAR,
    ConfigError,
    load_config,
)


def write_config(path, **kw):
    lines = [f"{k}: {v}" for k, v in kw.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --- finding the file ------------------------------------------------------


def test_explicit_path_wins(config_file):
    cfg = load_config(config_file)
    assert cfg.path == config_file.resolve()


def test_environment_variable_is_used(config_file, monkeypatch):
    monkeypatch.setenv(ENV_VAR, str(config_file))
    assert load_config().path == config_file.resolve()


def test_missing_config_names_every_place_it_looked(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError) as exc:
        load_config(tmp_path / "nope.yaml")
    assert "not found" in str(exc.value)


def test_env_var_pointing_at_nothing_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "missing.yaml"))
    with pytest.raises(ConfigError) as exc:
        load_config()
    assert ENV_VAR in str(exc.value)


def test_missing_required_key_is_named(tmp_path):
    p = write_config(tmp_path / "c.yaml", data_root=str(tmp_path))
    with pytest.raises(ConfigError) as exc:
        load_config(p)
    assert "work_root" in str(exc.value)


def test_a_config_without_data_root_is_coverage_only(tmp_path):
    """A machine that has the records copied to it needs no corpus. Conversion
    then refuses with an explanation instead of crashing on a None path."""
    from pipeline.config import ConfigError as CE

    p = write_config(tmp_path / "c.yaml", work_root=str(tmp_path / "w"))
    cfg = load_config(p)
    assert cfg.coverage_only and cfg.data_root is None
    assert cfg.validate() == []
    with pytest.raises(CE) as exc:
        cfg.require_data_root("convert")
    assert "data_root" in str(exc.value) and "convert" in str(exc.value)


def test_conversion_refuses_to_run_without_a_corpus(tmp_path):
    from pipeline.config import ConfigError as CE
    from pipeline.run import run_folder

    cfg = load_config(write_config(tmp_path / "c.yaml", work_root=str(tmp_path / "w")))
    with pytest.raises(CE):
        run_folder(cfg, "Lecture_Slides", "test", progress=False)


def test_relative_paths_resolve_against_the_config_file(tmp_path):
    """One config file works wherever the command is run from."""
    (tmp_path / "corpus").mkdir()
    p = write_config(tmp_path / "c.yaml", data_root="corpus", work_root="work")
    cfg = load_config(p)
    assert cfg.data_root == (tmp_path / "corpus").resolve()
    assert cfg.work_root == (tmp_path / "work").resolve()


# --- validation ------------------------------------------------------------


def test_a_good_config_validates_clean(config_file):
    assert load_config(config_file).validate() == []


def test_missing_data_root_is_reported(tmp_path):
    p = write_config(tmp_path / "c.yaml",
                     data_root=str(tmp_path / "gone"), work_root=str(tmp_path / "w"))
    problems = load_config(p).validate()
    assert any("data_root does not exist" in x for x in problems)


def test_work_root_inside_the_repository_is_refused(tmp_path, corpus):
    """The check this module exists for."""
    p = write_config(tmp_path / "c.yaml",
                     data_root=corpus.as_posix(),
                     work_root=(REPO_ROOT / "work").as_posix())
    problems = load_config(p).validate()
    assert any("inside the code repository" in x for x in problems)
    # clean up the directory validate() created while checking writability
    import shutil
    shutil.rmtree(REPO_ROOT / "work", ignore_errors=True)


def test_work_root_inside_data_root_is_refused(tmp_path, corpus):
    """Outputs written into the corpus become inputs to the next run."""
    p = write_config(tmp_path / "c.yaml",
                     data_root=corpus.as_posix(),
                     work_root=(corpus / "work").as_posix())
    problems = load_config(p).validate()
    assert any("inside data_root" in x for x in problems)
    import shutil
    shutil.rmtree(corpus / "work", ignore_errors=True)


def test_a_misspelled_folder_in_scope_is_reported(tmp_path, corpus):
    p = tmp_path / "c.yaml"
    p.write_text(
        f"data_root: {corpus.as_posix()}\n"
        f"work_root: {(tmp_path / 'w').as_posix()}\n"
        "folders_in_scope: [Publikationen Handbuch MOL]\n",
        encoding="utf-8",
    )
    problems = load_config(p).validate()
    assert any("on-disk spelling" in x for x in problems)


def test_an_unknown_normalize_rule_is_reported(tmp_path, corpus):
    p = tmp_path / "c.yaml"
    p.write_text(
        f"data_root: {corpus.as_posix()}\n"
        f"work_root: {(tmp_path / 'w').as_posix()}\n"
        "folders_in_scope: []\n"
        "normalize: {nfc: true, dehypenate: true}\n",   # deliberate typo
        encoding="utf-8",
    )
    assert any("unknown normalize rules" in x for x in load_config(p).validate())


def test_validate_reports_every_problem_at_once(tmp_path):
    """A first run usually has two or three problems, and finding them one
    exception at a time is three round trips to the data machine."""
    p = tmp_path / "c.yaml"
    p.write_text(
        f"data_root: {(tmp_path / 'gone').as_posix()}\n"
        f"work_root: {(tmp_path / 'w').as_posix()}\n"
        "folders_in_scope: [Nope]\n"
        "normalize: {bogus: true}\n",
        encoding="utf-8",
    )
    assert len(load_config(p).validate()) >= 2


# --- settings --------------------------------------------------------------


def test_defaults_fill_in_for_a_partial_config(config_file):
    """An old config.yaml keeps working when a new setting is added."""
    cfg = load_config(config_file)
    assert cfg.get("langid", "min_chars") == 50
    assert cfg.get("link", "nil_threshold") == 0.5
    assert cfg.get("sample", "seed") == 13


def test_file_values_override_defaults(tmp_path, corpus):
    p = tmp_path / "c.yaml"
    p.write_text(
        f"data_root: {corpus.as_posix()}\n"
        f"work_root: {(tmp_path / 'w').as_posix()}\n"
        "langid: {min_chars: 25}\n",
        encoding="utf-8",
    )
    assert load_config(p).get("langid", "min_chars") == 25


def test_auxiliary_is_excluded_by_default(config_file):
    assert load_config(config_file).include_auxiliary is False


def test_work_directory_layout(config_file):
    cfg = load_config(config_file)
    cfg.ensure_dirs()
    assert cfg.records_dir.is_dir()
    assert cfg.reports_dir.is_dir()
    assert cfg.manifest_path.parent.is_dir()
    assert cfg.records_dir.is_relative_to(cfg.work_root)


# --- layout warnings -------------------------------------------------------


# --- paths ------------------------------------------------------------------


def test_is_within_does_not_confuse_a_sibling_with_a_prefix_name():
    """``pipeline_work`` starts with ``pipeline``, so a string prefix test
    calls a sibling directory a child -- and a check that cries wolf on the
    right answer is worse than no check.
    """
    from pathlib import Path

    from pipeline.config import is_within

    repo = Path("/x/deploy/pipeline")
    assert not is_within(Path("/x/deploy/pipeline_work"), repo)
    assert not is_within(Path("/x/deploy/pipeline_backup"), repo)
    assert is_within(Path("/x/deploy/pipeline/tests"), repo)
    assert is_within(repo, repo)


def test_is_within_resolves_dot_dot_traversal():
    """A work_root written with .. must not sneak inside the repository."""
    from pipeline.config import REPO_ROOT, is_within

    assert is_within(REPO_ROOT / "pipeline" / ".." / "tests", REPO_ROOT)


# --- partial configurations ---------------------------------------------------


def test_a_config_listing_old_rules_still_gets_new_ones(tmp_path, corpus):
    """A config.yaml that lists some rules still gets the others: had the list
    replaced the defaults, a new rule would be neither reported nor part of
    the resume key."""
    p = tmp_path / "c.yaml"
    p.write_text(
        f"data_root: {corpus.as_posix()}\n"
        f"work_root: {(tmp_path / 'w').as_posix()}\n"
        "normalize: {nfc: true, dehyphenate: false}\n",
        encoding="utf-8",
    )
    rules = load_config(p).normalize_rules
    assert rules["control_chars"] is True       # the default fills in
    assert rules["dehyphenate"] is False        # the file still wins


def test_a_rule_change_changes_every_resume_key(config_file, monkeypatch):
    from pipeline import normalize
    from pipeline.converters import registered

    cfg = load_config(config_file)
    before = {n: c.settings_fingerprint(cfg) for n, c in registered().items()}
    monkeypatch.setattr(normalize, "RULES_VERSION", "test-next")
    after = {n: c.settings_fingerprint(cfg) for n, c in registered().items()}
    assert all(before[n] != after[n] for n in before)
