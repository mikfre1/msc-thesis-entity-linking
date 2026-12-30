"""Downloading the ontologies, without downloading anything.

The network is faked; what is tested is everything around it -- where files
land, what is extracted from an archive, what the version stamp says, and the
two refusals that matter (no licence key, not enough disk).
"""

from __future__ import annotations

import io
import json
import tarfile
import zipfile

import pytest

from pipeline import fetchkb as F
from pipeline.config import load_config


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(f"work_root: {(tmp_path / 'w').as_posix()}\n", encoding="utf-8")
    return load_config(p)


def _fake_taxdump(path):
    with tarfile.open(path, "w:gz") as tf:
        for name, body in (("names.dmp", "1\t|\troot\t|\t\t|\tscientific name\t|\n"),
                           ("nodes.dmp", "1\t|\t1\t|\tno rank\t|\n"),
                           ("citations.dmp", "not needed\n")):
            data = body.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def _fake_ncit(path):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Thesaurus.txt", "C1\t\t\tPCR\t\tPCR\n")
        zf.writestr("readme.txt", "ignored")


def _fake_snomed(path):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("SnomedCT/Snapshot/Terminology/sct2_Concept_Snapshot_INT_20260801.txt", "id\n")
        zf.writestr("SnomedCT/Snapshot/Terminology/sct2_Description_Snapshot-en_INT_20260801.txt", "id\n")
        zf.writestr("SnomedCT/Snapshot/Terminology/sct2_Relationship_Snapshot_INT_20260801.txt", "id\n")
        zf.writestr("SnomedCT/Full/Terminology/sct2_Concept_Full_INT_20260801.txt", "huge\n")
        zf.writestr("SnomedCT/Snapshot/Refset/Language/der2_cRefset_LanguageSnapshot-en_INT.txt", "id\n")


@pytest.fixture
def no_network(monkeypatch):
    """_download writes a prepared archive instead of fetching one."""
    seen = {}

    def fake(url, dest, api_key=None):
        seen["url"], seen["key"] = url, api_key
        if "taxdump" in url:
            _fake_taxdump(dest)
        elif "Thesaurus" in url:
            _fake_ncit(dest)
        else:
            _fake_snomed(dest)

    monkeypatch.setattr(F, "_download", fake)
    return seen


def test_ncbi_lands_where_the_default_config_looks(cfg, no_network):
    """One directory per ontology: kb/ncbi, kb/ncit, kb/snomed."""
    F.fetch_ncbi(F.kb_root(cfg))
    assert cfg.kb_path("ncbi_names") == F.kb_root(cfg) / "ncbi" / "names.dmp"
    assert cfg.kb_path("ncbi_names").is_file()
    assert (F.kb_root(cfg) / "ncbi" / "nodes.dmp").is_file()
    assert (F.kb_root(cfg) / "ncbi" / "kb_version.json").is_file()


def test_the_archive_is_deleted_but_can_be_kept(cfg, no_network):
    ncbi = F.kb_root(cfg) / "ncbi"
    F.fetch_ncbi(F.kb_root(cfg))
    assert not (ncbi / "taxdump.tar.gz").exists()
    F.fetch_ncbi(F.kb_root(cfg), force=True, keep_archive=True)
    assert (ncbi / "taxdump.tar.gz").is_file()


def test_the_version_stamp_records_the_source_and_hash(cfg, no_network):
    F.fetch_ncit(F.kb_root(cfg))
    stamp = json.loads((F.kb_root(cfg) / "ncit" / "kb_version.json").read_text(encoding="utf-8"))
    assert stamp["source_url"] == F.ncit_urls(F.NCIT_RELEASE)[0]
    assert len(stamp["archive_sha256"]) == 64
    assert stamp["kb_version"].startswith(f"ncit-{F.NCIT_RELEASE}-sha256:")


def test_a_release_moved_to_its_year_is_found_there(cfg, monkeypatch):
    """The server answers a missing file with a web page and status 200."""
    asked = []

    def fake(url, dest, api_key=None):
        asked.append(url)
        if "/archive/2026/" in url:
            _fake_ncit(dest)
        else:
            dest.write_text("<!doctype html>", encoding="utf-8")

    monkeypatch.setattr(F, "_download", fake)
    F.fetch_ncit(F.kb_root(cfg), release="26.08e")
    stamp = json.loads((F.kb_root(cfg) / "ncit" / "kb_version.json").read_text(encoding="utf-8"))
    assert asked == F.ncit_urls("26.08e") and stamp["source_url"] == asked[1]
    assert cfg.kb_present("ncit_thesaurus")


def test_an_unknown_ncit_release_is_refused(cfg, monkeypatch):
    monkeypatch.setattr(F, "_download",
                        lambda url, dest, api_key=None: dest.write_text("<!doctype html>"))
    with pytest.raises(SystemExit) as exc:
        F.fetch_ncit(F.kb_root(cfg), release="99.01a")
    assert "99.01a" in str(exc.value)
    assert not cfg.kb_present("ncit_thesaurus")


def test_the_current_ncit_release_can_be_asked_for(cfg, no_network):
    F.fetch(cfg, ["ncit"], ncit_release="latest")
    assert no_network["url"] == f"{F.NCIT_HOST}/Thesaurus.FLAT.zip"


def test_snomed_keeps_only_the_files_the_loaders_read(cfg, no_network):
    F.fetch_snomed(F.kb_root(cfg), api_key="secret")
    kept = sorted(p.name for p in (F.kb_root(cfg) / "snomed" / "Terminology").iterdir())
    assert len(kept) == 4
    assert not any("Full" in name for name in kept)
    assert cfg.kb_path("snomed_release").is_dir()


def test_the_api_key_never_reaches_disk(cfg, no_network):
    F.fetch_snomed(F.kb_root(cfg), api_key="secret-key-value")
    body = "".join(p.read_text(encoding="utf-8", errors="ignore")
                   for p in (F.kb_root(cfg) / "snomed").rglob("*") if p.is_file())
    assert "secret-key-value" not in body
    assert no_network["key"] == "secret-key-value"       # it did reach the request


def test_snomed_without_a_key_says_where_to_get_one(cfg, no_network):
    with pytest.raises(SystemExit) as exc:
        F.fetch_snomed(F.kb_root(cfg), api_key="")
    assert "uts.nlm.nih.gov" in str(exc.value) and "licensed" in str(exc.value)


def test_a_failed_snomed_download_does_not_count_as_present(cfg, no_network):
    """It leaves an empty folder; coverage --skip-missing has to skip SNOMED."""
    from pipeline.coverage import available_targets

    with pytest.raises(SystemExit):
        F.fetch_snomed(F.kb_root(cfg), api_key="")
    F.fetch_ncit(F.kb_root(cfg))
    assert (F.kb_root(cfg) / "snomed").is_dir()
    targets, skipped = available_targets(cfg)
    assert "snomed_ct" in skipped and all(onts == ["ncit"] for onts in targets.values())
    assert "snomed_ct: nothing at" in "\n".join(cfg.coverage_problems())
    assert "MISSING" in next(x for x in F.status_lines(cfg) if x.startswith("snomed"))


def test_a_second_fetch_is_a_no_op(cfg, no_network, capsys):
    F.fetch_ncit(F.kb_root(cfg))
    no_network.clear()
    F.fetch_ncit(F.kb_root(cfg))
    assert "url" not in no_network
    assert "already there" in capsys.readouterr().out


def test_fetch_refuses_when_the_disk_is_too_small(cfg, no_network, monkeypatch):
    monkeypatch.setattr(F, "_free_mb", lambda path: 100.0)
    with pytest.raises(SystemExit) as exc:
        F.fetch(cfg, ["ncbi"])
    assert "not enough space" in str(exc.value) and "larger disk" in str(exc.value)


def test_an_unknown_name_is_refused(cfg):
    with pytest.raises(SystemExit) as exc:
        F.fetch(cfg, ["wikipedia"])
    assert "wikipedia" in str(exc.value)


def test_status_lines_say_what_is_missing(cfg, no_network):
    before = "\n".join(F.status_lines(cfg))
    assert before.count("MISSING") == 3
    F.fetch(cfg, ["ncbi", "ncit"])
    after = "\n".join(F.status_lines(cfg))
    assert after.count("MISSING") == 1                   # snomed still absent
    assert "ncbi-taxonomy-" in after


def test_coverage_problems_name_the_fetch_command(cfg):
    problems = "\n".join(cfg.coverage_problems())
    assert "fetch-kb --kb ncbi" in problems
    assert "fetch-kb --kb snomed --api-key" in problems


def test_the_default_paths_are_where_fetch_writes(cfg, no_network):
    F.fetch(cfg, ["ncbi", "ncit"])
    assert cfg.kb_path("ncbi_names") == F.kb_root(cfg) / "ncbi" / "names.dmp"
    assert cfg.kb_path("ncit_thesaurus") == F.kb_root(cfg) / "ncit" / "Thesaurus.txt"


def test_a_configured_path_still_wins(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(f"work_root: {(tmp_path / 'w').as_posix()}\n"
                 f"kb:\n  ncbi_names: {(tmp_path / 'elsewhere' / 'names.dmp').as_posix()}\n",
                 encoding="utf-8")
    cfg = load_config(p)
    assert cfg.kb_path("ncbi_names").parent.name == "elsewhere"


def test_the_snomed_url_is_built_from_the_release():
    assert F.snomed_url("20260801").endswith(
        "IHTSDO2026/IHTSDO20260801/SnomedCT_InternationalRF2_PRODUCTION_20260801T120000Z.zip")
