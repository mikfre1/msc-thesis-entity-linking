"""Download the ontologies: NCIt for the linking, and NCBI Taxonomy and SNOMED CT
for the coverage study.

    python -m pipeline fetch-kb                       # NCIt (public), release NCIT_RELEASE
    python -m pipeline fetch-kb --ncit-release latest # NCIt, the current release
    python -m pipeline fetch-kb --kb ncbi             # NCBI Taxonomy (public)
    python -m pipeline fetch-kb --kb snomed --api-key ...   # needs a UMLS licence

Files land in the work directory, in the layout the loaders expect, so a
config.yaml that says nothing about ``kb:`` finds them:

    <work_root>/kb/ncbi/names.dmp       NCBI Taxonomy (also nodes.dmp)
    <work_root>/kb/ncit/Thesaurus.txt   NCI Thesaurus, flat distribution
    <work_root>/kb/snomed/Terminology/  SNOMED CT, the four Snapshot files used

One directory per ontology, each with its own kb_version.json. NCBI's taxdump
is a flat set of .dmp files with no directory of its own, so it gets one here
-- three ontologies that look alike are easier to check than two that do and
one that does not.

Each directory gets a ``kb_version.json`` recording the release, the source
URL, the download date and the archive's sha256. That file is what makes a
concept id interpretable later: an SCTID or a taxid means nothing without the
release it came from, and every report prints these versions.

Licences
--------

* **NCBI Taxonomy** -- public domain, no account.
* **NCI Thesaurus** -- public, no account.
* **SNOMED CT** -- licensed. Needs an active UMLS Metathesaurus License and
  the API key from https://uts.nlm.nih.gov/uts/profile, passed as
  ``--api-key`` or ``UTS_API_KEY``. The key is never written to disk, never
  printed and never recorded in ``kb_version.json``. The release itself must
  not enter version control or leave institute storage.

Only the four Snapshot files the loaders read are kept (concepts,
English descriptions, relationships for the Is-a hierarchy, and the language
refset), so ``kb/snomed`` stays around 600 MB rather than several GB.

Downloads resume nothing: a partial file is deleted and re-fetched. Anything
already present is left alone unless ``--force`` is given.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import date
from pathlib import Path
from typing import Any, Iterable

NCBI_URL = "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz"
NCBI_MEMBERS = ("names.dmp", "nodes.dmp")

NCIT_HOST = "https://evs.nci.nih.gov/ftp1/NCI_Thesaurus"
NCIT_MEMBER = "Thesaurus.txt"
#: The NCIt release downloaded by default, fixed so that two runs link to the
#: same concepts. The thesis used the build that was current on 2026-09-20
#: (213,083 concepts, archive sha256 621eaf229a1351ad...), which NCI's archive
#: does not hold; this is the nearest archived release that has every one of
#: its concepts. "latest" downloads the current release instead.
NCIT_RELEASE = "26.08e"
#: sha256 of that release's archive.
NCIT_SHA256 = "645ad414c3a0b6ceecda66e132ca66055c15608f39508597c23a3a94b38309da"

#: SNOMED CT International, monthly on the 1st. Bumping this is a version
#: change: every SCTID is only interpretable against a named release.
SNOMED_RELEASE = "20260801"
SNOMED_HOST = "https://download.nlm.nih.gov/umls/kss"
UTS_GATEWAY = "https://uts-ws.nlm.nih.gov/download"
SNOMED_MEMBERS = ("sct2_Concept_Snapshot", "sct2_Description_Snapshot-en",
                  "sct2_Relationship_Snapshot", "der2_cRefset_LanguageSnapshot-en")

KNOWN = ("ncbi", "ncit", "snomed")

#: Rough download sizes, so a run on a full disk fails before it starts.
APPROX_MB = {"ncbi": 70, "ncit": 30, "snomed": 900}


def kb_root(cfg: Any) -> Path:
    return Path(cfg.work_root) / "kb"


def ncit_urls(release: str) -> list[str]:
    """Where a release may be, in the order tried. NCI keeps the releases of
    the current year directly under archive/ and moves them to archive/<year>/
    afterwards."""
    if release == "latest":
        return [f"{NCIT_HOST}/Thesaurus.FLAT.zip"]
    name = f"{release}_Release/Thesaurus_{release}.FLAT.zip"
    return [f"{NCIT_HOST}/archive/{name}", f"{NCIT_HOST}/archive/20{release[:2]}/{name}"]


def snomed_url(release: str) -> str:
    name = f"SnomedCT_InternationalRF2_PRODUCTION_{release}T120000Z.zip"
    return f"{SNOMED_HOST}/IHTSDO{release[:4]}/IHTSDO{release}/{name}"


# --------------------------------------------------------------------------
# plumbing
# --------------------------------------------------------------------------


def _free_mb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e6


def _download(url: str, dest: Path, api_key: str | None = None) -> None:
    """Straight to disk, with progress. A failed download leaves nothing behind.

    With ``api_key`` the request goes through the UTS gateway, which
    authenticates by key in the query string -- the only form it accepts. The
    key is therefore kept out of everything printed.
    """
    shown = url
    if api_key:
        url = (f"{UTS_GATEWAY}?url={urllib.parse.quote(url, safe=':/')}"
               f"&apiKey={urllib.parse.quote(api_key)}")
    print(f"  downloading {shown}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url) as response, tmp.open("wb") as fh:
            total = int(response.headers.get("Content-Length", 0))
            done = 0
            while chunk := response.read(1 << 20):
                fh.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
            print()
    except urllib.error.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        if api_key and exc.code in (401, 403):
            raise SystemExit(
                f"UTS rejected the API key (HTTP {exc.code}). Check that the key on "
                "https://uts.nlm.nih.gov/uts/profile is current and the UMLS licence "
                "is active.") from exc
        if exc.code == 404:
            raise SystemExit(f"not found: {shown}") from exc
        raise
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stamp(directory: Path, name: str, version: str, url: str, digest: str,
           note: str = "") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"kb_name": name, "kb_version": version, "source_url": url,
               "downloaded": date.today().isoformat(), "archive_sha256": digest}
    if note:
        payload["note"] = note
    (directory / "kb_version.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# the three
# --------------------------------------------------------------------------


def fetch_ncbi(root: Path, force: bool = False, keep_archive: bool = False) -> Path:
    directory = root / "ncbi"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "names.dmp"
    if target.is_file() and not force:
        print(f"  names.dmp already there ({target.stat().st_size / 1e6:.0f} MB); "
              "--force to re-download")
        return target
    archive = directory / "taxdump.tar.gz"
    _download(NCBI_URL, archive)
    digest = _sha256(archive)
    with tarfile.open(archive) as tf:
        for member in NCBI_MEMBERS:
            with tf.extractfile(member) as src, (directory / member).open("wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"  extracted {member}  "
                  f"({(directory / member).stat().st_size / 1e6:.0f} MB)")
    # NCBI regenerates taxdump daily and publishes no stable checksum, so the
    # observed hash is the version.
    _stamp(directory, "NCBI Taxonomy",
           f"ncbi-taxonomy-{date.today().isoformat()}-sha256:{digest[:16]}",
           NCBI_URL, digest,
           "NCBI regenerates taxdump daily; the observed hash identifies this copy.")
    if not keep_archive:
        archive.unlink()
    return target


def fetch_ncit(root: Path, force: bool = False, keep_archive: bool = False,
               release: str = NCIT_RELEASE) -> Path:
    directory = root / "ncit"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / NCIT_MEMBER
    if target.is_file() and not force:
        print(f"  Thesaurus.txt already there ({target.stat().st_size / 1e6:.0f} MB); "
              "--force to re-download")
        return target
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "Thesaurus.FLAT.zip"
    for url in ncit_urls(release):
        try:
            _download(url, archive)
        except SystemExit:          # not found there
            continue
        # NCI's server answers a missing file with a web page, not an error
        if zipfile.is_zipfile(archive):
            break
        archive.unlink()
    else:
        raise SystemExit(f"NCIt release {release!r} is not at {NCIT_HOST}. Name another one with "
                         "--ncit-release, or --ncit-release latest for the current one.")
    digest = _sha256(archive)
    note = ""
    if release == NCIT_RELEASE and digest != NCIT_SHA256:
        note = f"The archive differs from the expected {release} (sha256 {NCIT_SHA256[:16]}...)."
        print(f"  WARNING: {note}")
    with zipfile.ZipFile(archive) as zf:
        name = next((n for n in zf.namelist() if n.endswith(NCIT_MEMBER)), None)
        if name is None:
            raise SystemExit(f"{NCIT_MEMBER} not in {archive.name}; the distribution changed")
        with zf.open(name) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"  extracted {NCIT_MEMBER}  ({target.stat().st_size / 1e6:.0f} MB)")
    version = date.today().isoformat() if release == "latest" else release
    _stamp(directory, "NCI Thesaurus", f"ncit-{version}-sha256:{digest[:16]}", url, digest, note)
    if not keep_archive:
        archive.unlink()
    return target


def fetch_snomed(root: Path, api_key: str, release: str = SNOMED_RELEASE,
                 force: bool = False, keep_archive: bool = False) -> Path:
    directory = root / "snomed"
    directory.mkdir(parents=True, exist_ok=True)
    terminology = directory / "Terminology"
    if terminology.is_dir() and any(terminology.glob("sct2_*")) and not force:
        print("  SNOMED Snapshot files already there; --force to re-download")
        return directory
    if not api_key:
        raise SystemExit(
            "SNOMED CT is licensed. Pass --api-key or set UTS_API_KEY.\n"
            "The key is on https://uts.nlm.nih.gov/uts/profile (UMLS licence "
            "required). NCBI and NCIt need no key.")
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / f"SnomedCT_InternationalRF2_{release}.zip"
    url = snomed_url(release)
    if not archive.is_file() or force:
        _download(url, archive, api_key=api_key)
    digest = _sha256(archive)

    terminology.mkdir(parents=True, exist_ok=True)
    written = []
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            base = member.rsplit("/", 1)[-1]
            if not any(w in base for w in SNOMED_MEMBERS):
                continue
            with zf.open(member) as src, (terminology / base).open("wb") as dst:
                shutil.copyfileobj(src, dst)
            written.append(base)
            print(f"  extracted {base}  ({(terminology / base).stat().st_size / 1e6:.0f} MB)")
    if not written:
        raise SystemExit(
            "no Snapshot files matched; the release layout may have changed. "
            f"Expected members containing one of {SNOMED_MEMBERS}")
    _stamp(directory, "SNOMED CT International Edition",
           f"snomed-ct-international-{release}", url, digest,
           "UMLS Metathesaurus License (NLM UTS). Not redistributable. "
           "Only the Snapshot files the loaders read are kept.")
    if not keep_archive:
        archive.unlink()
    return directory


# --------------------------------------------------------------------------
# the command
# --------------------------------------------------------------------------


def fetch(cfg: Any, which: Iterable[str] = ("ncbi", "ncit"), api_key: str | None = None,
          release: str = SNOMED_RELEASE, force: bool = False,
          keep_archive: bool = False, ncit_release: str = NCIT_RELEASE) -> list[str]:
    """Fetch into ``<work_root>/kb``. Returns report lines (no key, no paths
    beyond the work directory)."""
    root = kb_root(cfg)
    which = list(which)
    unknown = [w for w in which if w not in KNOWN]
    if unknown:
        raise SystemExit(f"unknown knowledge base(s) {unknown}; known: {list(KNOWN)}")

    need = sum(APPROX_MB[w] for w in which) * 2      # archive plus extracted
    free = _free_mb(root)
    print(f"  destination {root}")
    print(f"  free space  {free / 1000:.1f} GB, needs roughly {need / 1000:.1f} GB")
    if free < need:
        raise SystemExit(
            f"not enough space: {free / 1000:.1f} GB free, about {need / 1000:.1f} GB needed. "
            "Put work_root on a larger disk.")

    lines = []
    for name in which:
        print(f"\n{name}:")
        if name == "ncbi":
            fetch_ncbi(root, force, keep_archive)
        elif name == "ncit":
            fetch_ncit(root, force, keep_archive, ncit_release)
        else:
            fetch_snomed(root, api_key or "", release, force, keep_archive)
        stamp = root / name / "kb_version.json"
        version = json.loads(stamp.read_text(encoding="utf-8"))["kb_version"] \
            if stamp.is_file() else "?"
        lines.append(f"{name:<8} {version}")
    return lines


def status_lines(cfg: Any) -> list[str]:
    """What is on disk, for a report. Versions and sizes only."""
    out = []
    for key, label in (("ncbi_names", "ncbi"), ("snomed_release", "snomed"),
                       ("ncit_thesaurus", "ncit")):
        path = cfg.kb_path(key)
        if path is None:
            out.append(f"{label:<8} not configured")
            continue
        if not cfg.kb_present(key):
            out.append(f"{label:<8} {'MISSING':<8} {path}")
            continue
        # Only ever the stamp beside THIS ontology: falling back to the parent
        # made a missing snomed report NCBI's version.
        stamp = (path if path.is_dir() else path.parent) / "kb_version.json"
        version = "(no kb_version.json)"
        if stamp.is_file():
            try:
                version = json.loads(stamp.read_text(encoding="utf-8")).get("kb_version", version)
            except ValueError:
                pass
        out.append(f"{label:<8} {'present':<8} {version}")
    return out
