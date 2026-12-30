"""The pipeline from the command line, one step at a time.

    python -m pipeline --config config.yaml <step> [options]

The steps, in the order they run (the README says what each needs and makes):

    convert             inventory of the corpus folders, then documents -> records
    language            language labels for every block
    stats               the tables of the data chapter
    fetch-kb            download the ontologies
    ner                 recognize mentions with GLiNER-BioMed
    coverage            how many mentions each ontology can name
    link                link the gold chunks, four approaches, scored (RQ1)
    link-encoders       SapBERT and BioLORD in the linking, four approaches more (RQ1)
    link-corpus         link every chunk of the corpus, four approaches
    corpus-encoders     the four encoder approaches on the whole corpus
    explore             what the gold chunks and the linked corpus hold
    retrieval           BM25 and BGE-M3 over the linked corpus (RQ2)
    retrieval-encoders  SapBERT and BioLORD as retrievers (RQ2)
    representation      how the concepts enter the index (RQ3)

Every step prints a report and saves it under ``<work_root>/reports/``.
Reports hold counts, ids and scores, never document text. A step that ran
before is resumed where that is possible.

The test split is run once, with ``--final``; a second run is refused. Until
then, work with ``--split dev``.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

from pipeline import __version__


def _report(cfg: Any, step: str, mode: str, meta: list[str], settings: dict | None = None,
            records: Any = ()) -> None:
    from pipeline.report import build_report, print_report, save_report

    text = build_report(step, mode, __version__, records=records, meta_lines=meta,
                        settings=settings)
    print_report(text)
    print(f"saved to {save_report(cfg.work_root, step, mode, text)}")


def _config(args: argparse.Namespace, require_data: bool = False, needs: str = "") -> Any:
    """The configuration, checked. ``needs`` names the folder under outputs/
    the step reads: without it a step would report success over nothing."""
    from pipeline.config import ConfigError, load_config

    cfg = load_config(args.config)
    problems = cfg.validate(require_data=require_data)
    if problems:
        raise ConfigError("\n".join(problems))
    cfg.ensure_dirs()
    if needs and not any((cfg.work_root / "outputs" / needs).glob("*.jsonl")):
        step = {"records": "convert", "ner": "ner"}[needs]
        raise ConfigError(f"nothing to work on in {cfg.work_root / 'outputs' / needs}: "
                          f"run the {step} step first")
    return cfg


# --------------------------------------------------------------------------
# conversion, language, statistics
# --------------------------------------------------------------------------


def cmd_convert(args: argparse.Namespace) -> int:
    from pipeline.converters import registered
    from pipeline.inventory import census, disposition_summary, take_inventory, write_inventory
    from pipeline.run import (check_coverage, check_invariants, run_folder, select_files,
                              write_combined_manifest)

    cfg = _config(args, require_data=True)
    rows, missing = take_inventory(cfg.require_data_root("convert"), cfg.folders_in_scope)
    write_inventory(cfg.inventory_path, rows)
    meta = [f"inventory: {len(rows)} files, {sum(r.in_scope for r in rows)} in scope"]
    meta += census(rows) + ["disposition:"] + disposition_summary(rows)
    if missing:
        meta.append(f"CONFIGURED BUT NOT ON DISK: {', '.join(missing)}")
    records, ok = [], not missing
    for folder in cfg.folders_in_scope:
        if folder in missing:
            continue
        result = run_folder(cfg, folder, __version__, mode=args.mode, force=args.force)
        files, _ = select_files(cfg, folder, args.mode)
        invariants = check_invariants(result.records)
        covered, n_missing = check_coverage(result.records, files)
        meta += ["", f"{folder}:"] + [f"  {line}" for line in result.summary_lines()]
        meta += [f"  {name}: {'PASS' if passed else 'FAIL'} ({n} failures)"
                 for name, (passed, n) in invariants.items()]
        meta.append(f"  every file converted: {'PASS' if covered else 'FAIL'} "
                    f"({n_missing} missing)")
        ok = ok and covered and all(passed for passed, _ in invariants.values())
        records += result.records
    meta.append(f"manifest rows: {write_combined_manifest(cfg)}")
    settings = {f"{section}.{key}": cfg.get(section, key)
                for conv in registered().values() for section, key in conv.config_keys}
    settings.update({"normalize": cfg.normalize_rules, "include_auxiliary": cfg.include_auxiliary})
    _report(cfg, "convert", args.mode, meta, settings, records)
    return 0 if ok else 1


def cmd_language(args: argparse.Namespace) -> int:
    from pipeline.langid import cohens_kappa, dominant, pairs, run_langid, settings_from

    cfg = _config(args, needs="records")
    s = settings_from(cfg)
    result = run_langid(cfg, force=args.force)
    meta = [f"documents {len(result.docs)}  labelled {result.labelled}  resumed {result.resumed}"]
    for folder, docs in sorted(result.by_folder().items()):
        p = pairs(docs, s.min_chars)
        k = cohens_kappa(p)
        doms: dict[str, int] = {}
        for d in docs:
            if d["status"] == "ok":
                lang = dominant(d, "py3langid", s.min_chars)
                doms[lang] = doms.get(lang, 0) + 1
        meta.append(f"{folder}: units {len(p)}  kappa {k if k is None else round(k, 3)}  "
                    "dominant language (py3langid) "
                    + " ".join(f"{lang}={n}" for lang, n in sorted(doms.items(), key=lambda x: -x[1])))
    all_pairs = pairs(result.docs, s.min_chars)
    kappa = cohens_kappa(all_pairs)
    meta.append(f"all folders: units {len(all_pairs)}  kappa "
                f"{kappa if kappa is None else round(kappa, 3)}")
    meta.append("the data chapter's language tables: run the stats step")
    _report(cfg, "language", "full", meta, {f"langid.{k}": cfg.get("langid", k) for k in
                                           ("min_chars", "identifiers", "max_chars")})
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    from pipeline import stats as S

    cfg = _config(args, needs="records")
    st = S.build(cfg)
    written = S.write(cfg, st, __version__)
    meta = [f"{len(written)} files written to {cfg.stats_dir}"]
    meta += [f"{'PASS' if ok else 'FAIL'}  {name}: {detail}" for name, (ok, detail) in st.checks.items()]
    meta += [f"{k}: {v}" for k, v in sorted(st.observed.items())]
    _report(cfg, "stats", "full", meta, {"langid.min_chars": cfg.get("langid", "min_chars"),
                                         "imm.drop_references": cfg.get("imm", "drop_references")})
    return 0 if all(ok for ok, _ in st.checks.values()) else 1


# --------------------------------------------------------------------------
# ontologies, recognition, coverage
# --------------------------------------------------------------------------


def cmd_fetch_kb(args: argparse.Namespace) -> int:
    from pipeline.fetchkb import NCIT_RELEASE, SNOMED_RELEASE, fetch, status_lines

    cfg = _config(args)
    lines = fetch(cfg, args.kb, api_key=args.api_key or os.environ.get("UTS_API_KEY"),
                  release=args.release or SNOMED_RELEASE, force=args.force,
                  keep_archive=args.keep_archive, ncit_release=args.ncit_release or NCIT_RELEASE)
    print("\nfetched:")
    for line in lines:
        print(f"  {line}")
    print("\non disk now:")
    for line in status_lines(cfg):
        print(f"  {line}")
    return 0


def cmd_ner(args: argparse.Namespace) -> int:
    from pipeline.ner import incomplete_docs, report_lines, run_ner, settings_from

    cfg = _config(args, needs="records")
    only = None
    if args.redo_skipped:
        only = incomplete_docs(cfg)
        if not only:
            print("no document lost a window; nothing to redo")
            return 0
        print(f"redoing {len(only)} document(s) that lost a window to the GPU")
    result = run_ner(cfg, mode=args.mode, force=args.force,
                     batch_size=args.batch_size, only=only)
    s = settings_from(cfg)
    meta = [f"{k}: {v}" for k, v in sorted(result.info.items())] + report_lines(result, cfg)
    _report(cfg, "ner", args.mode, meta, {
        "ner.model": s.model, "ner.revision": s.revision, "ner.labels": list(s.labels),
        "ner.threshold": s.threshold, "ner.window_words": s.window_words,
        "ner.window_overlap": s.window_overlap, "ner.batch_size": cfg.get("ner", "batch_size"),
        "ner.include_auxiliary": cfg.get("ner", "include_auxiliary"),
        "ner.settings_fingerprint": s.fingerprint()})
    return 0


def cmd_coverage(args: argparse.Namespace) -> int:
    from pipeline import coverage as C

    cfg = _config(args, needs="ner")
    problems = cfg.coverage_problems()
    targets, skipped = None, []
    if problems:
        if not args.skip_missing:
            print("\n".join(problems), file=sys.stderr)
            print("\nrun again with --skip-missing to measure the ontologies you do have",
                  file=sys.stderr)
            return 2
        targets, skipped = C.available_targets(cfg)
        if not targets:
            print("no ontology is on disk", file=sys.stderr)
            return 2
    lookups = C.load_lookups(cfg, targets)
    fits = C.load_fits(cfg, lookups, targets)
    org = C.organism_lookups(cfg, lookups, fits, targets)
    rows, labels = C.build_rows(cfg, lookups, targets, fits, org)
    table = C.aggregate(rows, cfg)
    C.write_lookups(cfg, rows)
    C.write_table(cfg, table, labels)
    meta = ([f"SKIPPED (ontology not on disk): {', '.join(skipped)}"] if skipped else [])
    meta += (["ontologies:", *("  " + x for x in C.ontology_lines(lookups)),
              *C.fit_lines(cfg, lookups, fits), *C.abbreviation_lines(org),
              f"mentions looked up: {len(rows):,}"]
             + C.summary_lines(table, ("all", "role", "folder", "language", "references",
                                       "label"))
             + C.threshold_lines(table) + C.rule_lines(table) + C.kind_lines(table))
    _report(cfg, "coverage", "full", meta, {
        # the targets actually measured, not the configured ones
        "coverage.targets": targets or cfg.get("coverage", "targets"),
        "coverage.skipped": skipped or "(none)",
        "coverage.fit": cfg.get("coverage", "fit"),
        "coverage.methods": cfg.get("coverage", "methods"),
        "coverage.thresholds": cfg.get("coverage", "thresholds"),
        "coverage.min_cell": cfg.get("coverage", "min_cell")})
    return 0


# --------------------------------------------------------------------------
# linking (RQ1)
# --------------------------------------------------------------------------


def _link_settings(s: Any, L: Any) -> dict[str, Any]:
    return {"link.model": s.model, "link.revision": s.revision, "link.template": s.template,
            "link.context_words": s.context_words, "link.max_candidates": s.max_candidates,
            "link.subspans": s.subspans, "link.fuzzy": s.fuzzy, "link.fuzzy_min": s.fuzzy_min,
            "link.nil_threshold": s.nil_threshold, "link.kinds": dict(s.kinds),
            "link.ner_floor": s.ner_floor, "link.frozen": not L.frozen_problems(s),
            "link.settings_fingerprint": s.fingerprint()}


def cmd_link(args: argparse.Namespace) -> int:
    from pipeline import gold as G
    from pipeline import link as L

    cfg = _config(args)
    target = G.load_ontology(cfg)
    if args.read_back:
        result = L.stored_result(cfg, args.split, target=target, final=args.final)
        meta = []
    else:
        scorer, info = L.load_scorer(cfg)
        result = L.run_link(cfg, args.split, scorer=scorer, target=target, final=args.final)
        result.info = info
        for p in L.write_links(cfg, result):
            print("wrote", p)
        meta = [", ".join(f"{k} {v}" for k, v in info.items())]
    _report(cfg, "link", args.split, meta + L.report_lines(result),
            {**_link_settings(result.settings, L), "final": args.final,
             "read back": args.read_back})
    return 0


def cmd_link_encoders(args: argparse.Namespace) -> int:
    from pipeline import encoders as E
    from pipeline import gold as G
    from pipeline import link as L
    from pipeline import link_encoders as X

    cfg = _config(args)
    target = G.load_ontology(cfg)
    if args.read_back:
        results = {sp: X.stored_encoder_links(cfg, sp, final=args.final, target=target)
                   for sp in args.splits}
    else:
        results = X.run_encoder_links(cfg, args.splits, final=args.final, target=target)
        for p in X.write_encoder_links(cfg, results):
            print("wrote", p)
    s = L.settings_from(cfg)
    _report(cfg, "link_encoders", "+".join(args.splits),
            X.report_lines(results, E.settings_from(cfg).models),
            {"link.settings_fingerprint": s.fingerprint(), "link.nil_threshold": s.nil_threshold,
             "link.frozen": not L.frozen_problems(s), "link_encoders.nearest": X.NEAREST,
             "link_encoders.alone_threshold": X.ALONE_THRESHOLD, "final": args.final,
             "read back": args.read_back})
    return 0


def cmd_link_corpus(args: argparse.Namespace) -> int:
    from pipeline import link as L
    from pipeline import link_corpus as C

    cfg = _config(args, needs="ner")
    result = C.run_corpus(cfg, mode=args.mode, force=args.force)
    s = L.settings_from(cfg)
    meta = [f"{k}: {v}" for k, v in sorted(result.info.items())] + C.report_lines(result)
    _report(cfg, "link_corpus", args.mode, meta, {
        **_link_settings(s, L), "link_corpus.fingerprint": C.fingerprint(cfg),
        "link.context_batch": cfg.get("link", "context_batch"),
        "link_corpus.docs_per_chunk": cfg.get("link_corpus", "docs_per_chunk")})
    return 0


def cmd_corpus_encoders(args: argparse.Namespace) -> int:
    from pipeline import gold as G
    from pipeline import link as L
    from pipeline import link_encoders as X

    cfg = _config(args)
    target = G.load_ontology(cfg)
    if args.read_back:
        result = X.stored_corpus_encoders(cfg, target=target)
    else:
        result = X.run_corpus_encoders(cfg, target=target)
        print("wrote", X.write_corpus_encoders(cfg, result))
    s = L.settings_from(cfg)
    _report(cfg, "corpus_encoders", "full", X.corpus_report_lines(result),
            {"link.settings_fingerprint": s.fingerprint(), "link.nil_threshold": s.nil_threshold,
             "link_encoders.nearest": X.NEAREST,
             "link_encoders.alone_threshold": X.ALONE_THRESHOLD, "read back": args.read_back})
    return 0


def cmd_explore(args: argparse.Namespace) -> int:
    from pipeline import explore as E

    cfg = _config(args)
    lines, files = E.run_explore(cfg)
    for f in files:
        print("wrote", f)
    _report(cfg, "explore", "all", lines, {})
    return 0


# --------------------------------------------------------------------------
# retrieval (RQ2, RQ3)
# --------------------------------------------------------------------------


def cmd_retrieval(args: argparse.Namespace) -> int:
    from pipeline import gold as G
    from pipeline import retrieval as R

    cfg = _config(args)
    if args.read_back:
        result = R.stored_result(cfg, args.split, final=args.final, target=G.load_ontology(cfg))
    else:
        result = R.run_retrieval(cfg, split=args.split, final=args.final)
    s = result.settings
    meta = [", ".join(f"{k} {v}" for k, v in result.info.items())] + R.report_lines(result)
    meta += R.propagation_lines(result, R.chunk_gold(cfg))
    _report(cfg, "retrieval", args.split, meta, {
        "retrieval.questions": s.questions.name, "retrieval.k1": s.k1, "retrieval.b": s.b,
        "retrieval.min_evidence_words": s.min_evidence_words,
        "retrieval.bootstrap": s.bootstrap, "retrieval.fingerprint": s.fingerprint(),
        "final": args.final, "read back": args.read_back})
    return 0


def cmd_retrieval_encoders(args: argparse.Namespace) -> int:
    from pipeline import encoders as E

    cfg = _config(args)
    if args.read_back:
        result = E.stored_encoders(cfg, args.split, final=args.final)
    else:
        result = E.run_encoders(cfg, split=args.split, final=args.final)
    s, es = result.settings, E.settings_from(cfg)
    meta = [", ".join(f"{k} {v}" for k, v in result.info.items())] + E.report_lines(result)
    _report(cfg, "retrieval_encoders", args.split, meta, {
        "retrieval.fingerprint": s.fingerprint(),
        "encoders.fingerprint": result.info.get("encoders fingerprint", ""),
        "encoders.models": ", ".join(f"{m.key} {m.model}@{m.revision[:12]} {m.pooling}"
                                     for m in es.models),
        "encoders.max_tokens": es.max_tokens, "encoders.overlap": es.overlap,
        "final": args.final, "read back": args.read_back})
    return 0


def cmd_representation(args: argparse.Namespace) -> int:
    from pipeline import gold as G
    from pipeline import representation as P

    cfg = _config(args)
    target = G.load_ontology(cfg)
    if args.read_back:
        result = P.stored_representation(cfg, args.split, final=args.final, target=target)
    else:
        result = P.run_representation(cfg, split=args.split, final=args.final, target=target)
    meta = [", ".join(f"{k} {v}" for k, v in result.info.items())] + P.report_lines(result)
    _report(cfg, "representation", args.split, meta, {
        "retrieval.fingerprint": result.settings.fingerprint(),
        "rq3.fingerprint": P.fingerprint(cfg), "retrieval.rq3_removed": len(P.removed(cfg)),
        "final": args.final, "read back": args.read_back})
    return 0


# --------------------------------------------------------------------------
# the parser
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline",
                                 description="The pipeline, one step at a time.")
    ap.add_argument("--config", default=None,
                    help="config.yaml (default: $CORPUS_PIPELINE_CONFIG, else ./config.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="step")

    def mode(p: argparse.ArgumentParser) -> None:
        p.add_argument("--mode", choices=["sample", "full"], default="full",
                       help="sample: a few documents per folder, to check a setup first")
        p.add_argument("--force", action="store_true", help="redo documents already done")

    def split(p: argparse.ArgumentParser) -> None:
        p.add_argument("--split", choices=["dev", "test"], default="dev")
        p.add_argument("--final", action="store_true",
                       help="required for the test split, which runs once")
        p.add_argument("--read-back", action="store_true",
                       help="no run: report the stored run of the split again")

    p = sub.add_parser("convert", help="inventory, then documents -> records")
    mode(p)
    p.set_defaults(fn=cmd_convert)
    p = sub.add_parser("language", help="language labels for every block")
    p.add_argument("--force", action="store_true", help="label every document again")
    p.set_defaults(fn=cmd_language)
    p = sub.add_parser("stats", help="the tables of the data chapter")
    p.set_defaults(fn=cmd_stats)
    p = sub.add_parser("fetch-kb", help="download the ontologies into <work_root>/kb")
    p.add_argument("--kb", nargs="+", default=["ncit"], choices=["ncbi", "ncit", "snomed"],
                   help="default: NCIt. snomed needs a UMLS licence and --api-key.")
    p.add_argument("--api-key", default=None, help="UTS API key (or $UTS_API_KEY)")
    p.add_argument("--release", default=None, help="SNOMED release date, e.g. 20260801")
    p.add_argument("--ncit-release", default=None,
                   help="NCIt release, e.g. 26.08e (the default), or latest")
    p.add_argument("--force", action="store_true", help="download again")
    p.add_argument("--keep-archive", action="store_true", help="keep the downloaded archive")
    p.set_defaults(fn=cmd_fetch_kb)
    p = sub.add_parser("ner", help="recognize mentions with GLiNER-BioMed")
    mode(p)
    p.add_argument("--redo-skipped", action="store_true",
                   help="only the documents that lost a window to a GPU out-of-memory error")
    p.add_argument("--batch-size", type=int, default=None, help="windows per GPU batch")
    p.set_defaults(fn=cmd_ner)
    p = sub.add_parser("coverage", help="how many mentions each ontology can name")
    p.add_argument("--skip-missing", action="store_true",
                   help="measure the ontologies on disk; the report names the rest")
    p.set_defaults(fn=cmd_coverage)
    p = sub.add_parser("link", help="link the gold chunks, four approaches (RQ1)")
    split(p)
    p.set_defaults(fn=cmd_link)
    p = sub.add_parser("link-encoders", help="SapBERT and BioLORD in the linking (RQ1)")
    p.add_argument("--splits", nargs="+", choices=["dev", "test"], default=["dev"])
    p.add_argument("--final", action="store_true", help="required with test, which runs once")
    p.add_argument("--read-back", action="store_true", help="no run: report the stored run")
    p.set_defaults(fn=cmd_link_encoders)
    p = sub.add_parser("link-corpus", help="link every chunk of the corpus")
    mode(p)
    p.set_defaults(fn=cmd_link_corpus)
    p = sub.add_parser("corpus-encoders", help="the encoder approaches on the whole corpus")
    p.add_argument("--read-back", action="store_true", help="no run: report the stored run")
    p.set_defaults(fn=cmd_corpus_encoders)
    p = sub.add_parser("explore", help="what the gold chunks and the linked corpus hold")
    p.set_defaults(fn=cmd_explore)
    p = sub.add_parser("retrieval", help="BM25 and BGE-M3 over the linked corpus (RQ2)")
    split(p)
    p.set_defaults(fn=cmd_retrieval)
    p = sub.add_parser("retrieval-encoders", help="SapBERT and BioLORD as retrievers (RQ2)")
    split(p)
    p.set_defaults(fn=cmd_retrieval_encoders)
    p = sub.add_parser("representation", help="how the concepts enter the index (RQ3)")
    split(p)
    p.set_defaults(fn=cmd_representation)

    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except Exception as exc:
        # The pipeline's own refusals explain themselves; anything else is a
        # fault and keeps its traceback.
        ours = type(exc).__module__.startswith("pipeline.") or (
            isinstance(exc, FileNotFoundError) and exc.errno is None)
        if not ours:
            raise
        print(f"{args.cmd}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
