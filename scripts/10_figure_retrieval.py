#!/usr/bin/env python3
"""Run BlastNeuron retrieval and render the Fig. retrieval panels.

The script has three modes:

``all`` (default)
    Pair complete axons with principal skeletons, compute both NFB feature
    databases, run every query pipeline for both representations, evaluate
    Top-1 accuracy and active total time, and write the figure.
``run``
    Only prepare the paired databases and run the two retrieval experiments.
``evaluate``
    Only evaluate existing result/timing tables and write the figure.  This is
    useful for the archived manuscript tables or for refitting the figure
    without rerunning BlastNeuron.

Examples
--------
::

    python scripts/10_figure_retrieval.py --mode evaluate \
        --raw-results results/retrieval/raw/top1_results.csv \
        --skeleton-results results/retrieval/skeleton/top1_results.csv \
        --raw-timings results/retrieval/raw/timings.csv \
        --skeleton-timings results/retrieval/skeleton/timings.csv \
        --labels data/metadata/BIL_info_swc.csv --check-acceptance

    python scripts/10_figure_retrieval.py --mode all --workers 12

The reference BlastNeuron executables are located through
``configs/retrieval.yaml``.  Their algorithm is not reimplemented here.
``--synthetic-fixture`` marks archived smoke-test evaluation outputs with a
provenance block and a visible figure banner.

Platform note
-------------
The original BlastNeuron programs are Linux ELF binaries and must be executed
inside the U18 Linux virtual machine (or another Linux environment prepared
with those binaries).  On Windows, only ``--mode evaluate`` is supported for
reproducing the archived accuracy/timing tables and figure; ``--mode all`` and
``--mode run`` intentionally stop before attempting to execute the binaries.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from axonal_principal_skeleton.retrieval import (  # noqa: E402
    BlastNeuronRunner,
    RetrievalConfig,
    RetrievalConfigError,
    build_retrieval_report,
    check_acceptance,
    discover_pairs,
    load_retrieval_config,
    plot_retrieval_figure,
    run_representation,
    write_pairs_manifest,
    write_retrieval_reports,
)

__all__ = ["main"]

DEFAULT_CONFIG = REPO_ROOT / "configs" / "retrieval.yaml"


class ScriptError(RuntimeError):
    """A CLI configuration/input problem."""


def _parse_override(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("expected CLASS=PATH")
    class_name, raw_path = text.split("=", 1)
    class_name = class_name.strip()
    if not class_name or not raw_path.strip():
        raise argparse.ArgumentTypeError("expected CLASS=PATH")
    return class_name, Path(raw_path.strip())


def _relocate(path: Path | None, old_root: Path, new_root: Path) -> Path | None:
    if path is None:
        return None
    try:
        relative = path.resolve().relative_to(old_root.resolve())
    except ValueError:
        return path
    return new_root / relative


def _with_overrides(
    config: RetrievalConfig,
    args: argparse.Namespace,
) -> RetrievalConfig:
    database = config.database
    evaluation = config.evaluation
    figure = config.figure
    if args.work_dir is not None:
        new_root = args.work_dir
        old_root = database.work_dir
        database = replace(database, work_dir=new_root)
        evaluation = replace(
            evaluation,
            raw=replace(
                evaluation.raw,
                results=_relocate(evaluation.raw.results, old_root, new_root),
                timings=_relocate(evaluation.raw.timings, old_root, new_root),
            ),
            skeleton=replace(
                evaluation.skeleton,
                results=_relocate(evaluation.skeleton.results, old_root, new_root),
                timings=_relocate(evaluation.skeleton.timings, old_root, new_root),
            ),
        )
    if args.limit is not None:
        database = replace(database, query_limit=args.limit)
    if args.labels is not None:
        database = replace(database, labels=args.labels)
        evaluation = replace(evaluation, labels=args.labels)
    if args.raw_results is not None:
        evaluation = replace(
            evaluation,
            raw=replace(evaluation.raw, results=args.raw_results),
        )
    if args.skeleton_results is not None:
        evaluation = replace(
            evaluation,
            skeleton=replace(evaluation.skeleton, results=args.skeleton_results),
        )
    if args.raw_timings is not None:
        evaluation = replace(
            evaluation,
            raw=replace(evaluation.raw, timings=args.raw_timings),
        )
    if args.skeleton_timings is not None:
        evaluation = replace(
            evaluation,
            skeleton=replace(evaluation.skeleton, timings=args.skeleton_timings),
        )
    raw_override = dict(evaluation.raw.class_overrides)
    for class_name, path in args.raw_class_override or []:
        raw_override[class_name] = path
    skeleton_override = dict(evaluation.skeleton.class_overrides)
    for class_name, path in args.skeleton_class_override or []:
        skeleton_override[class_name] = path
    evaluation = replace(
        evaluation,
        raw=replace(
            evaluation.raw,
            class_overrides=raw_override,
            strip_prefix=(
                args.raw_strip_prefix
                if args.raw_strip_prefix is not None
                else evaluation.raw.strip_prefix
            ),
            strip_suffix=(
                args.raw_strip_suffix
                if args.raw_strip_suffix is not None
                else evaluation.raw.strip_suffix
            ),
        ),
        skeleton=replace(
            evaluation.skeleton,
            class_overrides=skeleton_override,
            strip_prefix=(
                args.skeleton_strip_prefix
                if args.skeleton_strip_prefix is not None
                else evaluation.skeleton.strip_prefix
            ),
            strip_suffix=(
                args.skeleton_strip_suffix
                if args.skeleton_strip_suffix is not None
                else evaluation.skeleton.strip_suffix
            ),
        ),
    )
    if args.figure is not None:
        figure = replace(figure, output=args.figure)
    return replace(
        config,
        database=database,
        evaluation=evaluation,
        figure=figure,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare paired raw/skeleton databases, run BlastNeuron retrieval, "
            "and evaluate Top-1 accuracy and mean total retrieval time."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="retrieval YAML (default: configs/retrieval.yaml)",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "run", "evaluate"),
        default="all",
        help="all = run + evaluate + figure; run = databases/retrieval only; "
        "evaluate = existing results only",
    )
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--figure", type=Path, default=None)
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument(
        "--synthetic-fixture",
        action="store_true",
        help=(
            "mark the evaluation as a synthetic archived smoke test; adds "
            "provenance to retrieval_summary.json and a banner to the figure"
        ),
    )
    parser.add_argument("--limit", type=int, default=None, help="limit number of queries")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="query worker override (capped by blastneuron.parallel)",
    )
    parser.add_argument(
        "--overwrite-features",
        action="store_true",
        help="recompute every feature record instead of reusing valid NFBs",
    )
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--raw-results", type=Path, default=None)
    parser.add_argument("--skeleton-results", type=Path, default=None)
    parser.add_argument("--raw-timings", type=Path, default=None)
    parser.add_argument("--skeleton-timings", type=Path, default=None)
    parser.add_argument(
        "--raw-class-override",
        type=_parse_override,
        action="append",
        default=[],
        metavar="CLASS=PATH",
        help="replace top-1 results for one raw query class",
    )
    parser.add_argument(
        "--skeleton-class-override",
        type=_parse_override,
        action="append",
        default=[],
        metavar="CLASS=PATH",
        help="replace top-1 results for one skeleton query class",
    )
    parser.add_argument("--raw-strip-prefix", default=None)
    parser.add_argument("--raw-strip-suffix", default=None)
    parser.add_argument("--skeleton-strip-prefix", default=None)
    parser.add_argument("--skeleton-strip-suffix", default=None)
    parser.add_argument(
        "--check-acceptance",
        action="store_true",
        help="check the manuscript targets (357.12->11.77 s, 0.69->0.78)",
    )
    return parser


def _print_evaluation(report: Any) -> None:
    for name, accuracy, timing in (
        ("raw", report.raw_accuracy, report.raw_timing),
        ("skeleton", report.skeleton_accuracy, report.skeleton_timing),
    ):
        acc = accuracy.overall
        time = timing.overall
        acc_text = "undefined" if acc.accuracy is None else f"{acc.accuracy:.4f}"
        time_text = "undefined" if time.mean_s is None else f"{time.mean_s:.2f}"
        print(
            f"{name}: Top-1 accuracy {acc_text} "
            f"({acc.correct}/{acc.total}); mean active total {time_text} s "
            f"(n={time.total}); retrieval rows={accuracy.rows_seen}, "
            f"timing rows={timing.total_rows}"
        )
    summary = report.to_dict()["summary"]
    if summary.get("speedup") is not None:
        print(
            f"speedup {summary['speedup']:.2f}x; "
            f"accuracy gain {100 * (summary['accuracy_gain'] or 0.0):+.2f} percentage points"
        )


def _print_acceptance(result: dict[str, Any]) -> None:
    print("acceptance check:", "PASS" if result["passed"] else "FAIL")
    for key, item in result["checks"].items():
        if item.get("skipped"):
            continue
        measured = "n/a" if item["measured"] is None else f"{item['measured']:.6f}"
        verdict = "ok" if item["passed"] else "MISMATCH"
        print(
            f"  {key}: expected {item['expected']}, measured {measured} "
            f"(difference {item['difference']:+.6f}; tolerance {item['tolerance']}) "
            f"[{verdict}]"
        )


def _read_query_names(path: str | Path | None) -> list[str]:
    if path is None:
        return []
    result_path = Path(path)
    if not result_path.is_file():
        return []
    names: list[str] = []
    seen: set[str] = set()
    with result_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "query" not in (reader.fieldnames or []):
            return []
        for row in reader:
            name = str(row.get("query") or "").strip()
            if name and name not in seen:
                names.append(name)
                seen.add(name)
    return names


def _write_synthetic_fixture_provenance(
    summary_json: str | Path,
    *,
    raw_results: str | Path | None = None,
) -> None:
    path = Path(summary_json)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["provenance"] = {
        "status": "synthetic_archived_smoke_test",
        "corresponds_to_example_swcs": False,
        "blastneuron_executed": False,
        "example_swc_dir": "results/demo/data/raw/demo",
        "placeholder_queries": _read_query_names(raw_results),
        "notice": "results/demo/retrieval/README.md",
        "note": (
            "Computed only from synthetic archived fixtures. Placeholder "
            "demo_neuron_* names do not refer to the four real example SWCs. "
            "Accuracy and timing values are smoke-test values, not "
            "BlastNeuron measurements."
        ),
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.mode in {"all", "run"} and not sys.platform.startswith("linux"):
        print(
            "ERROR: BlastNeuron execution must run inside U18/Linux, where the "
            "Linux ELF executables are available. On Windows use --mode "
            "evaluate with existing result/timing tables.",
            file=sys.stderr,
        )
        return 2
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    try:
        config = load_retrieval_config(args.config)
    except (RetrievalConfigError, OSError) as exc:
        print(f"ERROR: cannot load retrieval configuration: {exc}", file=sys.stderr)
        return 2
    config = _with_overrides(config, args)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else config.database.work_dir / "evaluation"
    )

    run_results: dict[str, Any] = {}
    if args.mode in {"all", "run"}:
        try:
            pairs = discover_pairs(
                config.database,
                base_dir=config.base_dir,
                progress=lambda message: print(message, flush=True),
            )
            pairs_path = write_pairs_manifest(
                config.database.work_dir / "pairs.csv", pairs
            )
            print(f"paired {len(pairs)} raw/skeleton neurons -> {pairs_path}")
            runner = BlastNeuronRunner(
                config.blastneuron, work_dir=config.database.work_dir
            )
            for representation in ("raw", "skeleton"):
                result = run_representation(
                    config,
                    pairs,
                    representation,
                    runner,
                    workers=args.workers,
                    overwrite_features=args.overwrite_features,
                    query_limit=args.limit,
                    progress=lambda message: print(message, flush=True),
                )
                run_results[representation] = result
                print(
                    f"[{representation}] featurebase {result.featurebase} "
                    f"({result.feature_info['records']} records); "
                    f"{result.successful} succeeded, {result.failed} failed; "
                    f"workers={result.workers}"
                )
            run_path = config.database.work_dir / "retrieval_run.json"
            run_path.write_text(
                json.dumps(
                    {
                        name: result.to_dict()
                        for name, result in run_results.items()
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"run summary -> {run_path}")
        except Exception as exc:  # CLI boundary
            print(f"ERROR: retrieval run failed: {exc}", file=sys.stderr)
            return 2

    if args.mode == "run":
        return 0

    try:
        raw_results = (
            run_results["raw"].top1_results_csv
            if "raw" in run_results
            else args.raw_results
        )
        skeleton_results = (
            run_results["skeleton"].top1_results_csv
            if "skeleton" in run_results
            else args.skeleton_results
        )
        raw_timings = (
            run_results["raw"].timings_csv if "raw" in run_results else args.raw_timings
        )
        skeleton_timings = (
            run_results["skeleton"].timings_csv
            if "skeleton" in run_results
            else args.skeleton_timings
        )
        report = build_retrieval_report(
            config.evaluation,
            labels=config.evaluation.labels,
            raw_results=raw_results,
            skeleton_results=skeleton_results,
            raw_timings=raw_timings,
            skeleton_timings=skeleton_timings,
        )
        paths = write_retrieval_reports(report, output_dir)
        if args.synthetic_fixture:
            _write_synthetic_fixture_provenance(
                paths["summary_json"], raw_results=raw_results
            )
        _print_evaluation(report)
        print(f"summary -> {paths['summary_json']}")
        if config.figure.output is not None and not args.no_figure:
            banner = (
                "SYNTHETIC ARCHIVED RETRIEVAL SMOKE TEST\n"
                "Placeholder demo_neuron_* data; not computed from the four "
                "example SWCs; no BlastNeuron run"
                if args.synthetic_fixture
                else None
            )
            figure_path = plot_retrieval_figure(
                report,
                config.figure.output,
                figure=config.figure,
                classes=config.evaluation.classes,
                banner=banner,
            )
            print(f"figure -> {figure_path}")
        if args.check_acceptance:
            acceptance = check_acceptance(report, config.acceptance)
            _print_acceptance(acceptance)
            return 0 if acceptance["passed"] else 1
    except Exception as exc:  # CLI boundary
        print(f"ERROR: evaluation failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
