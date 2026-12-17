#!/usr/bin/env python3
"""Generate the population critical-bifurcation density figure.

Workflow (reference ``nrn_bifurcation_observation.ipynb``):

1. collect bifurcation nodes from every principal skeleton under
   ``results/skeletons``;
2. reflect right-soma neurons to the left hemisphere;
3. fit a 3-D Gaussian KDE (Scott bandwidth by default);
4. select the highest-density 10% of nodes;
5. render the full KDE density, its XZ projection, and a zoomed close-up of
   the top-density band.

Examples
--------
::

    python scripts/09_figure_bifurcation.py
    python scripts/09_figure_bifurcation.py --region ZI --top-fraction 0.10
    python scripts/09_figure_bifurcation.py --max-points 5000
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from axonal_principal_skeleton.visualization import (  # noqa: E402
    analyse_bifurcation_points,
    collect_bifurcation_points,
    load_records,
    load_visualization_config,
    plot_bifurcation_density,
    read_skeleton,
    write_bifurcation_data,
)

__all__ = ["main"]

DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "figures" / "bifurcation"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "visualization.yaml"
DEFAULT_INPUT = REPO_ROOT / "results" / "skeletons"


class BifurcationError(RuntimeError):
    """A configuration or input problem that stops the bifurcation run."""


def _clean_message(exc: BaseException, limit: int = 800) -> str:
    message = " ".join(str(exc).split())
    if len(message) > limit:
        message = message[: limit - 3] + "..."
    return message


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build the population bifurcation-density figure from principal "
            "skeletons under results/skeletons."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"skeleton directory or SWC file (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"visualization YAML (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"figure/data output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="extraction_summary.csv; defaults to <input>/extraction_summary.csv",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="root used to resolve relative manifest/source paths",
    )
    parser.add_argument(
        "--region",
        default="",
        help="optional region metadata filter (from extraction_summary.csv)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="maximum number of skeletons to pool (default: all)",
    )
    parser.add_argument(
        "--top-fraction",
        type=float,
        default=None,
        help="override bifurcation.top_fraction",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="override bifurcation.max_points",
    )
    parser.add_argument(
        "--bandwidth",
        type=float,
        default=None,
        help="override bifurcation.bandwidth (null/Scott in YAML by default)",
    )
    parser.add_argument(
        "--no-recursive",
        dest="recursive",
        action="store_false",
        help="do not descend into subdirectories of --input",
    )
    parser.set_defaults(recursive=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        config_path = args.config.resolve()
        config = load_visualization_config(config_path)
        bifurcation_config = config.bifurcation
        changes: dict[str, Any] = {}
        if args.top_fraction is not None:
            if not 0.0 < args.top_fraction <= 1.0:
                raise BifurcationError("--top-fraction must be in (0, 1]")
            changes["top_fraction"] = float(args.top_fraction)
        if args.max_points is not None:
            if args.max_points < 3:
                raise BifurcationError("--max-points must be at least 3")
            changes["max_points"] = int(args.max_points)
        if args.bandwidth is not None:
            if args.bandwidth <= 0:
                raise BifurcationError("--bandwidth must be positive")
            changes["bandwidth"] = float(args.bandwidth)
        if changes:
            bifurcation_config = replace(bifurcation_config, **changes)
        if args.limit is not None and args.limit < 1:
            raise BifurcationError("--limit must be positive")

        records, summary_path = load_records(
            args.input,
            summary=args.summary,
            data_dir=args.data_dir,
            recursive=args.recursive,
        )
        wanted = (args.region or "").strip()
        if wanted:
            matched = [record for record in records if record.region == wanted]
            if not matched:
                available = sorted(
                    {record.region for record in records if record.region}
                )
                raise BifurcationError(
                    f"no skeletons match region {wanted!r}; available region metadata: "
                    + (", ".join(available) if available else "(none)")
                )
            records = matched
        if not records:
            raise BifurcationError(
                f"no skeleton SWC files found under {args.input}; "
                "run scripts/02_extract_skeletons.py first"
            )
        if args.limit is not None:
            records = records[: args.limit]
        output_dir = args.output.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {_clean_message(exc)}", file=sys.stderr)
        return 2

    trees: list[Any] = []
    warnings: list[str] = []
    failed = 0
    for record in records:
        try:
            trees.append(read_skeleton(record))
        except Exception as exc:  # noqa: BLE001 - continue the pool
            failed += 1
            warnings.append(f"{record.skeleton_path}: {_clean_message(exc)}")
            print(f"FAIL {record.skeleton_path}: {_clean_message(exc)}", file=sys.stderr)
    if not trees:
        print("ERROR: none of the selected skeletons could be read", file=sys.stderr)
        return 1

    try:
        points = collect_bifurcation_points(trees, bifurcation_config)
        if points.shape[0] == 0:
            raise BifurcationError(
                "no bifurcation nodes were found in the selected skeletons"
            )
        analysis = analyse_bifurcation_points(
            points,
            bifurcation_config,
            n_skeletons=len(trees),
            n_bifurcations_total=int(points.shape[0]),
        )
        data_paths = write_bifurcation_data(analysis, output_dir)
        figure_path = plot_bifurcation_density(
            analysis,
            output_dir,
            config=config,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {_clean_message(exc)}", file=sys.stderr)
        return 1

    run_summary = {
        "input": str(args.input.resolve()),
        "extraction_summary": str(summary_path) if summary_path is not None else None,
        "config_path": str(config_path),
        "config": config.to_dict(),
        "effective_bifurcation": bifurcation_config.to_dict(),
        "region": wanted,
        "counts": {
            "selected_skeletons": len(records),
            "read_skeletons": len(trees),
            "failed_skeletons": failed,
        },
        "outputs": {
            "figure": str(figure_path),
            **{f"data_{key}": str(path) for key, path in data_paths.items()},
        },
        "warnings": warnings,
    }
    summary_out = output_dir / "critical_bifurcation_run.json"
    with summary_out.open("w", encoding="utf-8") as handle:
        json.dump(run_summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(
        f"Analyzed {analysis.n_points} bifurcation node(s) from {len(trees)} "
        f"skeleton(s); top {analysis.top_fraction * 100:g}% = {analysis.n_top} node(s)."
    )
    print(f"Figure: {figure_path}")
    print(f"Data: {data_paths['density']}")
    print(f"Run summary: {summary_out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
