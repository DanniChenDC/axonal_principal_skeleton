#!/usr/bin/env python3
"""Generate the population common-pathway figure (Fig. commonpath).

Workflow (reference ``population_topo_observation2.ipynb`` and
``pc-skeletor.ipynb``):

1. pool all principal-skeleton nodes under ``results/skeletons``;
2. reflect right-soma neurons to the left hemisphere;
3. voxelize at 30 um and count projections along the XZ axis;
4. select the top 10-20% density band and restore mean-Y points;
5. call PC-Skeletor LBC (with a documented MST fallback if unavailable);
6. render the XZ density map and the representative common path.

Examples
--------
::

    python scripts/08_figure_commonpath.py
    python scripts/08_figure_commonpath.py --region PL5 --density-fraction 0.10
    python scripts/08_figure_commonpath.py --limit 500 --no-fallback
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
    build_common_pathway,
    load_records,
    load_visualization_config,
    plot_common_pathway,
    pool_tree_points,
    read_skeleton,
    write_common_pathway_data,
)

__all__ = ["main"]

DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "figures" / "common_pathway"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "visualization.yaml"
DEFAULT_INPUT = REPO_ROOT / "results" / "skeletons"


class CommonPathwayError(RuntimeError):
    """A configuration or input problem that stops the common-pathway run."""


def _clean_message(exc: BaseException, limit: int = 800) -> str:
    message = " ".join(str(exc).split())
    if len(message) > limit:
        message = message[: limit - 3] + "..."
    return message


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build the population common pathway from principal skeletons "
            "under results/skeletons."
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
        "--voxel-size",
        dest="voxel_size",
        type=float,
        default=None,
        help="override common_pathway.voxel_size_um",
    )
    parser.add_argument(
        "--density-fraction",
        type=float,
        default=None,
        help="override common_pathway.density_fraction (0.10-0.20 in the paper)",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="override common_pathway.max_points",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="require PC-Skeletor instead of using the MST fallback",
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
        common_config = config.common_pathway
        changes: dict[str, Any] = {}
        if args.voxel_size is not None:
            if args.voxel_size <= 0:
                raise CommonPathwayError("--voxel-size must be positive")
            changes["voxel_size_um"] = float(args.voxel_size)
        if args.density_fraction is not None:
            if not 0.0 < args.density_fraction <= 1.0:
                raise CommonPathwayError("--density-fraction must be in (0, 1]")
            changes["density_fraction"] = float(args.density_fraction)
        if args.max_points is not None:
            if args.max_points < 1:
                raise CommonPathwayError("--max-points must be positive")
            changes["max_points"] = int(args.max_points)
        if args.no_fallback:
            changes["pc_skeletor"] = replace(
                common_config.pc_skeletor, allow_fallback=False
            )
        if changes:
            common_config = replace(common_config, **changes)
        if args.limit is not None and args.limit < 1:
            raise CommonPathwayError("--limit must be positive")

        all_records, summary_path = load_records(
            args.input,
            summary=args.summary,
            data_dir=args.data_dir,
            recursive=args.recursive,
        )
        records = all_records
        wanted = (args.region or "").strip()
        if wanted:
            records = [record for record in all_records if record.region == wanted]
            if not records:
                available = {
                    record.region for record in all_records if record.region
                }
                raise CommonPathwayError(
                    f"no skeletons match region {wanted!r}; available region metadata: "
                    + (", ".join(sorted(available)) if available else "(none)")
                )
        if not records:
            raise CommonPathwayError(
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
        pooled = pool_tree_points(
            trees,
            reflect_right_hemisphere=common_config.reflect_right_hemisphere,
            midline_z_um=common_config.midline_z_um,
            reflection_total_z_um=common_config.reflection_total_z_um,
        )
        result = build_common_pathway(
            pooled,
            common_config,
            n_skeletons=len(trees),
        )
        data_paths = write_common_pathway_data(result, output_dir)
        figure_path = plot_common_pathway(
            result,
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
        "effective_common_pathway": common_config.to_dict(),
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
    summary_out = output_dir / "common_pathway_run.json"
    with summary_out.open("w", encoding="utf-8") as handle:
        json.dump(run_summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(
        f"Pooled {len(trees)} skeleton(s), {result.n_points_used} node(s); "
        f"{result.voxel.n_high_density_pixels} high-density pixels -> "
        f"{result.representative.method} path "
        f"({result.representative.n_path_points} points)."
    )
    if result.representative.message:
        print(f"NOTE: {result.representative.message}")
    print(f"Figure: {figure_path}")
    print(f"Data: {data_paths['representative_path']}")
    print(f"Run summary: {summary_out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
