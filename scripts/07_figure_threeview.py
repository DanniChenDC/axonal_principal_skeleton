#!/usr/bin/env python3
"""Render XY, XZ, and YZ projections of principal skeletons (Fig. three-view).

Each selected skeleton is paired with its complete axon when
``extraction_summary.csv`` provides one.  The script writes one figure per
configured plane plus a combined three-panel figure, together with a metrics
table and JSON summary.

Examples
--------
::

    python scripts/07_figure_threeview.py
    python scripts/07_figure_threeview.py --limit 5 --output results/figures/three_view
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from axonal_principal_skeleton.visualization import (  # noqa: E402
    load_axon_tree,
    load_records,
    load_visualization_config,
    morphology_metrics,
    read_skeleton,
    render_three_view,
)

__all__ = ["METRIC_COLUMNS", "main"]

DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "figures" / "three_view"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "visualization.yaml"
DEFAULT_INPUT = REPO_ROOT / "results" / "skeletons"

METRIC_COLUMNS = [
    "status",
    "dataset_id",
    "region",
    "skeleton_file",
    "source_file",
    "skeleton_nodes",
    "skeleton_length_um",
    "skeleton_bifurcations",
    "skeleton_volume_um3",
    "axon_nodes",
    "axon_length_um",
    "axon_bifurcations",
    "axon_volume_um3",
    "planes",
    "output_figures",
    "combined_figure",
    "warning",
]


class ThreeViewError(RuntimeError):
    """A configuration or input problem that stops the three-view run."""


def _clean_message(exc: BaseException, limit: int = 800) -> str:
    message = " ".join(str(exc).split())
    if len(message) > limit:
        message = message[: limit - 3] + "..."
    return message


def _unique_stems(records: Sequence[Any]) -> list[str]:
    counts = Counter(record.stem for record in records)
    seen: Counter[str] = Counter()
    result: list[str] = []
    for record in records:
        seen[record.stem] += 1
        result.append(
            f"{record.stem}_{seen[record.stem]}"
            if counts[record.stem] > 1
            else record.stem
        )
    return result


def _write_metrics(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render XY/XZ/YZ projections from principal skeletons under "
            "results/skeletons."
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
        help=f"figure output directory (default: {DEFAULT_OUTPUT_DIR})",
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
    parser.add_argument("--region", default="", help="optional region metadata filter")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="maximum number of skeletons (default: three_view.max_examples in YAML)",
    )
    parser.add_argument(
        "--no-source",
        action="store_true",
        help="draw skeletons without loading their complete source axons",
    )
    parser.add_argument(
        "--no-combined",
        action="store_true",
        help="skip the three-panel combined figure",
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
        from dataclasses import replace

        config_path = args.config.resolve()
        config = load_visualization_config(config_path)
        if args.no_combined:
            config = replace(
                config,
                three_view=replace(config.three_view, combined=False),
            )
        limit = config.three_view.max_examples if args.limit is None else args.limit
        if limit < 1:
            raise ThreeViewError("--limit must be positive")
        records, summary_path = load_records(
            args.input,
            summary=args.summary,
            data_dir=args.data_dir,
            recursive=args.recursive,
        )
        wanted = (args.region or "").strip()
        if wanted:
            records = [record for record in records if record.region == wanted]
            if not records:
                raise ThreeViewError(f"no skeletons match region {wanted!r}")
        if not records:
            raise ThreeViewError(
                f"no skeleton SWC files found under {args.input}; "
                "run scripts/02_extract_skeletons.py first"
            )
        records = records[:limit]
        output_dir = args.output.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {_clean_message(exc)}", file=sys.stderr)
        return 2

    stems = _unique_stems(records)
    rows: list[dict[str, Any]] = []
    written: dict[str, list[str]] = {}
    warnings: list[str] = []
    failed = 0
    color_planes = list(config.three_view.planes)

    for record, stem in zip(records, stems):
        row: dict[str, Any] = {column: "" for column in METRIC_COLUMNS}
        row.update(
            {
                "dataset_id": record.dataset_id,
                "region": record.region,
                "skeleton_file": str(record.skeleton_path),
                "source_file": str(record.source_path) if record.source_path else "",
                "planes": ",".join(color_planes),
            }
        )
        try:
            skeleton_tree = read_skeleton(record)
            axon_tree = None
            if not args.no_source and record.source_path is not None:
                try:
                    axon_tree = load_axon_tree(record, config)
                except Exception as exc:  # noqa: BLE001 - source is optional
                    warning = "source axon: " + _clean_message(exc)
                    row["warning"] = warning
                    warnings.append(f"{record.skeleton_path}: {warning}")

            skeleton_metrics = morphology_metrics(skeleton_tree)
            row.update(
                {
                    "skeleton_nodes": skeleton_tree.n_nodes,
                    "skeleton_length_um": skeleton_metrics.path_length_um,
                    "skeleton_bifurcations": skeleton_metrics.bifurcations,
                    "skeleton_volume_um3": skeleton_metrics.volume_um3,
                }
            )
            if axon_tree is not None:
                axon_metrics = morphology_metrics(axon_tree)
                row.update(
                    {
                        "axon_nodes": axon_tree.n_nodes,
                        "axon_length_um": axon_metrics.path_length_um,
                        "axon_bifurcations": axon_metrics.bifurcations,
                        "axon_volume_um3": axon_metrics.volume_um3,
                    }
                )

            outputs = render_three_view(
                axon_tree,
                skeleton_tree,
                output_dir,
                config=config,
                stem=stem,
                title=record.stem,
            )
            row["status"] = "ok"
            row["combined_figure"] = (
                str(outputs["combined"]) if "combined" in outputs else ""
            )
            row["output_figures"] = ";".join(str(path) for path in outputs.values())
            written[stem] = [str(path) for path in outputs.values()]
            print(f"OK {record.skeleton_path}: {', '.join(written[stem])}")
        except Exception as exc:  # noqa: BLE001 - continue the batch
            failed += 1
            row["status"] = "failed"
            row["warning"] = _clean_message(exc)
            warnings.append(f"{record.skeleton_path}: {row['warning']}")
            print(f"FAIL {record.skeleton_path}: {row['warning']}", file=sys.stderr)
        rows.append(row)

    metrics_path = _write_metrics(output_dir / "three_view_metrics.csv", rows)
    summary_payload = {
        "input": str(args.input.resolve()),
        "extraction_summary": str(summary_path) if summary_path is not None else None,
        "config_path": str(config_path),
        "config": config.to_dict(),
        "counts": {
            "selected": len(records),
            "success": len(written),
            "failed": failed,
        },
        "outputs": {
            "metrics": str(metrics_path),
            "figures": written,
        },
        "warnings": warnings,
    }
    summary_out = output_dir / "three_view_run.json"
    with summary_out.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(
        f"Rendered three views for {len(written)} of {len(records)} skeleton(s); "
        f"{failed} failure(s)."
    )
    print(f"Metrics: {metrics_path}")
    print(f"Run summary: {summary_out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
