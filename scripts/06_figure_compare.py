#!/usr/bin/env python3
"""Render the complete-axon/principal-skeleton comparison gallery (Fig. compare).

The script reads every principal skeleton under ``results/skeletons``.  When
``extraction_summary.csv`` is present, its ``input_file`` column supplies the
complete axon for the reference-style overlay; otherwise the skeleton is shown
on its own.  For each selected neuron it writes an individual 3-D panel and a
combined gallery, plus a metrics table and JSON run summary.

Examples
--------
::

    python scripts/06_figure_compare.py
    python scripts/06_figure_compare.py --limit 10 --output results/figures/compare
    python scripts/06_figure_compare.py --no-source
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
    render_comparison_gallery,
    render_comparison_panel,
)

__all__ = ["METRIC_COLUMNS", "main"]

DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "figures" / "compare"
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
    "length_ratio",
    "output_figure",
    "warning",
]


class CompareError(RuntimeError):
    """A configuration or input problem that stops the gallery run."""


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
        if counts[record.stem] > 1:
            result.append(f"{record.stem}_{seen[record.stem]}")
        else:
            result.append(record.stem)
    return result


def _region_filter(records: Sequence[Any], region: str) -> list[Any]:
    wanted = (region or "").strip()
    if not wanted:
        return list(records)
    matched = [record for record in records if record.region == wanted]
    if not matched:
        available = sorted({record.region for record in records if record.region})
        raise CompareError(
            f"no skeletons match region {wanted!r}; available region metadata: "
            + (", ".join(available) if available else "(none)")
        )
    return matched


def _load_source(record: Any, config: Any, *, no_source: bool) -> tuple[Any | None, str]:
    if no_source or record.source_path is None:
        return None, ""
    try:
        return load_axon_tree(record, config), ""
    except Exception as exc:  # noqa: BLE001 - a missing/bad source is non-fatal
        return None, "source axon: " + _clean_message(exc)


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
            "Render complete-axon/principal-skeleton comparison panels from "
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
        help="maximum number of skeletons (default: compare.max_examples in YAML)",
    )
    parser.add_argument(
        "--no-source",
        action="store_true",
        help="draw skeletons without loading their complete source axons",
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
        limit = config.compare.max_examples if args.limit is None else args.limit
        if limit < 1:
            raise CompareError("--limit must be positive")
        records, summary_path = load_records(
            args.input,
            summary=args.summary,
            data_dir=args.data_dir,
            recursive=args.recursive,
        )
        records = _region_filter(records, args.region)
        if not records:
            raise CompareError(
                f"no SKELETON SWC files found under {args.input}; "
                "run scripts/02_extract_skeletons.py first"
            )
        records = records[:limit]
        output_dir = args.output.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        extension = config.format
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {_clean_message(exc)}", file=sys.stderr)
        return 2

    stems = _unique_stems(records)
    rows: list[dict[str, Any]] = []
    examples: list[tuple[str, Any, Any | None]] = []
    individual_paths: list[str] = []
    warnings: list[str] = []
    failed = 0

    for record, stem in zip(records, stems):
        row: dict[str, Any] = {column: "" for column in METRIC_COLUMNS}
        row.update(
            {
                "dataset_id": record.dataset_id,
                "region": record.region,
                "skeleton_file": str(record.skeleton_path),
                "source_file": str(record.source_path) if record.source_path else "",
            }
        )
        try:
            skeleton_tree = read_skeleton(record)
            axon_tree, warning = _load_source(
                record, config, no_source=bool(args.no_source)
            )
            if warning:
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
                        "length_ratio": (
                            skeleton_metrics.path_length_um
                            / axon_metrics.path_length_um
                            if axon_metrics.path_length_um
                            else ""
                        ),
                    }
                )

            label = record.stem
            if record.dataset_id:
                label = f"{record.dataset_id} / {label}"
            panel_path = output_dir / f"{stem}_compare.{extension}"
            render_comparison_panel(
                axon_tree,
                skeleton_tree,
                panel_path,
                config=config,
                title=label,
            )
            row["status"] = "ok"
            row["output_figure"] = str(panel_path)
            individual_paths.append(str(panel_path))
            examples.append((label, skeleton_tree, axon_tree))
            print(f"OK {record.skeleton_path} -> {panel_path}")
        except Exception as exc:  # noqa: BLE001 - continue the batch
            failed += 1
            row["status"] = "failed"
            row["warning"] = _clean_message(exc)
            warnings.append(f"{record.skeleton_path}: {row['warning']}")
            print(f"FAIL {record.skeleton_path}: {row['warning']}", file=sys.stderr)
        rows.append(row)

    gallery_path: Path | None = None
    gallery_error = ""
    if examples:
        try:
            gallery_path = render_comparison_gallery(
                examples,
                output_dir / f"compare_gallery.{extension}",
                config=config,
            )
            print(f"Gallery: {gallery_path}")
        except Exception as exc:  # noqa: BLE001
            gallery_error = _clean_message(exc)
            warnings.append(f"gallery: {gallery_error}")
            failed += 1

    metrics_path = _write_metrics(output_dir / "compare_metrics.csv", rows)
    summary_payload = {
        "input": str(args.input.resolve()),
        "extraction_summary": str(summary_path) if summary_path is not None else None,
        "config_path": str(config_path),
        "config": config.to_dict(),
        "counts": {
            "selected": len(records),
            "success": len(examples),
            "failed": failed,
        },
        "outputs": {
            "gallery": str(gallery_path) if gallery_path is not None else None,
            "metrics": str(metrics_path),
            "individual": individual_paths,
        },
        "warnings": warnings,
    }
    summary_out = output_dir / "compare_run.json"
    with summary_out.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(
        f"Rendered {len(examples)} of {len(records)} comparison panel(s); "
        f"{failed} failure(s)."
    )
    print(f"Gallery: {gallery_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Run summary: {summary_out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
