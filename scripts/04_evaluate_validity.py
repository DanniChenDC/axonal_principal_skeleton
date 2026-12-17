#!/usr/bin/env python3
"""Evaluate PSValidity across methods (manuscript Table 2).

Two input modes are supported:

1. ``--pairs pair_manifest.csv`` evaluates arbitrary method outputs described by
   the pair-manifest format in ``metrics/pairs.py`` (standalone or marked SWCs).
2. ``--prepared-manifest`` plus ``--extraction-summary`` joins the outputs of
   scripts 01 and 02 for the project's own method.

For every pair the script records PSSimplicity, symmetric Hausdorff distance,
and PSValidity.  It writes a per-axon table, a regional summary, a formatted
Table-2-style CSV, and a JSON summary.  Rows without a configured major region
or with an undefined PSValidity remain in the per-axon output but are excluded
from the paper tables and counted in the summary.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from axonal_principal_skeleton.metrics import (  # noqa: E402
    EvaluationPair,
    MetricsConfig,
    aggregate_by_region,
    evaluate_validity,
    format_validity_table,
    load_metrics_config,
    load_pair_trees,
    order_methods,
    resolve_evaluation_pairs,
    write_pairs_manifest,
)

__all__ = [
    "PER_AXON_COLUMNS",
    "main",
]

DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "tables"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "metrics.yaml"

PER_AXON_COLUMNS = [
    "status",
    "method",
    "method_label",
    "dataset_id",
    "nrn_file_name",
    "region",
    "axon_file",
    "skeleton_file",
    "skeleton_format",
    "skeleton_nodes",
    "axon_nodes",
    "skeleton_length",
    "skeleton_volume",
    "ps_simplicity",
    "hausdorff",
    "ps_validity",
    "ps_validity_defined",
    "error",
]


class ValidityBatchError(RuntimeError):
    """A configuration/input problem that stops the batch before evaluation."""


def _clean_message(exc: BaseException, limit: int = 800) -> str:
    message = " ".join(str(exc).split())
    if len(message) > limit:
        message = message[: limit - 3] + "..."
    return message


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _base_row(pair: EvaluationPair, config: MetricsConfig) -> dict[str, Any]:
    return {
        "status": "error",
        "method": pair.method,
        "method_label": config.method_label(pair.method),
        "dataset_id": pair.dataset_id,
        "nrn_file_name": pair.nrn_file_name,
        "region": pair.region,
        "axon_file": str(pair.axon_file),
        "skeleton_file": str(pair.skeleton_file),
        "skeleton_format": pair.skeleton_format,
        "skeleton_nodes": "",
        "axon_nodes": "",
        "skeleton_length": "",
        "skeleton_volume": "",
        "ps_simplicity": "",
        "hausdorff": "",
        "ps_validity": "",
        "ps_validity_defined": "",
        "error": "",
    }


def _evaluate_pair(pair: EvaluationPair, config: MetricsConfig) -> dict[str, Any]:
    row = _base_row(pair, config)
    try:
        skeleton_tree, axon_tree = load_pair_trees(pair)
        result = evaluate_validity(skeleton_tree, axon_tree)
        row.update(
            {
                "status": "ok",
                "skeleton_nodes": skeleton_tree.n_nodes,
                "axon_nodes": axon_tree.n_nodes,
                "skeleton_length": result.skeleton_length,
                "skeleton_volume": result.skeleton_volume,
                "ps_simplicity": result.ps_simplicity,
                "hausdorff": result.hausdorff,
                "ps_validity": result.ps_validity,
                "ps_validity_defined": result.is_defined,
            }
        )
    except Exception as exc:  # noqa: BLE001 - per-pair failure must not stop batch
        row["error"] = _clean_message(exc)
    return row


def _run_pairs(
    pairs: Sequence[EvaluationPair],
    config: MetricsConfig,
    *,
    workers: int,
    verbose: bool,
) -> list[dict[str, Any]]:
    if workers <= 1:
        rows = []
        for index, pair in enumerate(pairs, start=1):
            row = _evaluate_pair(pair, config)
            rows.append(row)
            if verbose:
                print(
                    f"[{index}/{len(pairs)}] {row['status'].upper()} "
                    f"{pair.method} {pair.nrn_file_name}",
                    flush=True,
                )
        return rows

    from concurrent.futures import ThreadPoolExecutor

    rows: list[dict[str, Any]] = [None] * len(pairs)  # type: ignore[list-item]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, row in enumerate(
            executor.map(
                lambda pair: _evaluate_pair(pair, config),
                pairs,
            ),
            start=1,
        ):
            rows[index - 1] = row
            if verbose:
                print(
                    f"[{index}/{len(pairs)}] {row['status'].upper()} "
                    f"{row['method']} {row['nrn_file_name']}",
                    flush=True,
                )
    return rows


def _write_outputs(
    rows: Sequence[dict[str, Any]],
    *,
    pairs: Sequence[EvaluationPair],
    config: MetricsConfig,
    config_path: Path,
    output_dir: Path,
    mode: str,
    save_pairs_path: Path | None,
    workers: int,
) -> tuple[Path, Path, Path, Path, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=PER_AXON_COLUMNS)
    per_axon_path = output_dir / "ps_validity_per_axon.csv"
    frame.to_csv(per_axon_path, index=False, encoding="utf-8")

    present_methods = {row["method"] for row in rows}
    methods = order_methods(present_methods, config)
    labels = [config.method_label(method) for method in methods]

    ok = frame[frame["status"] == "ok"].copy()
    numeric_validity = pd.to_numeric(ok["ps_validity"], errors="coerce")
    region_valid = ok["region"].isin(config.regions)
    defined = numeric_validity.notna() & numeric_validity.map(_finite)
    excluded_no_region = int((~region_valid).sum())
    excluded_undefined = int((~defined).sum())
    valid = ok[region_valid & defined].copy()

    summary = aggregate_by_region(
        valid,
        ["ps_simplicity", "hausdorff", "ps_validity"],
        config=config,
        methods=methods,
        include_all_regions=True,
        ddof=config.std_ddof,
    )
    table = format_validity_table(
        summary,
        config=config,
        methods=methods,
        include_all_regions=True,
    )

    by_region_path = output_dir / "ps_validity_by_region.csv"
    table2_path = output_dir / "table2_ps_validity.csv"
    summary_path = output_dir / "ps_validity_summary.json"
    summary.to_csv(by_region_path, index=False, encoding="utf-8")
    table.to_csv(table2_path, index=False, encoding="utf-8")

    pair_manifest_path = None
    if save_pairs_path is not None:
        pair_manifest_path = write_pairs_manifest(pairs, save_pairs_path)

    counts = {
        "pairs": len(pairs),
        "ok": int((frame["status"] == "ok").sum()),
        "failed": int((frame["status"] != "ok").sum()),
        "excluded_no_region": excluded_no_region,
        "excluded_undefined_validity": excluded_undefined,
        "used_in_regional_table": int(len(valid)),
    }
    payload = {
        "mode": mode,
        "config_path": str(config_path),
        "config": config.to_dict(),
        "counts": counts,
        "methods": [
            {"key": method, "label": config.method_label(method)} for method in methods
        ],
        "workers": workers,
        "outputs": {
            "per_axon": str(per_axon_path),
            "by_region": str(by_region_path),
            "table2": str(table2_path),
            "summary": str(summary_path),
            "pairs_manifest": (
                None if pair_manifest_path is None else str(pair_manifest_path)
            ),
        },
        "table2_columns": ["Region", *labels],
    }
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return per_axon_path, by_region_path, table2_path, summary_path, payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute PSSimplicity, Hausdorff distance, and PSValidity for "
            "axon/principal-skeleton pairs and aggregate by major brain region."
        )
    )
    parser.add_argument(
        "--pairs",
        type=Path,
        default=None,
        help="pair manifest CSV for arbitrary methods/output formats",
    )
    parser.add_argument(
        "--prepared-manifest",
        type=Path,
        default=None,
        help="script 01 swc_manifest.csv, used for automatic pairing and regions",
    )
    parser.add_argument(
        "--extraction-summary",
        type=Path,
        default=None,
        help="script 02 extraction_summary.csv, used for automatic pairing",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="metrics YAML configuration (default: configs/metrics.yaml)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="output directory (default: results/tables)",
    )
    parser.add_argument(
        "--methods",
        default="",
        help="comma-separated method keys to evaluate (default: all)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="evaluate at most this many pairs (small-sample smoke test)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel worker threads for file loading/metric computation",
    )
    parser.add_argument(
        "--save-pairs",
        type=Path,
        default=None,
        help="write the selected pairs to this manifest CSV",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print one progress line per pair",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.workers < 1:
            raise ValidityBatchError("--workers must be at least one")
        config_path = args.config.resolve()
        config = load_metrics_config(config_path)
        output_dir = args.output.resolve()
        methods = [part.strip() for part in args.methods.split(",") if part.strip()]
        pairs, mode = resolve_evaluation_pairs(
            config,
            pairs_manifest=args.pairs,
            prepared_manifest=args.prepared_manifest,
            extraction_summary=args.extraction_summary,
            methods=methods or None,
            limit=args.limit,
        )
        pairs = list(pairs)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {_clean_message(exc)}", file=sys.stderr)
        return 2

    rows = _run_pairs(
        pairs,
        config,
        workers=args.workers,
        verbose=args.verbose,
    )
    try:
        per_axon_path, by_region_path, table2_path, summary_path, payload = _write_outputs(
            rows,
            pairs=pairs,
            config=config,
            config_path=config_path,
            output_dir=output_dir,
            mode=mode,
            save_pairs_path=args.save_pairs,
            workers=args.workers,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: cannot write outputs: {_clean_message(exc)}", file=sys.stderr)
        return 2

    counts = payload["counts"]
    print(
        f"Evaluated {counts['pairs']} pair(s): {counts['ok']} evaluated, "
        f"{counts['failed']} failed; {counts['used_in_regional_table']} used for "
        "regional Table 2."
    )
    print(f"Per-axon: {per_axon_path}")
    print(f"By region: {by_region_path}")
    print(f"Table 2: {table2_path}")
    print(f"Summary: {summary_path}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
