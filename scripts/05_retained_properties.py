#!/usr/bin/env python3
"""Compute retained morphological properties (manuscript Table 3).

For the selected method, each axon/skeleton pair contributes three ratios:
retained path length, bifurcation count, and axis-aligned bounding-box volume.
Regional values are unweighted means over axons, matching the manuscript, and
are reported both as numeric statistics and as the paper's percentage table.

Inputs follow the same pair-manifest / script-01-plus-script-02 conventions as
``04_evaluate_validity.py``.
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
    format_retained_table,
    load_metrics_config,
    load_pair_trees,
    resolve_evaluation_pairs,
    retained_ratios,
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
    "axon_length",
    "skeleton_bifurcations",
    "axon_bifurcations",
    "skeleton_volume",
    "axon_volume",
    "path_length",
    "bifurcations",
    "volume",
    "all_ratios_defined",
    "error",
]


class RetainedBatchError(RuntimeError):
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


def _select_method(
    pairs: Sequence[EvaluationPair],
    *,
    requested: str | None,
    config: MetricsConfig,
) -> str:
    present = {pair.method for pair in pairs}
    if requested:
        if requested not in present:
            raise RetainedBatchError(
                f"requested method {requested!r} is not present; "
                f"available: {', '.join(sorted(present))}"
            )
        return requested
    if config.default_method in present:
        return config.default_method
    if len(present) == 1:
        return next(iter(present))
    raise RetainedBatchError(
        "cannot choose a default method; pass --method. Available: "
        + ", ".join(sorted(present))
    )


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
        "axon_length": "",
        "skeleton_bifurcations": "",
        "axon_bifurcations": "",
        "skeleton_volume": "",
        "axon_volume": "",
        "path_length": "",
        "bifurcations": "",
        "volume": "",
        "all_ratios_defined": "",
        "error": "",
    }


def _evaluate_pair(pair: EvaluationPair, config: MetricsConfig) -> dict[str, Any]:
    row = _base_row(pair, config)
    try:
        skeleton_tree, axon_tree = load_pair_trees(pair)
        ratios = retained_ratios(skeleton_tree, axon_tree)
        row.update(
            {
                "status": "ok",
                "skeleton_nodes": skeleton_tree.n_nodes,
                "axon_nodes": axon_tree.n_nodes,
                "skeleton_length": ratios.skeleton_length,
                "axon_length": ratios.axon_length,
                "skeleton_bifurcations": ratios.skeleton_bifurcations,
                "axon_bifurcations": ratios.axon_bifurcations,
                "skeleton_volume": ratios.skeleton_volume,
                "axon_volume": ratios.axon_volume,
                "path_length": ratios.path_length,
                "bifurcations": ratios.bifurcations,
                "volume": ratios.volume,
                "all_ratios_defined": ratios.is_defined,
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
    method: str,
    config: MetricsConfig,
    config_path: Path,
    output_dir: Path,
    mode: str,
    save_pairs_path: Path | None,
    workers: int,
) -> tuple[Path, Path, Path, Path, Path | None, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=PER_AXON_COLUMNS)
    per_axon_path = output_dir / "retained_ratios_per_axon.csv"
    frame.to_csv(per_axon_path, index=False, encoding="utf-8")

    ok = frame[frame["status"] == "ok"].copy()
    region_valid = ok["region"].isin(config.regions)
    numeric = {
        column: pd.to_numeric(ok[column], errors="coerce")
        for column in ("path_length", "bifurcations", "volume")
    }
    any_defined = pd.concat(
        [values.map(_finite) for values in numeric.values()],
        axis=1,
    ).any(axis=1)
    excluded_no_region = int((~region_valid).sum())
    excluded_undefined = int((~any_defined).sum())
    valid = ok[region_valid & any_defined].copy()

    value_columns = ["path_length", "bifurcations", "volume"]
    summary = aggregate_by_region(
        valid,
        value_columns,
        config=config,
        methods=[method],
        include_all_regions=False,
        ddof=config.std_ddof,
    )
    pooled = aggregate_by_region(
        valid,
        value_columns,
        config=config,
        methods=[method],
        include_all_regions=True,
        ddof=config.std_ddof,
    )
    pooled = pooled[pooled["region"] == config.all_regions_label]
    table = format_retained_table(summary, method=method, config=config)

    by_region_path = output_dir / "retained_properties_by_region.csv"
    pooled_path = output_dir / "retained_properties_all_regions.csv"
    table3_path = output_dir / "table3_retained_properties.csv"
    summary_path = output_dir / "retained_properties_summary.json"
    summary.to_csv(by_region_path, index=False, encoding="utf-8")
    pooled.to_csv(pooled_path, index=False, encoding="utf-8")
    table.to_csv(table3_path, index=False, encoding="utf-8")

    pair_manifest_path = None
    if save_pairs_path is not None:
        pair_manifest_path = write_pairs_manifest(pairs, save_pairs_path)

    counts = {
        "pairs": len(pairs),
        "ok": int((frame["status"] == "ok").sum()),
        "failed": int((frame["status"] != "ok").sum()),
        "excluded_no_region": excluded_no_region,
        "excluded_undefined_ratios": excluded_undefined,
        "used_in_regional_table": int(len(valid)),
    }
    payload = {
        "mode": mode,
        "config_path": str(config_path),
        "config": config.to_dict(),
        "method": method,
        "method_label": config.method_label(method),
        "counts": counts,
        "workers": workers,
        "outputs": {
            "per_axon": str(per_axon_path),
            "by_region": str(by_region_path),
            "all_regions": str(pooled_path),
            "table3": str(table3_path),
            "summary": str(summary_path),
            "pairs_manifest": (
                None if pair_manifest_path is None else str(pair_manifest_path)
            ),
        },
        "table3_columns": [
            "Region",
            "R(Path length)",
            "R(Bifurcations)",
            "R(Volume)",
        ],
    }
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return (
        per_axon_path,
        by_region_path,
        table3_path,
        summary_path,
        pooled_path,
        payload,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute retained path-length, bifurcation, and bounding-box-volume "
            "ratios for a selected method and aggregate by major brain region."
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
        "--method",
        default=None,
        help=(
            "method key to report; defaults to metrics.yaml default_method "
            "when present, otherwise the only method in the input"
        ),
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
            raise RetainedBatchError("--workers must be at least one")
        if args.limit is not None and args.limit < 0:
            raise RetainedBatchError("--limit must be non-negative")
        config_path = args.config.resolve()
        config = load_metrics_config(config_path)
        output_dir = args.output.resolve()
        all_pairs, mode = resolve_evaluation_pairs(
            config,
            pairs_manifest=args.pairs,
            prepared_manifest=args.prepared_manifest,
            extraction_summary=args.extraction_summary,
            limit=None,
        )
        method = _select_method(
            all_pairs,
            requested=args.method,
            config=config,
        )
        pairs = [pair for pair in all_pairs if pair.method == method]
        if args.limit is not None:
            pairs = pairs[: args.limit]
        if not pairs:
            raise RetainedBatchError("no evaluation pairs remain for the selected method")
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
        (
            per_axon_path,
            by_region_path,
            table3_path,
            summary_path,
            pooled_path,
            payload,
        ) = _write_outputs(
            rows,
            pairs=pairs,
            method=method,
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
        f"Evaluated {counts['pairs']} pair(s) for {method}: {counts['ok']} evaluated, "
        f"{counts['failed']} failed; {counts['used_in_regional_table']} used for "
        "regional Table 3."
    )
    print(f"Per-axon: {per_axon_path}")
    print(f"By region: {by_region_path}")
    print(f"Table 3: {table3_path}")
    print(f"Summary: {summary_path}")
    if pooled_path is not None:
        print(f"All regions: {pooled_path}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
