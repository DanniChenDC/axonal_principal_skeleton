#!/usr/bin/env python3
"""Batch-extract principal skeletons (manuscript Algorithm 1).

Inputs can be one SWC file, a directory of SWCs, or the ``status=valid`` rows
of the preparation manifest written by ``01_prepare_data.py``.  For every
input the script writes one connected principal-skeleton SWC.  A batch summary
is always written; selected examples can additionally receive a step-by-step
JSON report, a bifurcation-density CSV, and a four-panel diagnostic PNG.

Examples
--------
Inspect a few axons (manual verification)::

    python scripts/02_extract_skeletons.py \
        --input data/raw/peng2021 --limit 3 --inspect 3

Process all validated SWCs from the preparation manifest::

    python scripts/02_extract_skeletons.py --manifest data/processed/swc_manifest.csv

Whole-neuron source SWCs are reduced to their type-2 axon plus required
ancestors (including the soma) before Algorithm 1 runs, matching the reference
``CutByType(2)`` step.  Pass ``--no-axon-filter`` to use the full input tree.

The default output root is ``results/skeletons``; skeletons retain original
SWC node identifiers and are written with the configured SWC type (6 by
default).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from axonal_principal_skeleton.extraction import (  # noqa: E402
    ExtractionConfig,
    SkeletonExtractionResult,
    cut_by_type,
    extract_principal_skeleton,
    load_extraction_config,
    read_swc,
)

__all__ = [
    "InputItem",
    "SUMMARY_COLUMNS",
    "main",
]

DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "skeletons"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "processed" / "swc_manifest.csv"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "extraction.yaml"
DEFAULT_SUFFIX = "_principal"

SUMMARY_COLUMNS = [
    "status",
    "dataset_id",
    "input_file",
    "output_file",
    "message",
    "warning",
    "n_nodes_input",
    "n_leaves_input",
    "n_bifurcations_input",
    "primary_initial_length_um",
    "farthest_leaf_id",
    "primary_cutoff_id",
    "primary_truncated",
    "primary_path_length_um",
    "primary_bifurcation_count",
    "kde_threshold",
    "n_subtree_candidates",
    "n_subtrees_selected",
    "subtree_max_length_um",
    "subtree_relative_threshold_um",
    "skeleton_nodes",
    "skeleton_length_um",
    "intermediate_json",
    "intermediate_density_csv",
    "intermediate_preview_png",
]


class BatchError(RuntimeError):
    """A configuration or input-discovery problem that stops the batch."""


@dataclass(frozen=True)
class InputItem:
    """One discovered input and its relative output location."""

    path: Path
    dataset_id: str
    output_relative: Path


def _clean_message(exc: BaseException, limit: int = 800) -> str:
    message = " ".join(str(exc).split())
    if len(message) > limit:
        message = message[: limit - 3] + "..."
    return message


def _safe_component(value: str, fallback: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in value.strip()
    )
    if not cleaned or cleaned.strip(".") == "" or cleaned in {".", ".."}:
        return fallback
    return cleaned


def _validate_suffix(suffix: str) -> str:
    if "/" in suffix or "\\" in suffix:
        raise BatchError("--suffix must not contain path separators")
    return suffix


def _read_manifest(
    manifest_path: Path,
    data_dir: Path,
    dataset_ids: set[str] | None,
    suffix: str,
) -> list[InputItem]:
    if not manifest_path.is_file():
        raise BatchError(f"manifest not found: {manifest_path}")
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise BatchError(f"manifest has no header: {manifest_path}")
            required = {"status", "swc_file"}
            missing = sorted(required.difference(reader.fieldnames))
            if missing:
                raise BatchError(
                    f"manifest {manifest_path} is missing column(s): {', '.join(missing)}"
                )
            rows = list(reader)
    except OSError as exc:
        raise BatchError(f"cannot read manifest {manifest_path}: {exc}") from exc

    items: list[InputItem] = []
    for row in rows:
        if (row.get("status") or "").strip() != "valid":
            continue
        dataset_id = (row.get("dataset_id") or "").strip()
        if dataset_ids is not None and dataset_id not in dataset_ids:
            continue
        swc_file = (row.get("swc_file") or "").strip()
        if not swc_file:
            continue
        path = Path(swc_file)
        if not path.is_absolute():
            path = data_dir / path
        output_name = f"{path.stem}{suffix}.swc"
        output_relative = Path(_safe_component(dataset_id, "manifest")) / output_name
        items.append(
            InputItem(
                path=path,
                dataset_id=dataset_id,
                output_relative=output_relative,
            )
        )
    return sorted(items, key=lambda item: str(item.path).lower())


def _discover_directory(
    input_dir: Path,
    output_dir: Path,
    recursive: bool,
    suffix: str,
) -> list[InputItem]:
    if not input_dir.is_dir():
        raise BatchError(f"input directory not found: {input_dir}")

    output_resolved = output_dir.resolve()
    candidates: list[Path] = []
    iterator: Iterable[Path] = input_dir.rglob("*") if recursive else input_dir.iterdir()
    for path in iterator:
        if not path.is_file() or path.suffix.lower() != ".swc":
            continue
        try:
            if path.resolve().is_relative_to(output_resolved):
                continue
        except OSError:
            pass
        candidates.append(path)

    items: list[InputItem] = []
    for path in sorted(candidates, key=lambda value: str(value).lower()):
        try:
            relative = path.resolve().relative_to(input_dir.resolve())
        except ValueError:
            relative = Path(path.name)
        output_relative = relative.parent / f"{relative.stem}{suffix}.swc"
        items.append(
            InputItem(
                path=path,
                dataset_id="",
                output_relative=output_relative,
            )
        )
    return items


def _discover_inputs(
    *,
    input_path: Path | None,
    manifest_path: Path | None,
    data_dir: Path,
    output_dir: Path,
    recursive: bool,
    suffix: str,
    dataset_ids: set[str] | None,
    limit: int | None,
) -> tuple[list[InputItem], str]:
    if input_path is not None and manifest_path is not None:
        raise BatchError("use either --input or --manifest, not both")
    if dataset_ids is not None and input_path is not None:
        raise BatchError("--datasets applies only to --manifest input")

    if input_path is not None:
        if input_path.is_file():
            if input_path.suffix.lower() != ".swc":
                raise BatchError(f"input file is not an SWC: {input_path}")
            items = [
                InputItem(
                    path=input_path,
                    dataset_id="",
                    output_relative=Path(f"{input_path.stem}{suffix}.swc"),
                )
            ]
            mode = "file"
        elif input_path.is_dir():
            items = _discover_directory(input_path, output_dir, recursive, suffix)
            mode = "directory"
        else:
            raise BatchError(f"input not found: {input_path}")
    else:
        resolved_manifest = manifest_path or DEFAULT_MANIFEST
        items = _read_manifest(
            resolved_manifest,
            data_dir,
            dataset_ids,
            suffix,
        )
        mode = "manifest"

    if limit is not None:
        if limit < 0:
            raise BatchError("--limit must be non-negative")
        items = items[:limit]
    return items, mode


def _prepare_axon_tree(tree: Any, axon_type: int | None) -> tuple[Any, str]:
    """Apply the reference workflow's type-based axon isolation.

    The extraction core accepts an axon tree.  Whole-neuron source SWCs can
    also contain dendrites, so the batch adapter follows the reference
    ``CutByType(2)`` step by default.  If a file has no nodes of the requested
    type, the full tree is used and a warning is recorded; this keeps the
    adapter usable for SWCs that were already exported as an axon tree without
    type-2 labels.
    """
    if axon_type is None:
        return tree, ""
    if not bool((tree.types == axon_type).any()):
        return tree, f"no SWC type {axon_type} nodes; used the full input tree"
    return cut_by_type(tree, axon_type), ""


def _density_csv(
    result: SkeletonExtractionResult,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    profile = result.primary.density_profile
    fieldnames = [
        "node_id",
        "position",
        "density",
        "baseline",
        "threshold",
        "is_qualifying",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        if profile is None:
            return output_path
        qualifying = set(profile.qualifying_indices)
        for index, node_id in enumerate(result.primary.bifurcation_ids):
            writer.writerow(
                {
                    "node_id": node_id,
                    "position": profile.positions[index],
                    "density": profile.density[index],
                    "baseline": profile.baseline[index],
                    "threshold": profile.threshold,
                    "is_qualifying": str(index in qualifying).lower(),
                }
            )
    return output_path


def _write_diagnostics(
    item: InputItem,
    output_relative: Path,
    output_path: Path,
    result: SkeletonExtractionResult,
    intermediate_dir: Path,
    *,
    make_preview: bool,
) -> tuple[Path, Path, Path | None]:
    report_path = intermediate_dir / output_relative.with_suffix(".json")
    density_path = intermediate_dir / output_relative.with_name(
        output_relative.stem + "_density.csv"
    )
    preview_path = intermediate_dir / output_relative.with_suffix(".png")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = result.to_dict()
    report["input_file"] = str(item.path)
    report["output_file"] = str(output_path)
    report["dataset_id"] = item.dataset_id
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    _density_csv(result, density_path)

    written_preview: Path | None = None
    if make_preview:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        _save_preview(result, preview_path)
        written_preview = preview_path
    return report_path, density_path, written_preview


def _draw_edges(ax: Any, tree: Any, node_ids: Sequence[int], **kwargs: Any) -> None:
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    segments = []
    for node_id in node_ids:
        node = tree.node(node_id)
        parent = node.parent()
        if parent is not None:
            segments.append([parent.xyz(), node.xyz()])
    if segments:
        ax.add_collection3d(Line3DCollection(segments, **kwargs))


def _set_3d_view(ax: Any, tree: Any) -> None:
    import numpy as np

    xyz = np.asarray(tree.xyz, dtype=float)
    minimum = xyz.min(axis=0)
    maximum = xyz.max(axis=0)
    spans = np.maximum(maximum - minimum, 1.0)
    margin = spans * 0.04
    ax.set_xlim(minimum[0] - margin[0], maximum[0] + margin[0])
    ax.set_ylim(minimum[1] - margin[1], maximum[1] + margin[1])
    ax.set_zlim(minimum[2] - margin[2], maximum[2] + margin[2])
    ax.set_box_aspect(tuple(spans / spans.max()))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("none")
    ax.view_init(elev=24, azim=-58)


def _plot_path(
    ax: Any,
    tree: Any,
    path_ids: Sequence[int],
    **kwargs: Any,
) -> None:
    import numpy as np

    xyz = np.asarray([tree.node(node_id).xyz() for node_id in path_ids])
    ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], **kwargs)


def _save_preview(result: SkeletonExtractionResult, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tree = result.tree
    primary = result.primary
    selection = result.selection
    figure = plt.figure(figsize=(13.5, 10.5), constrained_layout=True)
    figure.suptitle(
        f"Principal-skeleton diagnostics: {Path(tree.source).name}",
        fontsize=13,
    )

    ax_a = figure.add_subplot(2, 2, 1, projection="3d")
    _draw_edges(ax_a, tree, tree.ids, colors="#427AB2", linewidths=0.6, alpha=0.28)
    _plot_path(
        ax_a,
        tree,
        primary.initial_path_ids,
        color="#E9A23B",
        linewidth=1.8,
        linestyle="--",
        alpha=0.9,
        label="Initial longest path",
    )
    _plot_path(
        ax_a,
        tree,
        primary.path_ids,
        color="#E53528",
        linewidth=2.6,
        label="Retained primary path P",
    )
    cutoff = tree.node(primary.cutoff_id)
    ax_a.scatter(
        [cutoff.x],
        [cutoff.y],
        [cutoff.z],
        color="#00695C",
        marker="D",
        s=60,
        label="Cutoff node",
        depthshade=False,
    )
    far_leaf = tree.node(primary.farthest_leaf_id)
    ax_a.scatter(
        [far_leaf.x],
        [far_leaf.y],
        [far_leaf.z],
        color="#00695C",
        marker="*",
        s=110,
        label="Farthest leaf",
        depthshade=False,
    )
    _set_3d_view(ax_a, tree)
    ax_a.set_title("(a) Longest path and density cutoff", fontsize=11)
    ax_a.legend(loc="upper left", fontsize=7, frameon=False)

    ax_b = figure.add_subplot(2, 2, 2, projection="3d")
    _draw_edges(ax_b, tree, tree.ids, colors="#427AB2", linewidths=0.6, alpha=0.24)
    _plot_path(
        ax_b,
        tree,
        primary.path_ids,
        color="#E53528",
        linewidth=2.4,
        label="Primary path P",
    )
    selected = set(selection.selected_indices)
    labelled_unselected = False
    labelled_selected = False
    for index, candidate in enumerate(selection.candidates):
        candidate_ids = (candidate.attachment_id, *candidate.path_ids)
        if index in selected:
            _plot_path(
                ax_b,
                tree,
                candidate_ids,
                color="#E9A23B",
                linewidth=2.2,
                linestyle="-",
                label=None if labelled_selected else "Selected subtree path",
            )
            labelled_selected = True
        else:
            _plot_path(
                ax_b,
                tree,
                candidate_ids,
                color="#7A7A7A",
                linewidth=1.2,
                linestyle="--",
                label=None if labelled_unselected else "Unselected subtree path",
            )
            labelled_unselected = True
    _set_3d_view(ax_b, tree)
    ax_b.set_title(
        "(b) Attached subtree candidates "
        f"({len(selection.candidates)} found, {selection.selected_count} selected)",
        fontsize=11,
    )
    ax_b.legend(loc="upper left", fontsize=7, frameon=False)

    ax_c = figure.add_subplot(2, 2, 3, projection="3d")
    _draw_edges(ax_c, tree, tree.ids, colors="#427AB2", linewidths=0.6, alpha=0.24)
    _draw_edges(
        ax_c,
        tree,
        result.skeleton_ids,
        colors="#E53528",
        linewidths=2.4,
        alpha=1.0,
        zorder=5,
    )
    _set_3d_view(ax_c, tree)
    ax_c.set_title(
        f"(c) Final skeleton ({result.n_nodes} nodes, "
        f"{result.skeleton_length:.1f} um)",
        fontsize=11,
    )

    ax_d = figure.add_subplot(2, 2, 4)
    profile = primary.density_profile
    if profile is None:
        ax_d.text(
            0.5,
            0.5,
            "Density step skipped:\n" + (primary.fallback_reason or "no KDE profile"),
            ha="center",
            va="center",
            transform=ax_d.transAxes,
        )
        ax_d.set_axis_off()
    else:
        import numpy as np

        positions = np.asarray(profile.positions, dtype=float)
        baseline = np.asarray(profile.baseline, dtype=float)
        qualifying = set(profile.qualifying_indices)
        below = [index for index in range(len(positions)) if index not in qualifying]
        above = sorted(qualifying)
        ax_d.scatter(
            positions[below],
            baseline[below],
            color="#C9B47A",
            marker="v",
            s=40,
            label="Below threshold",
        )
        ax_d.scatter(
            positions[above],
            baseline[above],
            color="#B8861C",
            marker="v",
            s=55,
            label="Qualifying (rho_tilde >= tau)",
        )
        ax_d.axhline(
            profile.threshold,
            color="#6F6F6F",
            linestyle="--",
            linewidth=1.2,
            label=f"tau = {profile.threshold:.6g}",
        )
        if primary.truncated:
            cutoff_position = positions[
                primary.bifurcation_ids.index(primary.cutoff_id)
            ]
            ax_d.axvline(
                cutoff_position,
                color="#00695C",
                linestyle=":",
                linewidth=1.6,
                label="Cutoff",
            )
        ax_d.set_xlabel("Scalar position (leaf -> soma)")
        ax_d.set_ylabel("Baseline-subtracted density")
        ax_d.set_title(
            f"(d) Bifurcation KDE (Scott h={profile.bandwidth:.4g})",
            fontsize=11,
        )
        ax_d.legend(fontsize=7, frameon=False)

    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _row_template(
    item: InputItem,
    output_path: Path,
) -> dict[str, Any]:
    row: dict[str, Any] = {column: "" for column in SUMMARY_COLUMNS}
    row.update(
        {
            "dataset_id": item.dataset_id,
            "input_file": str(item.path),
            "output_file": str(output_path),
        }
    )
    return row


def _apply_result_to_row(
    row: dict[str, Any],
    result: SkeletonExtractionResult,
) -> None:
    primary = result.primary
    selection = result.selection
    row.update(
        {
            "n_nodes_input": result.tree.n_nodes,
            "n_leaves_input": int(result.tree.leaf_ids.size),
            "n_bifurcations_input": int(result.tree.bifurcation_ids.size),
            "primary_initial_length_um": primary.initial_length,
            "farthest_leaf_id": primary.farthest_leaf_id,
            "primary_cutoff_id": primary.cutoff_id,
            "primary_truncated": str(primary.truncated).lower(),
            "primary_path_length_um": primary.path_length,
            "primary_bifurcation_count": len(primary.bifurcation_ids),
            "kde_threshold": (
                "" if primary.density_profile is None else primary.density_profile.threshold
            ),
            "n_subtree_candidates": len(selection.candidates),
            "n_subtrees_selected": selection.selected_count,
            "subtree_max_length_um": selection.max_length,
            "subtree_relative_threshold_um": (
                "" if selection.relative_length_threshold is None
                else selection.relative_length_threshold
            ),
            "skeleton_nodes": result.n_nodes,
            "skeleton_length_um": result.skeleton_length,
        }
    )


def _write_summary(
    rows: Sequence[dict[str, Any]],
    output_dir: Path,
    *,
    mode: str,
    config_path: Path,
    config: ExtractionConfig,
    counts: dict[str, int],
    inspected: int,
    preview_enabled: bool,
    axon_type: int | None,
) -> tuple[Path, Path]:
    summary_csv = output_dir / "extraction_summary.csv"
    summary_json = output_dir / "extraction_summary.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "mode": mode,
        "config_path": str(config_path),
        "config": config.to_dict(),
        "counts": counts,
        "inspected": inspected,
        "preview_enabled": preview_enabled,
        "axon_type": axon_type,
        "summary_csv": str(summary_csv),
        "summary_json": str(summary_json),
    }
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return summary_csv, summary_json


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract principal skeletons from one SWC, a directory of SWCs, "
            "or valid rows of a preparation manifest."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="one SWC file or a directory of SWCs",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "preparation manifest CSV; only status=valid rows are processed "
            f"(default when --input is omitted: {DEFAULT_MANIFEST})"
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="dataset root used to resolve relative manifest paths",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="YAML configuration (default: configs/extraction.yaml)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="output directory (default: results/skeletons)",
    )
    parser.add_argument(
        "--suffix",
        default=DEFAULT_SUFFIX,
        help=f"suffix appended to each skeleton filename (default: {DEFAULT_SUFFIX})",
    )
    parser.add_argument(
        "--datasets",
        default="",
        help="comma-separated dataset ids to keep when reading a manifest",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="process at most this many discovered inputs (useful for samples)",
    )
    parser.add_argument(
        "--no-recursive",
        dest="recursive",
        action="store_false",
        help="when --input is a directory, do not descend into subdirectories",
    )
    parser.set_defaults(recursive=True)
    parser.add_argument(
        "--axon-type",
        type=int,
        default=2,
        help=(
            "SWC type used to isolate the axon before extraction "
            "(default: 2; type-1 soma/root ancestors are preserved)"
        ),
    )
    parser.add_argument(
        "--no-axon-filter",
        action="store_true",
        help="extract from the full input tree instead of isolating --axon-type",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing skeleton outputs (default: skip them)",
    )
    parser.add_argument(
        "--inspect",
        type=int,
        default=0,
        help="save JSON, density CSV, and preview for the first N extracted files",
    )
    parser.add_argument(
        "--intermediate-dir",
        type=Path,
        default=None,
        help="diagnostic output directory (default: <output>/intermediates)",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="with --inspect, skip the diagnostic PNG",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="stop at the first failed file",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print one progress line per input file",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        suffix = _validate_suffix(args.suffix)
        if args.limit is not None and args.limit < 0:
            raise BatchError("--limit must be non-negative")
        if args.inspect < 0:
            raise BatchError("--inspect must be non-negative")
        axon_type = None if args.no_axon_filter else args.axon_type
        if axon_type is not None and not 0 <= axon_type <= 255:
            raise BatchError("--axon-type must be an integer in [0, 255]")

        config_path = args.config.resolve()
        config = load_extraction_config(config_path)
        output_dir = args.output.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        intermediate_dir = (
            args.intermediate_dir.resolve()
            if args.intermediate_dir is not None
            else output_dir / "intermediates"
        )

        record_sets = [value.strip() for value in args.datasets.split(",") if value.strip()]
        dataset_ids = set(record_sets) or None
        items, mode = _discover_inputs(
            input_path=args.input.resolve() if args.input is not None else None,
            manifest_path=args.manifest.resolve() if args.manifest is not None else None,
            data_dir=args.data_dir.resolve(),
            output_dir=output_dir,
            recursive=args.recursive,
            suffix=suffix,
            dataset_ids=dataset_ids,
            limit=args.limit,
        )
        if not items:
            raise BatchError("no SWC inputs were discovered")
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {_clean_message(exc)}", file=sys.stderr)
        return 2

    rows: list[dict[str, Any]] = []
    counts = {
        "discovered": len(items),
        "total": 0,
        "extracted": 0,
        "skipped": 0,
        "failed": 0,
    }
    inspected = 0
    preview_enabled = not args.no_preview

    for item in items:
        output_path = output_dir / item.output_relative
        row = _row_template(item, output_path)

        if output_path.resolve() == item.path.resolve():
            row["status"] = "failed"
            row["message"] = "output path would overwrite the input SWC"
            counts["failed"] += 1
            rows.append(row)
            if args.fail_fast:
                break
            continue

        if output_path.exists() and not args.overwrite:
            row["status"] = "skipped"
            row["message"] = "output exists; use --overwrite to replace"
            counts["skipped"] += 1
            rows.append(row)
            if args.verbose:
                print(f"SKIP {item.path}")
            continue

        try:
            tree = read_swc(item.path)
            tree, filter_warning = _prepare_axon_tree(tree, axon_type)
            if filter_warning:
                row["warning"] = filter_warning
            result = extract_principal_skeleton(tree, config)
            output_path = result.write_swc(output_path)
            row["output_file"] = str(output_path)
            _apply_result_to_row(row, result)
            row["status"] = "ok"
            counts["extracted"] += 1

            if inspected < args.inspect:
                try:
                    report_path, density_path, preview_path = _write_diagnostics(
                        item,
                        item.output_relative,
                        output_path,
                        result,
                        intermediate_dir,
                        make_preview=preview_enabled,
                    )
                    row["intermediate_json"] = str(report_path)
                    row["intermediate_density_csv"] = str(density_path)
                    if preview_path is not None:
                        row["intermediate_preview_png"] = str(preview_path)
                except Exception as exc:  # noqa: BLE001 - diagnostics are non-fatal
                    diagnostic_warning = "diagnostics: " + _clean_message(exc)
                    if row["warning"]:
                        row["warning"] = row["warning"] + "; " + diagnostic_warning
                    else:
                        row["warning"] = diagnostic_warning
                inspected += 1

            if args.verbose:
                print(
                    f"OK {item.path} -> {output_path} "
                    f"(primary={result.primary.path_length:.2f}, "
                    f"skeleton={result.skeleton_length:.2f}, "
                    f"nodes={result.n_nodes}, "
                    f"subtrees={result.selection.selected_count}/"
                    f"{len(result.selection.candidates)})"
                )
        except Exception as exc:  # noqa: BLE001 - continue batch on bad input
            row["status"] = "failed"
            row["message"] = _clean_message(exc)
            counts["failed"] += 1
            if args.verbose:
                print(f"FAIL {item.path}: {row['message']}", file=sys.stderr)
        rows.append(row)
        if args.fail_fast and row["status"] == "failed":
            break

    counts["total"] = len(rows)
    try:
        summary_csv, summary_json = _write_summary(
            rows,
            output_dir,
            mode=mode,
            config_path=config_path,
            config=config,
            counts=counts,
            inspected=inspected,
            preview_enabled=preview_enabled,
            axon_type=axon_type,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: cannot write summary: {_clean_message(exc)}", file=sys.stderr)
        return 2

    print(
        f"Processed {counts['total']} of {counts['discovered']} SWC file(s): "
        f"{counts['extracted']} extracted, "
        f"{counts['skipped']} skipped, "
        f"{counts['failed']} failed."
    )
    print(f"Summary: {summary_csv}")
    print(f"Summary JSON: {summary_json}")
    if inspected:
        print(f"Diagnostics for {inspected} file(s): {intermediate_dir}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
