"""Batch task execution for the three baseline decompositions.

The worker function lives in the package (rather than in the command-line
script) so that Windows ``spawn`` workers can import it even when the script is
loaded from a source checkout without an editable install.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .gao import extract_gao_skeleton, load_gao_config
from .liu import extract_liu_skeleton, load_liu_config
from .petkantchin import extract_petkantchin_skeleton, load_petkantchin_config

__all__ = [
    "BASELINE_SPECS",
    "BaselineSpec",
    "SUMMARY_COLUMNS",
    "resolve_baseline_alias",
    "run_baseline_task",
]

SUMMARY_COLUMNS = [
    "status",
    "method",
    "method_alias",
    "dataset_id",
    "region",
    "input_file",
    "output_file",
    "message",
    "n_nodes_axon",
    "n_leaves_axon",
    "n_bifurcations_axon",
    "skeleton_nodes",
    "skeleton_length_um",
    "primary_path_length_um",
    "n_simplified_nodes",
    "n_clusters",
    "spectral_failed",
    "n_leaves_used",
    "skeleton_type",
    "details_json",
]


@dataclass(frozen=True)
class BaselineSpec:
    """Registry entry for one baseline method."""

    alias: str
    canonical_method: str
    config_file: str
    config_loader: Callable[..., Any]
    runner: Callable[..., Any]


BASELINE_SPECS: dict[str, BaselineSpec] = {
    "gao": BaselineSpec(
        alias="gao",
        canonical_method="Gao2_method",
        config_file="gao.yaml",
        config_loader=load_gao_config,
        runner=extract_gao_skeleton,
    ),
    "liu": BaselineSpec(
        alias="liu",
        canonical_method="Liu_method",
        config_file="liu.yaml",
        config_loader=load_liu_config,
        runner=extract_liu_skeleton,
    ),
    "petkantchin": BaselineSpec(
        alias="petkantchin",
        canonical_method="Markram_method",
        config_file="petkantchin.yaml",
        config_loader=load_petkantchin_config,
        runner=extract_petkantchin_skeleton,
    ),
}

_ALIAS_LOOKUP: dict[str, str] = {
    "gao": "gao",
    "gao2_method": "gao",
    "gao2": "gao",
    "liu": "liu",
    "liu_method": "liu",
    "petkantchin": "petkantchin",
    "petkantchin_method": "petkantchin",
    "markram": "petkantchin",
    "markram_method": "petkantchin",
}


def resolve_baseline_alias(value: str) -> str:
    """Map a CLI name (short name or Table 2 method key) to a registry alias."""
    key = str(value).strip().lower()
    if key in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[key]
    raise ValueError(
        "unknown baseline method "
        f"{value!r}; choose from gao, liu, petkantchin"
    )


def _clean_message(exc: BaseException, limit: int = 800) -> str:
    message = " ".join(str(exc).split())
    if len(message) > limit:
        message = message[: limit - 3] + "..."
    return message


def _row_template(task: Mapping[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {column: "" for column in SUMMARY_COLUMNS}
    row.update(
        {
            "status": "failed",
            "method": str(task.get("method", "")),
            "method_alias": str(task.get("method_alias", "")),
            "dataset_id": str(task.get("dataset_id", "")),
            "region": str(task.get("region", "")),
            "input_file": str(task.get("input_file", "")),
            "output_file": str(task.get("output_file", "")),
        }
    )
    return row


def _small_details(metadata: Mapping[str, Any]) -> dict[str, Any]:
    details = dict(metadata)
    # Gao branch lengths can contain one entry per candidate and are not useful
    # in a 25k-row CSV.  The scalar summary columns carry the selected length.
    details.pop("collateral_lengths_um", None)
    return details


def run_baseline_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Process one ``(method, input)`` task and return a summary row.

    The written artifact is the marked complete SWC.  Returning only the small
    summary row keeps worker-to-parent traffic independent of the neuron size.
    """
    row = _row_template(task)
    input_file = Path(str(task["input_file"]))
    output_path = Path(str(task["output_file"]))
    overwrite = bool(task.get("overwrite", False))
    alias = str(task.get("method_alias", ""))
    config = dict(task.get("config") or {})

    row["skeleton_type"] = config.get("skeleton_type", "")

    if output_path.resolve() == input_file.resolve():
        row["message"] = "output path would overwrite the input SWC"
        return row
    if output_path.exists() and not overwrite:
        row["status"] = "skipped"
        row["message"] = "output exists; use --overwrite to replace"
        return row

    try:
        spec = BASELINE_SPECS[alias]
        result = spec.runner(input_file, config)
        result.write_swc(
            output_path,
            precision=int(config.get("coordinate_precision", 6)),
        )
        row.update(
            {
                "status": "ok",
                "n_nodes_axon": result.tree.n_nodes,
                "n_leaves_axon": int(result.tree.leaf_ids.size),
                "n_bifurcations_axon": int(result.tree.bifurcation_ids.size),
                "skeleton_nodes": result.n_skeleton_nodes,
                "skeleton_length_um": result.skeleton_length,
                "details_json": json.dumps(
                    _small_details(result.metadata),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        )
        if "primary_path_length_um" in result.metadata:
            row["primary_path_length_um"] = result.metadata[
                "primary_path_length_um"
            ]
        if "n_simplified_nodes" in result.metadata:
            row["n_simplified_nodes"] = result.metadata["n_simplified_nodes"]
        if "n_clusters" in result.metadata:
            row["n_clusters"] = result.metadata["n_clusters"]
        if "spectral_failed" in result.metadata:
            row["spectral_failed"] = str(
                bool(result.metadata["spectral_failed"])
            ).lower()
        if "n_leaves_used" in result.metadata:
            row["n_leaves_used"] = result.metadata["n_leaves_used"]
    except Exception as exc:  # noqa: BLE001 - batch must continue
        row["status"] = "failed"
        row["message"] = _clean_message(exc)
    return row
