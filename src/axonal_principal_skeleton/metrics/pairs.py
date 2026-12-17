"""Loading axon/skeleton pairs for batch metric evaluation.

The metric functions operate on two trees, but a production evaluation needs a
repeatable description of where every pair comes from.  This module defines
that small manifest format and the two supported layouts:

``standalone``
    ``axon_file`` contains the complete axon (optionally a whole-neuron SWC
    isolated with ``axon_type``) and ``skeleton_file`` is a separate,
    connected principal-skeleton SWC.

``marked``
    ``skeleton_file`` (or ``axon_file`` when omitted) contains a complete axon
    with retained skeleton nodes marked by ``skeleton_type``.  This is the
    layout produced by the reference method-comparison workflow and is how
    Tables 2 and 3 were computed there.

The project's own pipeline writes standalone skeletons, so the helper
``build_pairs_from_extraction`` joins the preparation manifest from script 01
and the extraction summary from script 02 into pairs labelled with the method
key from ``configs/metrics.yaml``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from ..extraction.tree import Tree, cut_by_type, read_swc
from .config import MetricsConfig

__all__ = [
    "EvaluationPair",
    "PAIR_COLUMNS",
    "PairError",
    "build_pairs_from_extraction",
    "load_pair_trees",
    "read_pairs_manifest",
    "resolve_evaluation_pairs",
    "write_pairs_manifest",
]

PAIR_COLUMNS = [
    "method",
    "axon_file",
    "skeleton_file",
    "skeleton_format",
    "axon_type",
    "skeleton_type",
    "dataset_id",
    "nrn_file_name",
    "region",
]

_REGION_COLUMNS = ("region", "soma_major_region", "major_region")


class PairError(ValueError):
    """Raised for malformed pair manifests or unusable pair descriptions."""


@dataclass(frozen=True)
class EvaluationPair:
    """One complete-axon / principal-skeleton pair."""

    method: str
    axon_file: Path
    skeleton_file: Path
    skeleton_format: str = "standalone"
    axon_type: int | None = None
    skeleton_type: int = 6
    region: str = ""
    dataset_id: str = ""
    nrn_file_name: str = ""

    def __post_init__(self) -> None:
        if self.skeleton_format not in {"standalone", "marked"}:
            raise PairError(
                "skeleton_format must be 'standalone' or 'marked', "
                f"got {self.skeleton_format!r}"
            )
        if not str(self.method).strip():
            raise PairError("pair method must be non-empty")


def _first_nonempty(row: dict[str, str], columns: Iterable[str]) -> str:
    for column in columns:
        value = (row.get(column) or "").strip()
        if value:
            return value
    return ""


def _parse_type(
    row: dict[str, str],
    column: str,
    default: int | None,
) -> int | None:
    raw = (row.get(column) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise PairError(f"{column} must be an integer, got {raw!r}") from exc
    if not 0 <= value <= 255:
        raise PairError(f"{column} must be an integer in [0, 255], got {raw!r}")
    return value


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def read_pairs_manifest(
    manifest_path: str | Path,
    *,
    default_method: str = "OUR2_method",
    default_skeleton_type: int = 6,
) -> list[EvaluationPair]:
    """Read a pair manifest CSV.

    Paths are interpreted relative to the manifest's directory.  ``axon_file``
    is required.  ``skeleton_file`` is required for standalone pairs and
    defaults to ``axon_file`` for marked pairs.  ``method``, ``skeleton_format``,
    ``axon_type``, ``skeleton_type``, ``dataset_id``, ``nrn_file_name``, and
    ``region`` (or ``soma_major_region``) are optional.
    """
    path = Path(manifest_path)
    if not path.is_file():
        raise PairError(f"pair manifest not found: {path}")
    base_dir = path.parent
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise PairError(f"pair manifest has no header: {path}")
            if "axon_file" not in reader.fieldnames:
                raise PairError(
                    f"pair manifest {path} is missing required column 'axon_file'"
                )
            rows = list(reader)
    except OSError as exc:
        raise PairError(f"cannot read pair manifest {path}: {exc}") from exc

    pairs: list[EvaluationPair] = []
    for row_number, row in enumerate(rows, start=2):
        axon_value = (row.get("axon_file") or "").strip()
        if not axon_value:
            raise PairError(f"{path}:{row_number}: empty axon_file")
        skeleton_format = (row.get("skeleton_format") or "standalone").strip().lower()
        if skeleton_format not in {"standalone", "marked"}:
            raise PairError(
                f"{path}:{row_number}: skeleton_format must be "
                "'standalone' or 'marked'"
            )
        skeleton_value = (row.get("skeleton_file") or "").strip()
        if not skeleton_value:
            if skeleton_format != "marked":
                raise PairError(
                    f"{path}:{row_number}: standalone pairs need a skeleton_file"
                )
            skeleton_value = axon_value

        row_axon_type = _parse_type(row, "axon_type", None)
        skeleton_type = _parse_type(
            row, "skeleton_type", int(default_skeleton_type)
        )
        assert skeleton_type is not None

        method = (row.get("method") or default_method).strip()
        if not method:
            method = default_method
        axon_file = _resolve_path(axon_value, base_dir)
        skeleton_file = _resolve_path(skeleton_value, base_dir)
        dataset_id = (row.get("dataset_id") or "").strip()
        nrn_file_name = (row.get("nrn_file_name") or "").strip()
        if not nrn_file_name:
            nrn_file_name = axon_file.name
        region = _first_nonempty(row, _REGION_COLUMNS)

        pairs.append(
            EvaluationPair(
                method=method,
                axon_file=axon_file,
                skeleton_file=skeleton_file,
                skeleton_format=skeleton_format,
                axon_type=row_axon_type,
                skeleton_type=skeleton_type,
                region=region,
                dataset_id=dataset_id,
                nrn_file_name=nrn_file_name,
            )
        )
    return pairs


def load_pair_trees(pair: EvaluationPair) -> tuple[Tree, Tree]:
    """Return ``(skeleton_tree, axon_tree)`` for one pair.

    In standalone mode the complete-axon file is first restricted to
    ``pair.axon_type`` when that value is set; this isolates type-2 axons from
    whole-neuron source SWCs.  In marked mode the full file is the complete
    axon and ``skeleton_type`` selects the retained subtree, retaining required
    ancestors as in the reference workflow.
    """
    if pair.skeleton_format == "marked":
        axon_tree = read_swc(pair.axon_file)
        if pair.skeleton_file.resolve() == pair.axon_file.resolve():
            marked_tree = axon_tree
        else:
            marked_tree = read_swc(pair.skeleton_file)
        skeleton_tree = cut_by_type(marked_tree, pair.skeleton_type)
        return skeleton_tree, axon_tree

    axon_tree = read_swc(pair.axon_file)
    if pair.axon_type is not None:
        axon_tree = cut_by_type(axon_tree, pair.axon_type)
    skeleton_tree = read_swc(pair.skeleton_file)
    return skeleton_tree, axon_tree


def _read_csv(path: Path, required: set[str], label: str) -> list[dict[str, str]]:
    if not path.is_file():
        raise PairError(f"{label} not found: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise PairError(f"{label} has no header: {path}")
            missing = sorted(required.difference(reader.fieldnames))
            if missing:
                raise PairError(
                    f"{label} {path} is missing column(s): {', '.join(missing)}"
                )
            return list(reader)
    except OSError as exc:
        raise PairError(f"cannot read {label} {path}: {exc}") from exc


def _manifest_lookup(
    rows: Sequence[dict[str, str]],
) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    by_dataset_and_name: dict[tuple[str, str], str] = {}
    regions_by_name: dict[str, set[str]] = {}
    for row in rows:
        if (row.get("status") or "").strip() != "valid":
            continue
        dataset_id = (row.get("dataset_id") or "").strip()
        swc_file = (row.get("swc_file") or "").strip()
        if not swc_file:
            continue
        filename = Path(swc_file).name
        region = _first_nonempty(row, _REGION_COLUMNS)
        by_dataset_and_name[(dataset_id, filename)] = region
        regions_by_name.setdefault(filename, set()).add(region)

    # Directory-mode extraction summaries may lack dataset_id.  A filename is
    # a safe fallback only when all matching preparation rows agree on region.
    by_unique_name = {
        filename: next(iter(regions))
        for filename, regions in regions_by_name.items()
        if len(regions) == 1
    }
    return by_dataset_and_name, by_unique_name


def build_pairs_from_extraction(
    prepared_manifest: str | Path,
    extraction_summary: str | Path,
    *,
    method: str,
    skeleton_type: int = 6,
    axon_type: int | None = 2,
) -> list[EvaluationPair]:
    """Join the script-01 manifest and script-02 summary into pairs.

    The join key is ``(dataset_id, source filename)``.  If script 02 was run in
    directory mode and therefore has no ``dataset_id``, a source filename that
    is unique in the preparation manifest is used as a fallback.  Unmatched
    rows remain in the result with an empty region and are excluded from
    regional tables after being counted in the summary.
    """
    prepared_path = Path(prepared_manifest)
    extraction_path = Path(extraction_summary)
    prepared_rows = _read_csv(
        prepared_path,
        {"status", "dataset_id", "swc_file"},
        "preparation manifest",
    )
    extraction_rows = _read_csv(
        extraction_path,
        {"status", "input_file", "output_file"},
        "extraction summary",
    )
    region_by_key, region_by_name = _manifest_lookup(prepared_rows)

    pairs: list[EvaluationPair] = []
    for row in extraction_rows:
        if (row.get("status") or "").strip() != "ok":
            continue
        input_value = (row.get("input_file") or "").strip()
        output_value = (row.get("output_file") or "").strip()
        if not input_value or not output_value:
            continue
        input_file = Path(input_value)
        output_file = Path(output_value)
        if not input_file.is_absolute():
            input_file = extraction_path.parent / input_file
        if not output_file.is_absolute():
            output_file = extraction_path.parent / output_file
        dataset_id = (row.get("dataset_id") or "").strip()
        region = region_by_key.get((dataset_id, input_file.name), "")
        if not region:
            region = region_by_name.get(input_file.name, "")
        pairs.append(
            EvaluationPair(
                method=method,
                axon_file=input_file,
                skeleton_file=output_file,
                skeleton_format="standalone",
                axon_type=axon_type,
                skeleton_type=skeleton_type,
                region=region,
                dataset_id=dataset_id,
                nrn_file_name=input_file.name,
            )
        )
    return pairs


def resolve_evaluation_pairs(
    config: MetricsConfig,
    *,
    pairs_manifest: str | Path | None = None,
    prepared_manifest: str | Path | None = None,
    extraction_summary: str | Path | None = None,
    methods: Sequence[str] | None = None,
    limit: int | None = None,
) -> tuple[list[EvaluationPair], str]:
    """Resolve CLI-style pair sources, optional method filter, and limit.

    This is shared by the two metric scripts so that generic manifests and the
    project's own 01 -> 02 workflow follow identical rules.
    """
    has_pairs = pairs_manifest is not None
    has_auto = prepared_manifest is not None or extraction_summary is not None
    if has_pairs and has_auto:
        raise PairError(
            "use either a pair manifest or the preparation/extraction summaries, "
            "not both"
        )

    if has_pairs:
        pairs = read_pairs_manifest(
            pairs_manifest,
            default_method=config.default_method,
            default_skeleton_type=config.skeleton_type,
        )
        mode = "pairs"
    elif has_auto:
        if prepared_manifest is None or extraction_summary is None:
            raise PairError(
                "automatic pairing needs both the preparation manifest and the "
                "extraction summary"
            )
        pairs = build_pairs_from_extraction(
            prepared_manifest,
            extraction_summary,
            method=config.default_method,
            skeleton_type=config.skeleton_type,
            axon_type=config.axon_type,
        )
        mode = "extraction"
    else:
        raise PairError(
            "provide a pair manifest, or both the preparation manifest and the "
            "extraction summary"
        )

    if methods:
        requested = {str(method).strip() for method in methods if str(method).strip()}
        present = {pair.method for pair in pairs}
        unknown = sorted(requested.difference(present))
        if unknown:
            raise PairError(
                "requested method(s) not present in the input: "
                + ", ".join(unknown)
            )
        pairs = [pair for pair in pairs if pair.method in requested]

    if limit is not None:
        if limit < 0:
            raise PairError("limit must be non-negative")
        pairs = pairs[:limit]

    if not pairs:
        raise PairError("no evaluation pairs were discovered")
    return list(pairs), mode


def write_pairs_manifest(
    pairs: Sequence[EvaluationPair],
    output_path: str | Path,
) -> Path:
    """Write pairs in the canonical manifest format."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_COLUMNS)
        writer.writeheader()
        for pair in pairs:
            writer.writerow(
                {
                    "method": pair.method,
                    "axon_file": str(pair.axon_file),
                    "skeleton_file": str(pair.skeleton_file),
                    "skeleton_format": pair.skeleton_format,
                    "axon_type": "" if pair.axon_type is None else pair.axon_type,
                    "skeleton_type": pair.skeleton_type,
                    "dataset_id": pair.dataset_id,
                    "nrn_file_name": pair.nrn_file_name,
                    "region": pair.region,
                }
            )
    return path
