"""Shared input discovery and tree helpers for visualization scripts.

The visualization scripts must work directly from ``results/skeletons``.  A
skeleton directory normally also contains ``extraction_summary.csv``; when it
does, the summary supplies the paired complete-axon input and optional region
metadata.  The scripts continue to work without a summary, producing figures
from skeletons alone.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..extraction import Tree, cut_by_type

__all__ = [
    "SkeletonRecord",
    "discover_skeleton_files",
    "filter_records",
    "find_summary_path",
    "load_axon_tree",
    "load_records",
    "normalise_hemisphere",
    "read_summary",
    "read_skeleton",
]

_REGION_COLUMNS = (
    "region",
    "soma_major_region",
    "major_region",
    "structure_parent__acronym",
    "rgn",
    "rgninfo_v3",
)


@dataclass(frozen=True)
class SkeletonRecord:
    """One principal-skeleton output and its optional source metadata."""

    skeleton_path: Path
    source_path: Path | None = None
    dataset_id: str = ""
    region: str = ""
    summary_output_file: str = ""
    summary_input_file: str = ""

    @property
    def name(self) -> str:
        return self.skeleton_path.name

    @property
    def stem(self) -> str:
        return self.skeleton_path.stem

    @property
    def has_source(self) -> bool:
        return self.source_path is not None and self.source_path.is_file()

    def with_paths(
        self,
        *,
        skeleton_path: Path | None = None,
        source_path: Path | None = None,
    ) -> "SkeletonRecord":
        return replace(
            self,
            skeleton_path=skeleton_path or self.skeleton_path,
            source_path=source_path if source_path is not None else self.source_path,
        )


def _clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def discover_skeleton_files(
    root: str | Path,
    *,
    recursive: bool = True,
) -> list[Path]:
    """Return SWC files under ``root`` in deterministic path order."""
    path = Path(root)
    if path.is_file():
        if path.suffix.lower() != ".swc":
            raise ValueError(f"visualization input is not an SWC file: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"visualization input directory not found: {path}")

    iterator: Iterable[Path] = path.rglob("*") if recursive else path.iterdir()
    files = [
        candidate
        for candidate in iterator
        if candidate.is_file() and candidate.suffix.lower() == ".swc"
    ]
    return sorted(files, key=lambda value: str(value).lower())


def find_summary_path(
    input_root: str | Path,
    summary: str | Path | None = None,
) -> Path | None:
    """Locate an extraction summary, returning ``None`` when none is present."""
    if summary is not None:
        path = Path(summary)
        if not path.is_file():
            raise FileNotFoundError(f"extraction summary not found: {path}")
        return path

    root = Path(input_root)
    candidates: list[Path] = []
    if root.is_dir():
        candidates.append(root / "extraction_summary.csv")
    else:
        candidates.append(root.parent / "extraction_summary.csv")
        candidates.append(root.parent.parent / "extraction_summary.csv")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def read_summary(path: str | Path) -> list[dict[str, str]]:
    """Read an ``extraction_summary.csv`` file as string records."""
    summary_path = Path(path)
    try:
        with summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"extraction summary has no header: {summary_path}")
            return [{key: _clean(value) for key, value in row.items()} for row in reader]
    except OSError as exc:
        raise OSError(f"cannot read extraction summary {summary_path}: {exc}") from exc


def _path_base_candidates(*values: str | Path) -> tuple[Path, ...]:
    result: list[Path] = []
    for value in values:
        if value is None:
            continue
        path = Path(value)
        result.append(path)
        try:
            result.append(path.resolve())
        except OSError:
            pass
    return tuple(result)


def _resolve_existing(value: str, bases: Sequence[Path]) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path if path.is_file() else None
    for base in bases:
        candidate = base / path
        if candidate.is_file():
            return candidate
    return None


def _summary_output_candidates(value: str, bases: Sequence[Path]) -> set[Path]:
    result: set[Path] = set()
    if not value:
        return result
    path = Path(value)
    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [base / path for base in bases]
    for candidate in candidates:
        try:
            result.add(candidate.resolve())
        except OSError:
            pass
    return result


def _summary_region(row: Mapping[str, str]) -> str:
    for column in _REGION_COLUMNS:
        value = _clean(row.get(column))
        if value:
            return value
    return ""


def _summary_source_path(
    value: str,
    *,
    summary_path: Path,
    input_root: Path,
    data_dir: Path | None,
) -> Path | None:
    bases = _path_base_candidates(
        input_root,
        input_root.parent,
        summary_path.parent,
        summary_path.parent.parent,
        data_dir if data_dir is not None else "",
        Path.cwd(),
    )
    found = _resolve_existing(value, bases)
    if found is not None:
        return found
    if value:
        # Keep an unresolved absolute path in the record when the source was
        # moved; figures can still fall back to skeleton-only rendering.
        candidate = Path(value)
        if candidate.is_absolute():
            return candidate
    return None


def load_records(
    input_root: str | Path,
    *,
    summary: str | Path | None = None,
    data_dir: str | Path | None = None,
    region: str | None = None,
    limit: int | None = None,
    recursive: bool = True,
) -> tuple[list[SkeletonRecord], Path | None]:
    """Discover skeletons and pair them with summary metadata.

    Returns ``(records, summary_path)``.  A missing summary is not an error;
    the resulting records simply have no source axon and empty metadata.
    """
    root = Path(input_root)
    skeleton_files = discover_skeleton_files(root, recursive=recursive)
    summary_path = find_summary_path(root, summary)
    rows = read_summary(summary_path) if summary_path is not None else []

    read_bases = _path_base_candidates(
        root if root.is_dir() else root.parent,
        root.parent,
        summary_path.parent if summary_path is not None else root,
        summary_path.parent.parent if summary_path is not None else root,
        data_dir if data_dir is not None else "",
        Path.cwd(),
    )

    by_resolved: dict[Path, dict[str, str]] = {}
    by_name: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        output_value = _clean(row.get("output_file"))
        if not output_value:
            continue
        for candidate in _summary_output_candidates(output_value, read_bases):
            by_resolved[candidate] = row
        by_name.setdefault(Path(output_value).name.lower(), []).append(row)

    records: list[SkeletonRecord] = []
    for skeleton_path in skeleton_files:
        try:
            resolved = skeleton_path.resolve()
        except OSError:
            resolved = skeleton_path
        row = by_resolved.get(resolved)
        if row is None:
            name_rows = by_name.get(skeleton_path.name.lower(), [])
            if len(name_rows) == 1:
                row = name_rows[0]
        row = row or {}

        summary_input = _clean(row.get("input_file"))
        source_path = None
        if summary_input and summary_path is not None:
            source_path = _summary_source_path(
                summary_input,
                summary_path=summary_path,
                input_root=root if root.is_dir() else root.parent,
                data_dir=Path(data_dir) if data_dir is not None else None,
            )
        records.append(
            SkeletonRecord(
                skeleton_path=skeleton_path,
                source_path=source_path,
                dataset_id=_clean(row.get("dataset_id")),
                region=_summary_region(row),
                summary_output_file=_clean(row.get("output_file")),
                summary_input_file=summary_input,
            )
        )

    records = filter_records(records, region=region)
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        records = records[:limit]
    return records, summary_path


def filter_records(
    records: Sequence[SkeletonRecord],
    *,
    region: str | None = None,
) -> list[SkeletonRecord]:
    """Keep records whose summary region matches ``region``.

    A missing region is an error only when the caller explicitly requested a
    region and some skeletons carry region metadata.  If a dataset has no
    region metadata at all, asking for a region cannot be satisfied and is
    reported clearly by the scripts instead of silently mixing all regions.
    """
    wanted = _clean(region)
    if not wanted:
        return list(records)
    return [record for record in records if record.region == wanted]


def _source_to_axon(tree: Tree, skeleton_type: int, axon_type: int) -> Tree:
    """Return the complete-axon presentation tree for a source SWC.

    Marked/SWCs with skeleton nodes are already presentation trees.  Raw
    whole-neuron inputs are reduced to the type-2 axon subtree plus soma
    ancestors, mirroring the reference comparison workflow.  Inputs without
    type-2 nodes are returned unchanged.
    """
    if np.any(tree.types == skeleton_type):
        return tree
    if np.any(tree.types == axon_type):
        return cut_by_type(tree, axon_type)
    return tree


def read_skeleton(record: SkeletonRecord) -> Tree:
    """Read a record's principal skeleton."""
    return Tree.from_swc(record.skeleton_path)


def load_axon_tree(record: SkeletonRecord, config: Any) -> Tree | None:
    """Read and prepare the source complete axon for a record, if available."""
    if not record.has_source:
        return None
    tree = Tree.from_swc(record.source_path)
    return _source_to_axon(tree, config.skeleton_type, config.axon_type)


def normalise_hemisphere(
    points: np.ndarray,
    *,
    root_z: float,
    reflect_right_hemisphere: bool = True,
    midline_z_um: float = 5700.0,
    reflection_total_z_um: float = 11400.0,
) -> np.ndarray:
    """Reflect right-hemisphere z coordinates to the left hemisphere.

    The reference analysis maps a neuron to the left half when its soma has
    ``z > 5700`` and then transforms every point with ``z -> 11400 - z``.
    The transformation leaves left-hemisphere neurons untouched.
    """
    array = np.asarray(points, dtype=np.float64).copy()
    if array.ndim == 1:
        array = array.reshape(-1, 3)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {array.shape}")
    if (
        reflect_right_hemisphere
        and math.isfinite(float(root_z))
        and float(root_z) > float(midline_z_um)
    ):
        array[:, 2] = float(reflection_total_z_um) - array[:, 2]
    return array
