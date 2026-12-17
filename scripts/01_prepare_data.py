#!/usr/bin/env python3
"""Validate SWC inputs and map somas to CCFv3 regions.

This is the first step of the reproduction workflow.  For every SWC file
listed by ``data/dataset_index.csv`` it:

1. tries to read/sort the file with ``swcgeom.Tree.from_swc(..., sort_nodes=True)``;
2. treats any ``swcgeom`` failure as a special/cycle-like structure and stops
   processing that file (no tree metrics, no CCF mapping, and no downstream
   computation);
3. parses the validated tree with the project tree representation to obtain
   the root (soma), tips, bifurcations, and path length;
4. maps the soma to the CCFv3 annotation when an atlas is configured, unless
   an optional per-file ``region_map.csv`` entry supplies the region; and
5. writes a manifest, a special-structure listing, and a JSON summary.

A file that fails ``swcgeom`` validation is never repaired here.  Downstream
steps should use only rows whose manifest status is ``valid``.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

# Allow the script to be launched directly from a source checkout without an
# editable install.  An installed package takes precedence if already found.
REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from axonal_principal_skeleton.extraction.tree import read_swc  # noqa: E402
from axonal_principal_skeleton.visualization.ccf import CCFAtlas  # noqa: E402

__all__ = [
    "INVALID_STATUS",
    "MANIFEST_COLUMNS",
    "SPECIAL_STATUS",
    "VALID_STATUS",
    "check_swcgeom",
    "discover_swc_files",
    "load_dataset_index",
    "load_region_map",
    "prepare_data",
]

VALID_STATUS = "valid"
SPECIAL_STATUS = "special_structure"
INVALID_STATUS = "invalid"

MANIFEST_COLUMNS = [
    "dataset_id",
    "swc_file",
    "file_size_bytes",
    "status",
    "failure_stage",
    "failure_reason",
    "n_nodes",
    "n_leaves",
    "n_bifurcations",
    "total_length_um",
    "root_id",
    "soma_x",
    "soma_y",
    "soma_z",
    "soma_region_id",
    "soma_region_acronym",
    "soma_region_name",
    "soma_major_region",
]

DEFAULT_ANNOTATION = Path("atlas") / "ccf" / "annotation_10.nrrd"
DEFAULT_STRUCTURES = Path("atlas") / "ccf" / "structures.csv"
REQUIRED_INDEX_COLUMNS = {"dataset_id", "local_directory"}
REGION_MAP_COLUMNS = (
    "swc_file",
    "soma_region_id",
    "soma_region_acronym",
    "soma_region_name",
    "soma_major_region",
)


class PrepareError(RuntimeError):
    """Raised for configuration/input errors that should stop the step."""


def _clean_reason(exc: BaseException, limit: int = 500) -> str:
    message = " ".join(str(exc).split())
    if len(message) > limit:
        message = message[: limit - 3] + "..."
    return message


def _require_swcgeom_tree() -> type:
    try:
        from swcgeom import Tree as SwcGeomTree
    except Exception as exc:  # pragma: no cover - environment dependent
        raise PrepareError(
            "swcgeom is required to validate SWC inputs. Use the pcskt_vis "
            "environment or install swcgeom before running this step."
        ) from exc
    return SwcGeomTree


def check_swcgeom(swc_file: str | Path, *, tree_class: type | None = None) -> tuple[bool, str]:
    """Return ``(ok, reason)`` after trying to read/sort with swcgeom.

    Any exception is treated as an inability to process the file normally.
    In particular, the reference workflow uses this condition to classify
    cycle-like / otherwise non-tree SWCs as special structures.
    """
    swcgeom_tree = tree_class or _require_swcgeom_tree()
    try:
        # swcgeom emits warnings for valid but unusual inputs (for example a
        # non-positive radius).  Those warnings do not make the file invalid.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            swcgeom_tree.from_swc(str(swc_file), sort_nodes=True)
    except Exception as exc:  # noqa: BLE001 - any parse/sort failure is special
        return False, _clean_reason(exc)
    return True, ""


def load_dataset_index(index_path: str | Path) -> pd.DataFrame:
    """Load and validate ``dataset_index.csv``."""
    path = Path(index_path)
    if not path.is_file():
        raise PrepareError(f"dataset index not found: {path}")

    table = pd.read_csv(path, dtype=str).fillna("")
    missing = sorted(REQUIRED_INDEX_COLUMNS.difference(table.columns))
    if missing:
        raise PrepareError(
            f"dataset index is missing required columns {missing}: {path}"
        )
    if table["dataset_id"].duplicated().any():
        duplicates = table.loc[
            table["dataset_id"].duplicated(keep=False), "dataset_id"
        ].unique()
        raise PrepareError(f"duplicate dataset ids: {sorted(duplicates)}")
    if (table["dataset_id"].str.strip() == "").any():
        raise PrepareError("dataset index contains an empty dataset_id")
    if (table["local_directory"].str.strip() == "").any():
        raise PrepareError("dataset index contains an empty local_directory")
    return table


def discover_swc_files(
    data_dir: str | Path,
    local_directory: str,
    file_glob: str = "*.swc",
) -> list[Path]:
    """List source SWCs under one dataset directory, sorted deterministically."""
    root = Path(data_dir)
    source_dir = Path(local_directory)
    if not source_dir.is_absolute():
        source_dir = root / source_dir
    if not source_dir.is_dir():
        return []
    pattern = file_glob.strip() or "*.swc"
    return sorted(
        path
        for path in source_dir.glob(pattern)
        if path.is_file() and path.suffix.lower() == ".swc"
    )


def _relative_path(data_dir: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(data_dir.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _empty_row(
    dataset_id: str,
    swc_file: str,
    file_size_bytes: int,
    status: str,
    failure_stage: str = "",
    failure_reason: str = "",
) -> dict[str, Any]:
    row = {column: "" for column in MANIFEST_COLUMNS}
    row.update(
        {
            "dataset_id": dataset_id,
            "swc_file": swc_file,
            "file_size_bytes": file_size_bytes,
            "status": status,
            "failure_stage": failure_stage,
            "failure_reason": failure_reason,
        }
    )
    return row


def _normalise_region_key(value: str) -> str:
    return str(value).strip().replace("\\", "/")


def load_region_map(
    path: str | Path | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load optional per-file soma-region overrides.

    The CSV needs a ``swc_file`` column (repository-relative path or just the
    basename) and any of the manifest region columns.  Entries take precedence
    over CCF atlas mapping for the matching SWC, which allows a curated example
    dataset to retain its published region labels.
    """
    if path is None:
        return {}, {}
    region_map_path = Path(path)
    if not region_map_path.is_file():
        raise PrepareError(f"region map not found: {region_map_path}")

    table = pd.read_csv(region_map_path, dtype=str).fillna("")
    if "swc_file" not in table.columns:
        raise PrepareError(
            f"{region_map_path} needs a 'swc_file' column; found "
            f"{list(table.columns)}"
        )
    region_columns = [
        column for column in REGION_MAP_COLUMNS[1:] if column in table.columns
    ]
    if not region_columns:
        raise PrepareError(
            f"{region_map_path} needs at least one region column: "
            f"{list(REGION_MAP_COLUMNS[1:])}"
        )

    by_path: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for row_number, row in table.iterrows():
        key = _normalise_region_key(row.get("swc_file", ""))
        if not key:
            raise PrepareError(
                f"{region_map_path}:{int(row_number) + 2}: empty swc_file"
            )
        entry: dict[str, Any] = {
            column: str(row.get(column, "")).strip() for column in region_columns
        }
        if not any(entry.values()):
            raise PrepareError(
                f"{region_map_path}:{int(row_number) + 2}: no region values "
                f"for {key}"
            )
        raw_id = str(entry.get("soma_region_id", "")).strip()
        if raw_id:
            try:
                entry["soma_region_id"] = int(raw_id)
            except ValueError as exc:
                raise PrepareError(
                    f"{region_map_path}:{int(row_number) + 2}: "
                    f"soma_region_id must be an integer, got {raw_id!r}"
                ) from exc
        if key in by_path:
            raise PrepareError(
                f"{region_map_path}:{int(row_number) + 2}: duplicate swc_file "
                f"{key!r}"
            )
        by_path[key] = entry

        name = Path(key).name
        previous = by_name.get(name)
        if previous is not None and previous != entry:
            raise PrepareError(
                f"{region_map_path}:{int(row_number) + 2}: filename {name!r} "
                "maps to more than one region entry"
            )
        by_name[name] = entry
    return by_path, by_name


def _load_atlas(
    data_dir: Path,
    annotation_path: str | Path | None,
    structures_path: str | Path | None,
) -> CCFAtlas:
    annotation = Path(annotation_path) if annotation_path is not None else data_dir / DEFAULT_ANNOTATION
    structures = Path(structures_path) if structures_path is not None else data_dir / DEFAULT_STRUCTURES
    if not annotation.is_file():
        raise PrepareError(
            f"CCF annotation not found: {annotation}. Download the Allen CCFv3 "
            "10-um annotation or pass --skip-atlas."
        )
    if not structures.is_file():
        raise PrepareError(
            f"CCF structure table not found: {structures}. Put the structure "
            "table matching the annotation at this path or pass --skip-atlas."
        )
    return CCFAtlas.from_files(annotation, structures)


def _dataset_selection(dataset_ids: Sequence[str] | None) -> set[str] | None:
    if not dataset_ids:
        return None
    selected = {value.strip() for value in dataset_ids if value.strip()}
    return selected or None


def prepare_data(
    data_dir: str | Path = REPO_ROOT / "data",
    index_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    *,
    annotation_path: str | Path | None = None,
    structures_path: str | Path | None = None,
    region_map_path: str | Path | None = None,
    skip_atlas: bool = False,
    dataset_ids: Sequence[str] | None = None,
    limit: int | None = None,
    swcgeom_tree: type | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run preparation and return ``(manifest, summary)`` without writing.

    ``swcgeom_tree`` is injectable for tests; normally the installed
    ``swcgeom.Tree`` class is used.
    """
    data_dir = Path(data_dir).resolve()
    index_path = Path(index_path) if index_path is not None else data_dir / "dataset_index.csv"
    output_dir = (Path(output_dir) if output_dir is not None else data_dir / "processed").resolve()

    index = load_dataset_index(index_path)
    selected = _dataset_selection(dataset_ids)
    if selected is not None:
        unknown = sorted(selected.difference(index["dataset_id"]))
        if unknown:
            raise PrepareError(f"unknown dataset id(s): {unknown}")
        index = index[index["dataset_id"].isin(selected)]

    if limit is not None and limit < 0:
        raise PrepareError("--limit must be non-negative")

    swcgeom_tree = swcgeom_tree or _require_swcgeom_tree()
    atlas = None if skip_atlas else _load_atlas(
        data_dir, annotation_path, structures_path
    )
    region_by_path, region_by_name = load_region_map(region_map_path)
    region_overrides_applied = 0

    rows: list[dict[str, Any]] = []
    dataset_summaries: dict[str, dict[str, Any]] = {}
    missing_directories: list[str] = []
    total_seen = 0
    stop = False

    for record in index.to_dict(orient="records"):
        dataset_id = str(record["dataset_id"])
        local_directory = str(record["local_directory"])
        file_glob = str(record.get("file_glob", "") or "*.swc")
        expected = str(record.get("reported_swc_count", "") or "")

        files = discover_swc_files(data_dir, local_directory, file_glob)
        found_directory = (data_dir / local_directory).is_dir() if not Path(local_directory).is_absolute() else Path(local_directory).is_dir()
        if not found_directory:
            missing_directories.append(dataset_id)

        counts = {VALID_STATUS: 0, SPECIAL_STATUS: 0, INVALID_STATUS: 0}
        dataset_summaries[dataset_id] = {
            "local_directory": local_directory,
            "file_glob": file_glob,
            "reported_swc_count": expected,
            "directory_found": bool(found_directory),
            "n_files": 0,
            "valid": 0,
            SPECIAL_STATUS: 0,
            INVALID_STATUS: 0,
        }

        for path in files:
            if limit is not None and total_seen >= limit:
                stop = True
                break
            total_seen += 1
            swc_file = _relative_path(data_dir, path)
            file_size = path.stat().st_size

            ok, reason = check_swcgeom(path, tree_class=swcgeom_tree)
            if not ok:
                rows.append(
                    _empty_row(
                        dataset_id,
                        swc_file,
                        file_size,
                        SPECIAL_STATUS,
                        failure_stage="swcgeom",
                        failure_reason=reason,
                    )
                )
                counts[SPECIAL_STATUS] += 1
                continue

            # swcgeom accepted the file.  From here on, failures are input
            # errors unrelated to the special-structure exclusion rule.
            try:
                tree = read_swc(path)
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    _empty_row(
                        dataset_id,
                        swc_file,
                        file_size,
                        INVALID_STATUS,
                        failure_stage="tree",
                        failure_reason=_clean_reason(exc),
                    )
                )
                counts[INVALID_STATUS] += 1
                continue

            root = tree.root
            soma_x, soma_y, soma_z = root.x, root.y, root.z
            region_id: int | str = ""
            region_acronym = ""
            region_name = ""
            major_region = ""

            override = region_by_path.get(swc_file) or region_by_name.get(path.name)
            if override is not None:
                region_id = override.get("soma_region_id", "")
                region_acronym = str(override.get("soma_region_acronym", ""))
                region_name = str(override.get("soma_region_name", ""))
                if not region_name:
                    region_name = region_acronym
                major_region = str(override.get("soma_major_region", ""))
                region_overrides_applied += 1
            elif atlas is not None:
                try:
                    mapped_id = atlas.map_region_id(soma_x, soma_y, soma_z)
                    mapped_acronym = atlas.acronym_for_id(mapped_id)
                    if mapped_acronym.startswith("unknown:"):
                        raise ValueError(
                            f"CCF annotation id {mapped_id} is missing from the "
                            "structure table"
                        )
                    region = atlas.region(mapped_id)
                    region_id = int(mapped_id)
                    region_acronym = mapped_acronym
                    region_name = region.name if region is not None else ""
                    major = atlas.major_region(mapped_id)
                    major_region = "" if major is None else major
                except Exception as exc:  # noqa: BLE001
                    rows.append(
                        _empty_row(
                            dataset_id,
                            swc_file,
                            file_size,
                            INVALID_STATUS,
                            failure_stage="atlas",
                            failure_reason=_clean_reason(exc),
                        )
                    )
                    # Preserve the already-computed tree facts for diagnostics.
                    rows[-1].update(
                        {
                            "n_nodes": tree.n_nodes,
                            "n_leaves": int(tree.leaf_ids.size),
                            "n_bifurcations": int(tree.bifurcation_ids.size),
                            "total_length_um": tree.total_length,
                            "root_id": tree.root_id,
                            "soma_x": soma_x,
                            "soma_y": soma_y,
                            "soma_z": soma_z,
                        }
                    )
                    counts[INVALID_STATUS] += 1
                    continue

            rows.append(
                {
                    "dataset_id": dataset_id,
                    "swc_file": swc_file,
                    "file_size_bytes": file_size,
                    "status": VALID_STATUS,
                    "failure_stage": "",
                    "failure_reason": "",
                    "n_nodes": tree.n_nodes,
                    "n_leaves": int(tree.leaf_ids.size),
                    "n_bifurcations": int(tree.bifurcation_ids.size),
                    "total_length_um": tree.total_length,
                    "root_id": tree.root_id,
                    "soma_x": soma_x,
                    "soma_y": soma_y,
                    "soma_z": soma_z,
                    "soma_region_id": region_id,
                    "soma_region_acronym": region_acronym,
                    "soma_region_name": region_name,
                    "soma_major_region": major_region,
                }
            )
            counts[VALID_STATUS] += 1

        dataset_summaries[dataset_id].update(
            {
                "n_files": sum(counts.values()),
                "valid": counts[VALID_STATUS],
                SPECIAL_STATUS: counts[SPECIAL_STATUS],
                INVALID_STATUS: counts[INVALID_STATUS],
            }
        )
        if stop:
            break

    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    totals = {
        "total": int(len(manifest)),
        VALID_STATUS: int((manifest["status"] == VALID_STATUS).sum()),
        SPECIAL_STATUS: int((manifest["status"] == SPECIAL_STATUS).sum()),
        INVALID_STATUS: int((manifest["status"] == INVALID_STATUS).sum()),
    }
    summary: dict[str, Any] = {
        "data_dir": str(data_dir),
        "dataset_index": str(index_path),
        "output_dir": str(output_dir),
        "atlas_used": atlas is not None,
        "annotation": (
            str(Path(annotation_path) if annotation_path is not None else data_dir / DEFAULT_ANNOTATION)
            if atlas is not None
            else None
        ),
        "structures": (
            str(Path(structures_path) if structures_path is not None else data_dir / DEFAULT_STRUCTURES)
            if atlas is not None
            else None
        ),
        "region_map": (
            str(Path(region_map_path)) if region_map_path is not None else None
        ),
        "region_overrides_applied": region_overrides_applied,
        "counts": totals,
        "datasets": dataset_summaries,
        "missing_directories": missing_directories,
        "limit_applied": limit,
    }
    return manifest, summary


def write_outputs(
    manifest: pd.DataFrame,
    summary: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write the preparation manifest, special-structure list and summary."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    manifest_path = output_path / "swc_manifest.csv"
    special_path = output_path / "special_structures.csv"
    summary_path = output_path / "prepare_summary.json"

    manifest.to_csv(manifest_path, index=False)
    manifest.loc[manifest["status"] == SPECIAL_STATUS].to_csv(
        special_path, index=False
    )
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    return {
        "manifest": manifest_path,
        "special_structures": special_path,
        "summary": summary_path,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate source SWCs with swcgeom, exclude cycle-like special "
            "structures, and map somas to CCFv3 regions."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="dataset root (default: <repository>/data)",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=None,
        help="dataset index CSV (default: <data-dir>/dataset_index.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output directory (default: <data-dir>/processed)",
    )
    parser.add_argument(
        "--annotation",
        type=Path,
        default=None,
        help="CCFv3 annotation NRRD (default: <data-dir>/atlas/ccf/annotation_10.nrrd)",
    )
    parser.add_argument(
        "--structures",
        type=Path,
        default=None,
        help="CCFv3 structure CSV/JSON (default: <data-dir>/atlas/ccf/structures.csv)",
    )
    parser.add_argument(
        "--region-map",
        type=Path,
        default=None,
        help=(
            "optional CSV overriding soma-region columns per swc_file "
            "(takes precedence over the CCF atlas)"
        ),
    )
    parser.add_argument(
        "--skip-atlas",
        action="store_true",
        help="skip CCFv3 soma mapping for files without a region-map entry",
    )
    parser.add_argument(
        "--datasets",
        default="",
        help="comma-separated dataset ids to process (default: all)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="process at most this many SWC files (useful for smoke tests)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    data_dir = args.data_dir.resolve()
    index_path = (args.index or data_dir / "dataset_index.csv").resolve()
    output_dir = (args.output or data_dir / "processed").resolve()

    try:
        manifest, summary = prepare_data(
            data_dir=data_dir,
            index_path=index_path,
            output_dir=output_dir,
            annotation_path=args.annotation,
            structures_path=args.structures,
            region_map_path=args.region_map,
            skip_atlas=args.skip_atlas,
            dataset_ids=[v for v in args.datasets.split(",") if v.strip()],
            limit=args.limit,
        )
        paths = write_outputs(manifest, summary, output_dir)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    counts = summary["counts"]
    print(
        f"Prepared {counts['total']} SWC files: "
        f"{counts[VALID_STATUS]} valid, "
        f"{counts[SPECIAL_STATUS]} special structures (excluded), "
        f"{counts[INVALID_STATUS]} invalid."
    )
    print(f"Manifest: {paths['manifest']}")
    print(f"Special structures: {paths['special_structures']}")
    print(f"Summary: {paths['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
