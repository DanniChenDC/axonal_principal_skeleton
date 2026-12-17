#!/usr/bin/env python3
"""Run the three baseline axon decompositions used for Table 2.

For every input SWC and every selected method this script writes a *marked*
complete-axon SWC: retained skeleton nodes have type 6, the soma has type 5,
and all other axon nodes keep type 2.  That is the layout expected by
``scripts/04_evaluate_validity.py`` and by the reference Table 2 workflow.

Inputs can be one SWC, a directory of SWCs, or the ``status=valid`` rows of the
preparation manifest written by ``01_prepare_data.py``.  The script also
writes ``baseline_pairs.csv`` so the outputs can be evaluated directly:

    python scripts/03_run_baselines.py --input data/raw/peng2021 --limit 3
    python scripts/03_run_baselines.py --manifest data/processed/swc_manifest.csv --workers 8
    python scripts/04_evaluate_validity.py --pairs results/baselines/baseline_pairs.csv

The three methods are:

* ``gao``        -> ``Gao2_method`` (farthest-leaf primary path + longest
  first-order collateral);
* ``liu``        -> ``Liu_method`` (AutoArbor spectral clustering);
* ``petkantchin`` -> ``Markram_method`` (leaf clustering with sphere radius
  300 um and maximum path distance 1000 um).

The configs are read from ``configs/baselines/{gao,liu,petkantchin}.yaml``.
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

from axonal_principal_skeleton.baselines.runner import (  # noqa: E402
    BASELINE_SPECS,
    SUMMARY_COLUMNS,
    resolve_baseline_alias,
    run_baseline_task,
)

__all__ = [
    "InputItem",
    "PAIR_COLUMNS",
    "main",
]

DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "baselines"
DEFAULT_CONFIG_DIR = REPO_ROOT / "configs" / "baselines"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "processed" / "swc_manifest.csv"
DEFAULT_METHODS = "gao,liu,petkantchin"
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


class BaselineBatchError(RuntimeError):
    """A configuration/input discovery problem that stops the batch."""


@dataclass(frozen=True)
class InputItem:
    """One discovered input file and the region/dataset metadata to carry."""

    path: Path
    dataset_id: str
    output_relative: Path
    region: str = ""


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


def _first_nonempty(row: dict[str, str], columns: Iterable[str]) -> str:
    for column in columns:
        value = (row.get(column) or "").strip()
        if value:
            return value
    return ""


def _read_manifest(
    manifest_path: Path,
    data_dir: Path,
    dataset_ids: set[str] | None,
) -> list[InputItem]:
    if not manifest_path.is_file():
        raise BaselineBatchError(f"manifest not found: {manifest_path}")
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise BaselineBatchError(f"manifest has no header: {manifest_path}")
            required = {"status", "swc_file"}
            missing = sorted(required.difference(reader.fieldnames))
            if missing:
                raise BaselineBatchError(
                    f"manifest {manifest_path} is missing column(s): "
                    + ", ".join(missing)
                )
            rows = list(reader)
    except OSError as exc:
        raise BaselineBatchError(
            f"cannot read manifest {manifest_path}: {exc}"
        ) from exc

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
        region = _first_nonempty(row, _REGION_COLUMNS)
        output_relative = (
            Path(_safe_component(dataset_id, "manifest")) / f"{path.stem}.swc"
        )
        items.append(
            InputItem(
                path=path,
                dataset_id=dataset_id,
                output_relative=output_relative,
                region=region,
            )
        )
    return sorted(items, key=lambda item: str(item.path).lower())


def _discover_directory(
    input_dir: Path,
    output_dir: Path,
    recursive: bool,
) -> list[InputItem]:
    if not input_dir.is_dir():
        raise BaselineBatchError(f"input directory not found: {input_dir}")
    output_resolved = output_dir.resolve()
    candidates: list[Path] = []
    iterator: Iterable[Path] = (
        input_dir.rglob("*") if recursive else input_dir.iterdir()
    )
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
        items.append(
            InputItem(
                path=path,
                dataset_id="",
                output_relative=relative.parent / f"{relative.stem}.swc",
                region="",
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
    dataset_ids: set[str] | None,
    limit: int | None,
) -> tuple[list[InputItem], str]:
    if input_path is not None and manifest_path is not None:
        raise BaselineBatchError("use either --input or --manifest, not both")
    if dataset_ids is not None and input_path is not None:
        raise BaselineBatchError("--datasets applies only to --manifest input")
    if input_path is not None:
        if input_path.is_file():
            if input_path.suffix.lower() != ".swc":
                raise BaselineBatchError(f"input file is not an SWC: {input_path}")
            items = [
                InputItem(
                    path=input_path,
                    dataset_id="",
                    output_relative=Path(f"{input_path.stem}.swc"),
                    region="",
                )
            ]
            mode = "file"
        elif input_path.is_dir():
            items = _discover_directory(input_path, output_dir, recursive)
            mode = "directory"
        else:
            raise BaselineBatchError(f"input not found: {input_path}")
    else:
        resolved_manifest = manifest_path or DEFAULT_MANIFEST
        items = _read_manifest(resolved_manifest, data_dir, dataset_ids)
        mode = "manifest"
    if limit is not None:
        if limit < 0:
            raise BaselineBatchError("--limit must be non-negative")
        items = items[:limit]
    if not items:
        raise BaselineBatchError("no SWC inputs were discovered")
    return items, mode


def _selected_aliases(value: str) -> list[str]:
    aliases: list[str] = []
    for raw in str(value).split(","):
        if not raw.strip():
            continue
        alias = resolve_baseline_alias(raw)
        if alias not in aliases:
            aliases.append(alias)
    if not aliases:
        raise BaselineBatchError("no baseline methods were selected")
    return aliases


def _load_methods(
    aliases: Sequence[str], config_dir: Path
) -> list[dict[str, Any]]:
    methods: list[dict[str, Any]] = []
    seen_method_keys: dict[str, str] = {}
    for alias in aliases:
        spec = BASELINE_SPECS[alias]
        config_path = config_dir / spec.config_file
        config = spec.config_loader(config_path)
        method_key = str(config.method).strip()
        if method_key in seen_method_keys:
            raise BaselineBatchError(
                f"methods {seen_method_keys[method_key]!r} and {alias!r} "
                f"both use method key {method_key!r}"
            )
        seen_method_keys[method_key] = alias
        methods.append(
            {
                "alias": alias,
                "method": method_key,
                "config": config.to_dict(),
                "config_path": str(config_path),
            }
        )
    return methods


def _build_tasks(
    items: Sequence[InputItem],
    methods: Sequence[dict[str, Any]],
    output_dir: Path,
    overwrite: bool,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for item in items:
        for method in methods:
            method_dir = _safe_component(str(method["method"]), str(method["alias"]))
            output_path = (
                output_dir / method_dir / item.output_relative
            ).resolve()
            tasks.append(
                {
                    "method_alias": method["alias"],
                    "method": method["method"],
                    "config": method["config"],
                    "input_file": str(item.path.resolve()),
                    "output_file": str(output_path),
                    "dataset_id": item.dataset_id,
                    "region": item.region,
                    "overwrite": overwrite,
                }
            )
    return tasks


def _write_summary(
    rows: Sequence[dict[str, Any]],
    *,
    output_dir: Path,
    mode: str,
    config_dir: Path,
    methods: Sequence[dict[str, Any]],
    counts: dict[str, int],
    workers: int,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = output_dir / "baseline_summary.csv"
    summary_json = output_dir / "baseline_summary.json"
    pairs_csv = output_dir / "baseline_pairs.csv"

    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=SUMMARY_COLUMNS,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    pair_rows = []
    for row in rows:
        if row.get("status") not in {"ok", "skipped"}:
            continue
        if not row.get("output_file"):
            continue
        pair_rows.append(
            {
                "method": row.get("method", ""),
                "axon_file": row.get("output_file", ""),
                "skeleton_file": row.get("output_file", ""),
                "skeleton_format": "marked",
                "axon_type": "",
                "skeleton_type": row.get("skeleton_type", ""),
                "dataset_id": row.get("dataset_id", ""),
                "nrn_file_name": Path(str(row.get("input_file", ""))).name,
                "region": row.get("region", ""),
            }
        )
    with pairs_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=PAIR_COLUMNS, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(pair_rows)

    payload = {
        "mode": mode,
        "config_dir": str(config_dir),
        "output_dir": str(output_dir),
        "methods": [
            {
                "alias": method["alias"],
                "method": method["method"],
                "config_path": method["config_path"],
                "config": method["config"],
            }
            for method in methods
        ],
        "counts": counts,
        "workers": workers,
        "summary_csv": str(summary_csv),
        "summary_json": str(summary_json),
        "pairs_csv": str(pairs_csv),
    }
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return summary_csv, summary_json, pairs_csv


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Gao, Liu, and Petkantchin/Markram baseline decompositions "
            "and write marked SWCs plus a Table-2 pair manifest."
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
        "--config-dir",
        type=Path,
        default=DEFAULT_CONFIG_DIR,
        help="directory containing gao.yaml, liu.yaml, and petkantchin.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="output root (default: results/baselines)",
    )
    parser.add_argument(
        "--methods",
        default=DEFAULT_METHODS,
        help=(
            "comma-separated methods: gao, liu, petkantchin (the Table 2 keys "
            "Gao2_method, Liu_method, Markram_method are also accepted)"
        ),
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
        help="process at most this many discovered input SWCs",
    )
    parser.add_argument(
        "--no-recursive",
        dest="recursive",
        action="store_false",
        help="when --input is a directory, do not descend into subdirectories",
    )
    parser.set_defaults(recursive=True)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing baseline outputs (default: skip them)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of worker processes (default: 1)",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="stop after the first failed task",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print one progress line per task",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.limit is not None and args.limit < 0:
            raise BaselineBatchError("--limit must be non-negative")
        if args.workers < 1:
            raise BaselineBatchError("--workers must be at least 1")
        output_dir = args.output.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        aliases = _selected_aliases(args.methods)
        methods = _load_methods(aliases, args.config_dir.resolve())
        record_sets = [
            value.strip() for value in args.datasets.split(",") if value.strip()
        ]
        dataset_ids = set(record_sets) or None
        items, mode = _discover_inputs(
            input_path=args.input.resolve() if args.input is not None else None,
            manifest_path=args.manifest.resolve() if args.manifest is not None else None,
            data_dir=args.data_dir.resolve(),
            output_dir=output_dir,
            recursive=args.recursive,
            dataset_ids=dataset_ids,
            limit=args.limit,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {_clean_message(exc)}", file=sys.stderr)
        return 2

    tasks = _build_tasks(items, methods, output_dir, args.overwrite)
    counts = {
        "discovered": len(tasks),
        "total": 0,
        "ok": 0,
        "skipped": 0,
        "failed": 0,
    }
    rows: list[dict[str, Any]] = []
    stop = False

    def _record(row: dict[str, Any], position: int) -> None:
        nonlocal stop
        rows.append(row)
        status = row.get("status")
        if status == "ok":
            counts["ok"] += 1
        elif status == "skipped":
            counts["skipped"] += 1
        else:
            counts["failed"] += 1
        if args.verbose:
            print(
                f"[{position}/{len(tasks)}] {str(status).upper()} "
                f"{row.get('method_alias', '')} {Path(str(row.get('input_file', ''))).name}",
                flush=True,
            )
        if args.fail_fast and status == "failed":
            stop = True

    if args.workers == 1:
        for position, task in enumerate(tasks, start=1):
            _record(run_baseline_task(task), position)
            if stop:
                break
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for position, row in enumerate(
                executor.map(run_baseline_task, tasks), start=1
            ):
                _record(row, position)
                if stop:
                    break

    counts["total"] = len(rows)
    try:
        summary_csv, summary_json, pairs_csv = _write_summary(
            rows,
            output_dir=output_dir,
            mode=mode,
            config_dir=args.config_dir.resolve(),
            methods=methods,
            counts=counts,
            workers=args.workers,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: cannot write summary: {_clean_message(exc)}", file=sys.stderr)
        return 2

    print(
        f"Processed {counts['total']} of {counts['discovered']} task(s): "
        f"{counts['ok']} ok, {counts['skipped']} skipped, "
        f"{counts['failed']} failed."
    )
    print(f"Summary: {summary_csv}")
    print(f"Summary JSON: {summary_json}")
    print(f"Table 2 pairs: {pairs_csv}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
