"""Pairing and feature-database construction for step-6 retrieval.

The retrieval experiment compares two representations of the same neurons:

* ``raw``      -- the complete source axon SWC;
* ``skeleton`` -- the principal-skeleton SWC produced for that axon.

``discover_pairs`` builds the frozen one-to-one pairing.  The preferred source
is the extraction summary written by ``02_extract_skeletons.py``; when it is
absent, files are paired by their normalized stem (configurable prefix/suffix).
``build_feature_database`` then calls the original ``batch_compute`` program
once per SWC, validates each 3-line NFB record, and assembles the complete NFB
featurebase used by ``neuron_retrieve``.  No algorithm inside BlastNeuron is
reimplemented here.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pandas as pd

from .blastneuron import (
    BlastNeuronRunner,
    MemoryGuard,
    QueryTask,
    TIMING_COLUMNS,
    apply_cpu_affinity,
    effective_worker_count,
    read_feature_record,
    restore_cpu_affinity,
    run_query_stage,
    write_featurebase,
)
from .config import DatabaseConfig, REPO_ROOT, RetrievalConfig

__all__ = [
    "DatabaseError",
    "FeatureStageResult",
    "PairRecord",
    "RepresentationRunResult",
    "build_feature_database",
    "canonical_name",
    "discover_pairs",
    "load_label_map",
    "read_table",
    "run_representation",
    "write_pairs_manifest",
]

PAIR_COLUMNS = [
    "index",
    "neuron_id",
    "dataset_id",
    "label",
    "region",
    "raw_file",
    "skeleton_file",
    "raw_match_file",
    "skeleton_match_file",
    "raw_sha256",
    "skeleton_sha256",
]

FEATURE_TIMING_COLUMNS = [
    "index",
    "query",
    "query_file",
    "feature_file",
    "feature_s",
    "feature_total_s",
    "status",
    "error",
]


class DatabaseError(RuntimeError):
    """A pairing, feature, or retrieval-database problem."""


def read_table(path: str | Path) -> pd.DataFrame:
    """Read CSV/TSV, Excel, or pickled tabular metadata used by this step."""

    source = Path(path)
    suffix = source.suffix.lower()
    if suffix in {".pkl", ".pickle", ".data"}:
        return pd.read_pickle(source)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(source)
    if suffix in {".csv", ".tsv", ".txt"}:
        return pd.read_csv(source, encoding="utf-8-sig", sep=None, engine="python")
    raise DatabaseError(f"unsupported table format: {source}")


def load_label_map(
    path: str | Path, filename_column: str, label_column: str
) -> dict[str, str]:
    """Load a filename->type mapping from a project/legacy metadata table."""

    table = read_table(path)
    for column in (filename_column, label_column):
        if column not in table.columns:
            raise DatabaseError(
                f"label table {Path(path)} lacks column {column!r}; "
                f"available: {', '.join(map(str, table.columns))}"
            )
    mapping: dict[str, str] = {}
    for raw_name, raw_label in zip(
        table[filename_column].tolist(), table[label_column].tolist()
    ):
        if raw_name is None or (isinstance(raw_name, float) and math.isnan(raw_name)):
            continue
        name = str(raw_name).strip()
        if not name:
            continue
        label = "" if raw_label is None else str(raw_label).strip()
        label = label or "(blank)"
        previous = mapping.get(name)
        if previous is not None and previous != label:
            raise DatabaseError(
                f"conflicting labels for {name!r} in {Path(path)}: "
                f"{previous!r} vs {label!r}"
            )
        mapping[name] = label
    if not mapping:
        raise DatabaseError(f"no labels found in {path}")
    return mapping


def canonical_name(filename: str, prefix: str = "", suffix: str = "") -> str:
    """Normalize a file name to the shared neuron identity."""

    stem = Path(str(filename)).stem
    if prefix and stem.startswith(prefix):
        stem = stem[len(prefix) :]
    if suffix and stem.endswith(suffix):
        stem = stem[: -len(suffix)]
    return stem


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _available_memory_bytes() -> int | None:
    """Return Linux ``MemAvailable`` bytes, or ``None`` on other platforms."""

    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _resolve_path(value: Any, anchors: Sequence[Path]) -> Path:
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    for anchor in anchors:
        candidate = anchor / path
        if candidate.exists():
            return candidate
    return anchors[0] / path


def _dataset_id(path: Path, root: Path | None) -> str:
    if root is None:
        return ""
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError:
        return ""
    if len(relative.parts) > 1:
        return relative.parts[0]
    return ""


def _iter_swc(root: Path, sampled_prefix: str | None) -> list[Path]:
    if not root.is_dir():
        return []
    files: list[Path] = []
    for path in sorted(root.rglob("*.swc")):
        if sampled_prefix and path.name.startswith(sampled_prefix):
            continue
        files.append(path)
    return files


@dataclass(frozen=True)
class PairRecord:
    """One complete-axon / principal-skeleton pair."""

    index: int
    neuron_id: str
    dataset_id: str
    label: str
    region: str
    raw_file: Path
    skeleton_file: Path
    raw_match_file: Path | None = None
    skeleton_match_file: Path | None = None
    raw_sha256: str = ""
    skeleton_sha256: str = ""

    def file_for(self, representation: str) -> Path:
        if representation == "raw":
            return self.raw_file
        if representation == "skeleton":
            return self.skeleton_file
        raise DatabaseError(f"unknown representation: {representation!r}")

    def match_file_for(self, representation: str) -> Path:
        if representation == "raw":
            match = self.raw_match_file
        elif representation == "skeleton":
            match = self.skeleton_match_file
        else:
            raise DatabaseError(f"unknown representation: {representation!r}")
        return match if match is not None and match.is_file() else self.file_for(representation)

    def to_row(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "neuron_id": self.neuron_id,
            "dataset_id": self.dataset_id,
            "label": self.label,
            "region": self.region,
            "raw_file": str(self.raw_file),
            "skeleton_file": str(self.skeleton_file),
            "raw_match_file": "" if self.raw_match_file is None else str(self.raw_match_file),
            "skeleton_match_file": ""
            if self.skeleton_match_file is None
            else str(self.skeleton_match_file),
            "raw_sha256": self.raw_sha256,
            "skeleton_sha256": self.skeleton_sha256,
        }


def _valid_manifest_names(path: Path) -> set[str] | None:
    if not path.is_file():
        return None
    table = read_table(path)
    if "status" in table.columns:
        valid = table[table["status"].astype(str).str.lower() == "valid"]
    else:
        valid = table
    if "swc_file" not in valid.columns:
        raise DatabaseError(f"preparation manifest {path} lacks an 'swc_file' column")
    return {Path(str(value)).name for value in valid["swc_file"].tolist() if str(value).strip()}


def _summary_entries(
    path: Path,
    config: DatabaseConfig,
    base_dir: Path,
) -> list[dict[str, Any]]:
    table = read_table(path)
    required = {"input_file", "output_file"}
    missing = required.difference(table.columns)
    if missing:
        raise DatabaseError(
            f"extraction summary {path} lacks required column(s): {', '.join(sorted(missing))}"
        )
    entries: list[dict[str, Any]] = []
    anchors = [base_dir, path.parent, path.parent.parent, Path.cwd()]
    for _, row in table.iterrows():
        status = str(row.get("status", "ok")).strip().lower()
        if status and status not in {"ok", "success"}:
            continue
        input_value = row.get("input_file")
        output_value = row.get("output_file")
        if not str(input_value).strip() or not str(output_value).strip():
            continue
        raw = _resolve_path(input_value, anchors)
        skeleton = _resolve_path(output_value, anchors)
        if not raw.is_file() or not skeleton.is_file():
            continue
        entries.append(
            {
                "raw": raw,
                "skeleton": skeleton,
                "dataset_id": str(row.get("dataset_id", "") or "").strip(),
                "region": str(
                    row.get("region", row.get("soma_major_region", "")) or ""
                ).strip(),
            }
        )
    return entries


def discover_pairs(
    config: DatabaseConfig,
    *,
    base_dir: str | Path = REPO_ROOT,
    progress: Callable[[str], None] | None = None,
) -> list[PairRecord]:
    """Pair complete axons with principal skeletons and freeze the manifest.

    The extraction summary is authoritative when it yields pairs.  Otherwise
    both directory trees are discovered and paired by normalized stem and
    dataset directory.  Every raw SWC must have a skeleton unless the summary
    explicitly excludes it (for example because extraction failed); this
    prevents silently shrinking the retrieval database.
    """

    base = Path(base_dir).resolve()
    raw_root = config.raw_root.resolve() if config.raw_root is not None else None
    skeleton_root = config.skeleton_root.resolve() if config.skeleton_root is not None else None

    manifest_names = (
        _valid_manifest_names(config.preparation_manifest)
        if config.preparation_manifest is not None and config.preparation_manifest.is_file()
        else None
    )
    labels = (
        load_label_map(
            config.labels, config.label_filename_column, config.label_column
        )
        if config.labels is not None and config.labels.is_file()
        else {}
    )
    if config.labeled_only and not labels:
        raise DatabaseError(
            "database.labeled_only is true but no usable database.labels table was found"
        )

    def build_record(
        raw: Path, skeleton: Path, dataset_id: str, region: str
    ) -> PairRecord | None:
        label = labels.get(raw.name, "")
        if config.labeled_only and not label:
            return None
        raw_match = None
        skeleton_match = None
        if config.sampled_prefix:
            candidate = raw.with_name(config.sampled_prefix + raw.name)
            if candidate.is_file():
                raw_match = candidate
            candidate = skeleton.with_name(config.sampled_prefix + skeleton.name)
            if candidate.is_file():
                skeleton_match = candidate
        return PairRecord(
            index=0,
            neuron_id=canonical_name(raw.name, config.raw_prefix, config.raw_suffix),
            dataset_id=dataset_id,
            label=label,
            region=region,
            raw_file=raw,
            skeleton_file=skeleton,
            raw_match_file=raw_match,
            skeleton_match_file=skeleton_match,
            raw_sha256=_sha256(raw) if config.hash_files else "",
            skeleton_sha256=_sha256(skeleton) if config.hash_files else "",
        )

    records: list[PairRecord] = []
    summary_entries: list[dict[str, Any]] = []
    if config.extraction_summary is not None and config.extraction_summary.is_file():
        summary_entries = _summary_entries(config.extraction_summary, config, base)
    if summary_entries:
        # The extraction summary is authoritative: it already records which
        # complete axon produced which skeleton.  Failed/skipped extraction
        # rows are intentionally not present and therefore not retrieved.
        for entry in sorted(summary_entries, key=lambda item: (str(item["raw"]).lower(),)):
            raw = entry["raw"]
            if manifest_names is not None and raw.name not in manifest_names:
                continue
            record = build_record(
                raw, entry["skeleton"], entry["dataset_id"], entry["region"]
            )
            if record is not None:
                records.append(record)
        if not records:
            raise DatabaseError(
                "extraction summary produced no usable raw/skeleton pairs"
            )
    else:
        raw_files: list[Path]
        if raw_root is not None and raw_root.is_dir():
            raw_files = _iter_swc(raw_root, config.sampled_prefix)
        elif config.preparation_manifest is not None and config.preparation_manifest.is_file():
            table = read_table(config.preparation_manifest)
            if "swc_file" not in table.columns:
                raise DatabaseError(
                    f"preparation manifest {config.preparation_manifest} lacks 'swc_file'"
                )
            valid = table
            if "status" in table.columns:
                valid = table[table["status"].astype(str).str.lower() == "valid"]
            anchors = [
                base,
                config.preparation_manifest.parent,
                config.preparation_manifest.parent.parent,
            ]
            raw_files = sorted(
                {
                    _resolve_path(value, anchors)
                    for value in valid["swc_file"].tolist()
                    if str(value).strip()
                }
            )
            raw_files = [path for path in raw_files if path.is_file()]
        else:
            raise DatabaseError(
                "no raw SWC source found: configure database.raw_root or "
                "database.preparation_manifest"
            )
        if manifest_names is not None and raw_root is not None:
            raw_files = [path for path in raw_files if path.name in manifest_names]
        if not raw_files:
            raise DatabaseError("no raw SWC files found for retrieval")

        if skeleton_root is None or not skeleton_root.is_dir():
            raise DatabaseError(
                "no usable extraction summary and database.skeleton_root is missing"
            )
        skeleton_index: dict[tuple[str, str], Path] = {}
        for path in sorted(skeleton_root.rglob("*.swc")):
            if config.sampled_prefix and path.name.startswith(config.sampled_prefix):
                continue
            dataset = _dataset_id(path, skeleton_root)
            neuron = canonical_name(path.name, config.skeleton_prefix, config.skeleton_suffix)
            key = (dataset, neuron)
            if key in skeleton_index:
                raise DatabaseError(
                    "ambiguous skeleton pairing for "
                    f"{dataset + '/' if dataset else ''}{neuron}: "
                    f"{skeleton_index[key]} and {path}"
                )
            skeleton_index[key] = path
        if not skeleton_index:
            raise DatabaseError("no skeleton SWC files found for retrieval")

        missing: list[str] = []
        for raw in raw_files:
            dataset_id = _dataset_id(raw, raw_root) if raw_root is not None else ""
            neuron = canonical_name(raw.name, config.raw_prefix, config.raw_suffix)
            skeleton = skeleton_index.get((dataset_id, neuron))
            if skeleton is None:
                missing.append(str(raw))
                continue
            record = build_record(raw, skeleton, dataset_id, "")
            if record is not None:
                records.append(record)
        if missing:
            preview = ", ".join(missing[:5])
            raise DatabaseError(
                f"{len(missing)} raw SWC file(s) have no paired skeleton: {preview}"
                + (" ..." if len(missing) > 5 else "")
            )

    if not records:
        raise DatabaseError("no raw/skeleton pairs found")
    records.sort(key=lambda record: (record.dataset_id, record.raw_file.name.lower()))
    indexed: list[PairRecord] = []
    for index, record in enumerate(records):
        indexed.append(
            PairRecord(
                index=index,
                neuron_id=record.neuron_id,
                dataset_id=record.dataset_id,
                label=record.label,
                region=record.region,
                raw_file=record.raw_file,
                skeleton_file=record.skeleton_file,
                raw_match_file=record.raw_match_file,
                skeleton_match_file=record.skeleton_match_file,
                raw_sha256=record.raw_sha256,
                skeleton_sha256=record.skeleton_sha256,
            )
        )
    if progress is not None:
        progress(f"paired {len(indexed)} neurons")
    return indexed


def write_pairs_manifest(path: str | Path, pairs: Sequence[PairRecord]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for pair in pairs:
            writer.writerow(pair.to_row())
    temporary.replace(destination)
    return destination


@dataclass
class FeatureStageResult:
    featurebase: Path
    feature_timings_csv: Path
    timings: list[dict[str, Any]]
    info: dict[str, Any]


@dataclass
class RepresentationRunResult:
    representation: str
    work_dir: Path
    featurebase: Path
    feature_timings_csv: Path
    timings_csv: Path
    top1_results_csv: Path
    pairs: list[PairRecord]
    rows: list[dict[str, Any]]
    feature_info: dict[str, Any]
    workers: int
    cpu_affinity: str
    successful: int
    failed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "representation": self.representation,
            "work_dir": str(self.work_dir),
            "featurebase": str(self.featurebase),
            "feature_timings_csv": str(self.feature_timings_csv),
            "timings_csv": str(self.timings_csv),
            "top1_results_csv": str(self.top1_results_csv),
            "pairs": len(self.pairs),
            "successful": self.successful,
            "failed": self.failed,
            "workers": self.workers,
            "cpu_affinity": self.cpu_affinity,
            "feature_info": self.feature_info,
        }


def build_feature_database(
    pairs: Sequence[PairRecord],
    representation: str,
    runner: BlastNeuronRunner,
    work_dir: str | Path,
    *,
    overwrite: bool = False,
    require_all: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> FeatureStageResult:
    """Run ``batch_compute`` for every SWC and assemble the NFB featurebase."""

    root = Path(work_dir)
    feature_root = root / "features"
    feature_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    records = []
    failures: list[str] = []
    started = time.monotonic()
    for position, pair in enumerate(pairs, start=1):
        source = pair.file_for(representation).resolve()
        folder = feature_root / f"{pair.index:04d}_{source.stem}"
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / "features.nfb"
        row: dict[str, Any] = {
            "index": pair.index,
            "query": source.name,
            "query_file": str(source),
            "feature_file": str(destination),
            "feature_s": None,
            "feature_total_s": None,
            "status": "not_run",
            "error": "",
        }
        item_started = time.monotonic()
        try:
            reused = False
            if not overwrite and destination.is_file():
                try:
                    record = read_feature_record(destination, expected_path=source)
                    reused = True
                    timing_file = folder / "feature_timing.json"
                    if timing_file.is_file():
                        try:
                            timing = json.loads(timing_file.read_text(encoding="utf-8"))
                            row["feature_s"] = timing.get("feature_s")
                            row["feature_total_s"] = timing.get("feature_total_s")
                        except (OSError, ValueError, TypeError):
                            pass
                except Exception:
                    reused = False
            if not reused:
                result = runner.compute_features(
                    source,
                    destination,
                    log_path=folder / "feature.log",
                )
                row["feature_s"] = result.wall_s
                if not result.ok:
                    row["status"] = result.status
                    row["error"] = (
                        f"feature program returned status {result.status} "
                        f"(returncode={result.returncode})"
                    )
                    raise DatabaseError(row["error"])
                record = read_feature_record(destination, expected_path=source)
            row["status"] = "ok"
            records.append(record)
        except Exception as exc:
            if row["status"] in {"not_run", "ok"}:
                row["status"] = "invalid_artifact"
            if not row["error"]:
                row["error"] = str(exc)
            failures.append(f"{source.name}: {row['error']}")
        if row["feature_total_s"] is not None:
            elapsed = row["feature_total_s"]
        else:
            elapsed = time.monotonic() - item_started
            row["feature_total_s"] = elapsed
        if row["status"] == "ok" and not reused:
            (folder / "feature_timing.json").write_text(
                json.dumps(
                    {
                        "feature_s": row["feature_s"],
                        "feature_total_s": row["feature_total_s"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        rows.append(row)
        if progress is not None:
            progress(position, len(pairs))

    feature_timings_csv = root / "feature_timings.csv"
    with feature_timings_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=FEATURE_TIMING_COLUMNS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)

    if failures and require_all:
        preview = "; ".join(failures[:5])
        raise DatabaseError(
            f"{len(failures)} of {len(pairs)} feature computation(s) failed: {preview}"
        )
    if not records:
        raise DatabaseError("no valid feature records were produced")
    if require_all and len(records) != len(pairs):
        raise DatabaseError(
            f"featurebase would contain {len(records)} records for {len(pairs)} inputs"
        )
    featurebase = write_featurebase(root / "featurebase.nfb", records)
    digest = hashlib.sha256(featurebase.read_bytes()).hexdigest()
    info = {
        "records": len(records),
        "physical_lines": 3 * len(records),
        "bytes": featurebase.stat().st_size,
        "sha256": digest,
        "assemble_validation_s": time.monotonic() - started,
        "representation": representation,
    }
    return FeatureStageResult(
        featurebase=featurebase,
        feature_timings_csv=feature_timings_csv,
        timings=rows,
        info=info,
    )


def _write_timings(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=TIMING_COLUMNS, extrasaction="ignore", restval=""
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    temporary.replace(path)
    return path


def _write_top1(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["index", "query", "target"],
            extrasaction="ignore",
            restval="",
        )
        writer.writeheader()
        for row in rows:
            if not row.get("target"):
                continue
            writer.writerow(
                {
                    "index": row.get("index", ""),
                    "query": row.get("query", ""),
                    "target": row.get("target", ""),
                }
            )
    temporary.replace(path)
    return path


def run_representation(
    config: RetrievalConfig,
    pairs: Sequence[PairRecord],
    representation: str,
    runner: BlastNeuronRunner,
    *,
    workers: int | None = None,
    overwrite_features: bool = False,
    query_limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> RepresentationRunResult:
    """Build features and run all query pipelines for one representation."""

    work_dir = config.database.work_dir / representation
    work_dir.mkdir(parents=True, exist_ok=True)
    memory_guard = None
    if config.blastneuron.parallel.enabled:
        memory_budget = int(
            config.blastneuron.parallel.memory_budget_gib * 1024**3
        )
        available = _available_memory_bytes()
        if available is not None:
            memory_budget = min(
                memory_budget,
                max(
                    0,
                    available
                    - int(config.blastneuron.parallel.memory_reserve_gib * 1024**3)
                    - 512 * 1024**2,
                ),
            )
        minimum = int(config.blastneuron.parallel.min_memory_mib * 1024**2)
        if memory_budget < minimum:
            raise DatabaseError(
                "insufficient matching memory budget: "
                f"{memory_budget} bytes < minimum {minimum} bytes"
            )
        memory_guard = MemoryGuard(memory_budget, min_bytes=minimum)
    if progress is not None:
        progress(f"[{representation}] computing features for {len(pairs)} neurons")
    feature_stage = build_feature_database(
        pairs,
        representation,
        runner,
        work_dir,
        overwrite=overwrite_features,
        progress=(
            (lambda position, total: progress(f"[{representation}] feature {position}/{total}"))
            if progress is not None
            else None
        ),
    )
    feature_rows = {int(row["index"]): row for row in feature_stage.timings}

    unique_names: dict[str, Path] = {}
    for pair in pairs:
        source = pair.file_for(representation)
        if source.name in unique_names:
            raise DatabaseError(
                f"duplicate {representation} file name in the retrieval database: "
                f"{source.name}"
            )
        unique_names[source.name] = source
    database_paths = dict(unique_names)
    match_paths = {
        pair.file_for(representation).name: pair.match_file_for(representation)
        for pair in pairs
    }

    effective = effective_worker_count(config.blastneuron, workers)
    previous_affinity, selected_affinity = (None, None)
    if effective > 1:
        previous_affinity, selected_affinity = apply_cpu_affinity(effective)
    affinity_text = (
        ";".join(str(cpu) for cpu in selected_affinity)
        if selected_affinity
        else "unrestricted"
    )
    mode = "parallel" if effective > 1 else "sequential"
    limit = len(pairs)
    if query_limit is not None:
        limit = min(limit, max(1, int(query_limit)))
    elif config.database.query_limit is not None:
        limit = min(limit, config.database.query_limit)

    tasks: list[QueryTask] = []
    for pair in pairs[:limit]:
        source = pair.file_for(representation)
        feature_row = feature_rows[pair.index]
        output = work_dir / "results" / f"{pair.index:04d}_{Path(source).stem}"
        tasks.append(
            QueryTask(
                index=pair.index,
                name=source.name,
                query_file=str(source),
                match_file=str(pair.match_file_for(representation)),
                output_dir=str(output),
                feature_s=feature_row.get("feature_s"),
                feature_total_s=feature_row.get("feature_total_s"),
                feature_status=str(feature_row.get("status", "not_run")),
                execution_mode=mode,
                max_workers=effective,
                cpu_affinity=affinity_text,
            )
        )
    try:
        rows = run_query_stage(
            runner,
            tasks,
            featurebase=feature_stage.featurebase,
            database_paths=database_paths,
            match_paths=match_paths,
            workers=effective,
            memory_guard=memory_guard,
        )
    finally:
        restore_cpu_affinity(previous_affinity)
    for row in rows:
        if not row.get("feature_execution_mode"):
            row["feature_execution_mode"] = "sequential"
    timings_csv = _write_timings(work_dir / "timings.csv", rows)
    top1_csv = _write_top1(work_dir / "top1_results.csv", rows)
    successful = sum(row.get("overall_status") == "success" for row in rows)
    result = RepresentationRunResult(
        representation=representation,
        work_dir=work_dir,
        featurebase=feature_stage.featurebase,
        feature_timings_csv=feature_stage.feature_timings_csv,
        timings_csv=timings_csv,
        top1_results_csv=top1_csv,
        pairs=list(pairs),
        rows=rows,
        feature_info=feature_stage.info,
        workers=effective,
        cpu_affinity=affinity_text,
        successful=successful,
        failed=len(rows) - successful,
    )
    (work_dir / "run_summary.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result
