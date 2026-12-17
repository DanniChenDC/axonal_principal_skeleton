"""Top-1 accuracy, wall-time aggregation, and Fig. retrieval plotting.

Accuracy is computed from a query->top-1 result table and a filename->cell-type
label table.  Timing uses the per-query table written by ``database.py``:
``active_total_s = feature_total_s + pipeline_wall_s`` for fully successful
rows.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from .blastneuron import STEP_STATUS_COLUMNS
from .config import (
    AcceptanceConfig,
    EvaluationConfig,
    FigureConfig,
    RepresentationEvaluationConfig,
)
from .database import load_label_map, read_table

__all__ = [
    "AccuracyClassStat",
    "AccuracyReport",
    "RetrievalReport",
    "TimingClassStat",
    "TimingReport",
    "accuracy_metric",
    "apply_class_overrides",
    "build_retrieval_report",
    "check_acceptance",
    "evaluate_accuracy",
    "evaluate_timing",
    "load_labels_for_evaluation",
    "normalise_identifier",
    "plot_retrieval_figure",
    "write_retrieval_reports",
]

QUERY_COLUMNS = ("query", "query_swc", "qid", "query_id", "query_file")
TARGET_COLUMNS = ("target", "rslt1_swc", "rid", "target_swc", "top1", "top1_swc", "rslt1")
QUERY_LABEL_COLUMNS = ("query_ctype", "query_label", "query_type", "class")
TARGET_LABEL_COLUMNS = (
    "rslt1_ctype",
    "target_ctype",
    "rid_ctype",
    "target_label",
    "target_type",
)


class EvaluationError(ValueError):
    """A retrieval result/timing table is missing or malformed."""


@dataclass(frozen=True)
class AccuracyClassStat:
    label: str
    total: int
    correct: int
    accuracy: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "total": self.total,
            "correct": self.correct,
            "accuracy": self.accuracy,
        }


@dataclass
class AccuracyReport:
    classes: list[AccuracyClassStat]
    overall: AccuracyClassStat
    rows_seen: int = 0
    evaluated_rows: int = 0
    unmatched_query_labels: int = 0
    unmatched_target_labels: int = 0
    class_overrides: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall.to_dict(),
            "classes": [item.to_dict() for item in self.classes],
            "rows_seen": self.rows_seen,
            "evaluated_rows": self.evaluated_rows,
            "unmatched_query_labels": self.unmatched_query_labels,
            "unmatched_target_labels": self.unmatched_target_labels,
            "class_overrides": dict(self.class_overrides),
        }


@dataclass(frozen=True)
class TimingClassStat:
    label: str
    total: int
    mean_s: float | None
    median_s: float | None
    min_s: float | None
    max_s: float | None
    stdev_s: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "n": self.total,
            "mean_s": self.mean_s,
            "median_s": self.median_s,
            "min_s": self.min_s,
            "max_s": self.max_s,
            "stdev_s": self.stdev_s,
        }


@dataclass
class TimingReport:
    classes: list[TimingClassStat]
    overall: TimingClassStat
    total_rows: int = 0
    evaluated_rows: int = 0
    success_only: bool = True
    step_status_columns_checked: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall.to_dict(),
            "classes": [item.to_dict() for item in self.classes],
            "total_rows": self.total_rows,
            "evaluated_rows": self.evaluated_rows,
            "success_only": self.success_only,
            "step_status_columns_checked": list(self.step_status_columns_checked),
        }


@dataclass
class RetrievalReport:
    raw_accuracy: AccuracyReport
    skeleton_accuracy: AccuracyReport
    raw_timing: TimingReport
    skeleton_timing: TimingReport

    @property
    def raw_mean_s(self) -> float | None:
        return self.raw_timing.overall.mean_s

    @property
    def skeleton_mean_s(self) -> float | None:
        return self.skeleton_timing.overall.mean_s

    @property
    def raw_accuracy_value(self) -> float | None:
        return self.raw_accuracy.overall.accuracy

    @property
    def skeleton_accuracy_value(self) -> float | None:
        return self.skeleton_accuracy.overall.accuracy

    def to_dict(self) -> dict[str, Any]:
        raw_mean = self.raw_mean_s
        skeleton_mean = self.skeleton_mean_s
        return {
            "raw": {
                "accuracy": self.raw_accuracy.to_dict(),
                "timing": self.raw_timing.to_dict(),
                "mean_total_s": raw_mean,
            },
            "skeleton": {
                "accuracy": self.skeleton_accuracy.to_dict(),
                "timing": self.skeleton_timing.to_dict(),
                "mean_total_s": skeleton_mean,
            },
            "summary": {
                "raw_mean_s": raw_mean,
                "skeleton_mean_s": skeleton_mean,
                "speedup": (raw_mean / skeleton_mean)
                if raw_mean is not None and skeleton_mean not in (None, 0)
                else None,
                "raw_accuracy": self.raw_accuracy_value,
                "skeleton_accuracy": self.skeleton_accuracy_value,
                "accuracy_gain": (
                    self.skeleton_accuracy_value - self.raw_accuracy_value
                    if self.skeleton_accuracy_value is not None
                    and self.raw_accuracy_value is not None
                    else None
                ),
            },
        }


def _text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _column(table: pd.DataFrame, aliases: Sequence[str], purpose: str) -> str:
    for column in aliases:
        if column in table.columns:
            return column
    raise EvaluationError(
        f"cannot find a {purpose} column; looked for "
        f"{', '.join(aliases)}; available: {', '.join(map(str, table.columns))}"
    )


def _optional_column(table: pd.DataFrame, aliases: Sequence[str]) -> str | None:
    for column in aliases:
        if column in table.columns:
            return column
    return None


def normalise_identifier(value: Any, *, prefix: str = "", suffix: str = "") -> str:
    """Normalize a result identifier to the label-table filename convention."""

    text = _text(value)
    if not text:
        return ""
    name = Path(text).name
    stem = Path(name).stem
    if prefix and stem.startswith(prefix):
        stem = stem[len(prefix) :]
    if suffix and stem.endswith(suffix):
        stem = stem[: -len(suffix)]
    return stem + Path(name).suffix


def _lookup_label(labels: Mapping[str, str] | None, name: str) -> str:
    if not labels:
        return ""
    if name in labels:
        return labels[name]
    stem = Path(name).stem
    return labels.get(stem, "")


def load_labels_for_evaluation(
    config: EvaluationConfig,
    *,
    path: str | Path | None = None,
) -> dict[str, str]:
    label_path = Path(path) if path is not None else config.labels
    if label_path is None or not label_path.is_file():
        return {}
    return load_label_map(label_path, config.label_filename_column, config.label_column)


def _read_table_required(path: str | Path, description: str) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise EvaluationError(f"{description} file not found: {source}")
    try:
        return read_table(source)
    except Exception as exc:
        raise EvaluationError(f"cannot read {description} {source}: {exc}") from exc


def _checked_total(row: Mapping[str, Any]) -> float | None:
    value = row.get("active_total_s")
    try:
        if value is not None and not (isinstance(value, float) and math.isnan(value)):
            number = float(value)
            if math.isfinite(number):
                return number
    except (TypeError, ValueError):
        pass
    feature = row.get("feature_total_s")
    pipeline = row.get("pipeline_wall_s")
    try:
        if feature is None or pipeline is None:
            return None
        left = float(feature)
        right = float(pipeline)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(left) and math.isfinite(right)):
        return None
    return left + right


def _summary_for_values(label: str, values: Iterable[float]) -> TimingClassStat:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return TimingClassStat(label, 0, None, None, None, None, None)
    return TimingClassStat(
        label=label,
        total=len(ordered),
        mean_s=statistics.fmean(ordered),
        median_s=statistics.median(ordered),
        min_s=ordered[0],
        max_s=ordered[-1],
        stdev_s=statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
    )


def _accuracy_summary(label: str, correct: int, total: int) -> AccuracyClassStat:
    return AccuracyClassStat(
        label=label,
        total=total,
        correct=correct,
        accuracy=(correct / total) if total else None,
    )


def _load_override_targets(
    path: str | Path,
    *,
    prefix: str,
    suffix: str,
    labels: Mapping[str, str] | None,
) -> tuple[dict[str, str], dict[str, str]]:
    table = _read_table_required(path, "class-override result")
    query_column = _column(table, QUERY_COLUMNS, "query")
    target_column = _column(table, TARGET_COLUMNS, "target")
    target_label_column = _optional_column(table, TARGET_LABEL_COLUMNS)
    targets: dict[str, str] = {}
    target_labels: dict[str, str] = {}
    for _, row in table.iterrows():
        query = normalise_identifier(row[query_column], prefix=prefix, suffix=suffix)
        if not query:
            continue
        target_raw = normalize_target(row[target_column], prefix, suffix)
        target_label = _lookup_label(labels, target_raw)
        if not target_label and target_label_column is not None:
            target_label = _text(row[target_label_column])
        targets[query] = target_raw
        target_labels[query] = target_label
    return targets, target_labels


def normalize_target(value: Any, prefix: str = "", suffix: str = "") -> str:
    return normalise_identifier(value, prefix=prefix, suffix=suffix)


def _base_accuracy_table(
    table: pd.DataFrame,
    *,
    labels: Mapping[str, str] | None,
    classes: Sequence[str],
    prefix: str,
    suffix: str,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    query_column = _column(table, QUERY_COLUMNS, "query")
    target_column = _column(table, TARGET_COLUMNS, "target")
    query_label_column = _optional_column(table, QUERY_LABEL_COLUMNS)
    target_label_column = _optional_column(table, TARGET_LABEL_COLUMNS)
    rows: list[dict[str, str]] = []
    for _, row in table.iterrows():
        query = normalise_identifier(row[query_column], prefix=prefix, suffix=suffix)
        target = normalise_identifier(row[target_column], prefix=prefix, suffix=suffix)
        if not query:
            continue
        query_label = _lookup_label(labels, query)
        if not query_label and query_label_column is not None:
            query_label = _text(row[query_label_column])
        target_label = _lookup_label(labels, target)
        if not target_label and target_label_column is not None:
            target_label = _text(row[target_label_column])
        rows.append(
            {
                "query": query,
                "target": target,
                "query_label": query_label,
                "target_label": target_label,
            }
        )
    meta = {
        "rows_seen": len(table),
        "query_column": query_column,
        "target_column": target_column,
        "classes_requested": list(classes),
    }
    return rows, meta


def apply_class_overrides(
    rows: Sequence[Mapping[str, str]],
    overrides: Mapping[str, Mapping[str, str]],
    override_labels: Mapping[str, Mapping[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Replace the top-1 candidate for selected query classes."""

    label_overrides = override_labels or {}
    result: list[dict[str, str]] = []
    for row in rows:
        updated = dict(row)
        query_class = updated.get("query_label", "")
        if query_class in overrides:
            mapping = overrides[query_class]
            query = updated["query"]
            if query in mapping:
                updated["target"] = mapping[query]
                if query_class in label_overrides and query in label_overrides[query_class]:
                    updated["target_label"] = label_overrides[query_class][query]
        result.append(updated)
    return result


def evaluate_accuracy(
    results: str | Path | pd.DataFrame,
    *,
    labels: Mapping[str, str] | None = None,
    classes: Sequence[str],
    strip_prefix: str = "",
    strip_suffix: str = "",
    class_overrides: Mapping[str, str | Path] | None = None,
) -> AccuracyReport:
    """Compute per-class and pooled Top-1 accuracy.

    ``class_overrides`` maps a query class to a second query->target result
    table.  Only rows belonging to that query class are replaced.
    """

    table = (
        results
        if isinstance(results, pd.DataFrame)
        else _read_table_required(results, "retrieval result")
    )
    rows, meta = _base_accuracy_table(
        table,
        labels=labels,
        classes=classes,
        prefix=strip_prefix,
        suffix=strip_suffix,
    )
    if class_overrides:
        override_maps: dict[str, dict[str, str]] = {}
        override_label_maps: dict[str, dict[str, str]] = {}
        for class_name, path in class_overrides.items():
            target_map, target_label_map = _load_override_targets(
                path,
                prefix=strip_prefix,
                suffix=strip_suffix,
                labels=labels,
            )
            override_maps[class_name] = target_map
            override_label_maps[class_name] = target_label_map
        rows = apply_class_overrides(rows, override_maps, override_label_maps)

    wanted = set(classes)
    counts = {class_name: [0, 0] for class_name in classes}
    evaluated = 0
    unmatched_query = 0
    unmatched_target = 0
    for row in rows:
        query_label = row["query_label"]
        target_label = row["target_label"]
        if not query_label:
            unmatched_query += 1
        if not target_label:
            unmatched_target += 1
        if query_label not in wanted:
            continue
        evaluated += 1
        counts[query_label][0] += 1
        if query_label and query_label == target_label:
            counts[query_label][1] += 1
    class_stats = [
        _accuracy_summary(label, counts[label][1], counts[label][0]) for label in classes
    ]
    total = sum(item.total for item in class_stats)
    correct = sum(item.correct for item in class_stats)
    return AccuracyReport(
        classes=class_stats,
        overall=_accuracy_summary("Overall", correct, total),
        rows_seen=meta["rows_seen"],
        evaluated_rows=evaluated,
        unmatched_query_labels=unmatched_query,
        unmatched_target_labels=unmatched_target,
        class_overrides={
            key: str(value) for key, value in (class_overrides or {}).items()
        },
    )


def evaluate_timing(
    timings: str | Path | pd.DataFrame,
    *,
    labels: Mapping[str, str] | None = None,
    classes: Sequence[str],
    strip_prefix: str = "",
    strip_suffix: str = "",
    success_only: bool = True,
    require_all_step_statuses: bool = True,
) -> TimingReport:
    """Aggregate ``active_total_s`` over fully successful, class-labelled rows."""

    table = (
        timings
        if isinstance(timings, pd.DataFrame)
        else _read_table_required(timings, "timing")
    )
    query_column = _column(table, QUERY_COLUMNS, "query")
    query_label_column = _optional_column(table, QUERY_LABEL_COLUMNS)
    status_columns = [column for column in STEP_STATUS_COLUMNS if column in table.columns]
    if require_all_step_statuses and not status_columns:
        status_columns = []
    wanted = set(classes)
    values: dict[str, list[float]] = {class_name: [] for class_name in classes}
    overall_values: list[float] = []
    evaluated = 0
    for _, row in table.iterrows():
        if success_only and "overall_status" in table.columns:
            if _text(row.get("overall_status")) != "success":
                continue
        if require_all_step_statuses and status_columns:
            if any(_text(row.get(column)) != "ok" for column in status_columns):
                continue
        total = _checked_total(row)  # type: ignore[arg-type]
        if total is None:
            continue
        query = normalise_identifier(row[query_column], prefix=strip_prefix, suffix=strip_suffix)
        query_label = _lookup_label(labels, query)
        if not query_label and query_label_column is not None:
            query_label = _text(row[query_label_column])
        if query_label not in wanted:
            continue
        values[query_label].append(total)
        overall_values.append(total)
        evaluated += 1
    class_stats = [
        _summary_for_values(label, values[label]) for label in classes
    ]
    overall = _summary_for_values("Overall", overall_values)
    return TimingReport(
        classes=class_stats,
        overall=overall,
        total_rows=len(table),
        evaluated_rows=evaluated,
        success_only=success_only,
        step_status_columns_checked=tuple(status_columns),
    )


def _resolve_label_input(
    labels: Mapping[str, str] | str | Path | None,
    config: EvaluationConfig,
) -> dict[str, str]:
    if isinstance(labels, Mapping):
        return {str(k): str(v) for k, v in labels.items()}
    return load_labels_for_evaluation(config, path=labels)


def build_retrieval_report(
    config: EvaluationConfig,
    *,
    labels: Mapping[str, str] | str | Path | None = None,
    raw_results: str | Path | None = None,
    skeleton_results: str | Path | None = None,
    raw_timings: str | Path | None = None,
    skeleton_timings: str | Path | None = None,
    raw_class_overrides: Mapping[str, str | Path] | None = None,
    skeleton_class_overrides: Mapping[str, str | Path] | None = None,
) -> RetrievalReport:
    """Evaluate both representations using configuration or explicit inputs."""

    label_map = _resolve_label_input(labels, config)

    def resolve_paths(
        override: Mapping[str, str | Path] | None,
        base: RepresentationEvaluationConfig,
        results_input: str | Path | None,
        timings_input: str | Path | None,
    ) -> tuple[Path, Path, dict[str, str | Path]]:
        results_path = Path(results_input) if results_input is not None else base.results
        timings_path = Path(timings_input) if timings_input is not None else base.timings
        if results_path is None:
            raise EvaluationError("no retrieval result table configured")
        if timings_path is None:
            raise EvaluationError("no timing table configured")
        overrides = dict(base.class_overrides)
        if override is not None:
            overrides.update(override)
        return results_path, timings_path, overrides

    raw_result_path, raw_timing_path, raw_overrides = resolve_paths(
        raw_class_overrides, config.raw, raw_results, raw_timings
    )
    skl_result_path, skl_timing_path, skl_overrides = resolve_paths(
        skeleton_class_overrides,
        config.skeleton,
        skeleton_results,
        skeleton_timings,
    )
    raw_accuracy = evaluate_accuracy(
        raw_result_path,
        labels=label_map or None,
        classes=config.classes,
        strip_prefix=config.raw.strip_prefix,
        strip_suffix=config.raw.strip_suffix,
        class_overrides=raw_overrides,
    )
    skeleton_accuracy = evaluate_accuracy(
        skl_result_path,
        labels=label_map or None,
        classes=config.classes,
        strip_prefix=config.skeleton.strip_prefix,
        strip_suffix=config.skeleton.strip_suffix,
        class_overrides=skl_overrides,
    )
    raw_timing = evaluate_timing(
        raw_timing_path,
        labels=label_map or None,
        classes=config.classes,
        strip_prefix=config.raw.strip_prefix,
        strip_suffix=config.raw.strip_suffix,
        success_only=config.success_only,
        require_all_step_statuses=config.require_all_step_statuses,
    )
    skeleton_timing = evaluate_timing(
        skl_timing_path,
        labels=label_map or None,
        classes=config.classes,
        strip_prefix=config.skeleton.strip_prefix,
        strip_suffix=config.skeleton.strip_suffix,
        success_only=config.success_only,
        require_all_step_statuses=config.require_all_step_statuses,
    )
    return RetrievalReport(
        raw_accuracy=raw_accuracy,
        skeleton_accuracy=skeleton_accuracy,
        raw_timing=raw_timing,
        skeleton_timing=skeleton_timing,
    )


def accuracy_metric(report: AccuracyReport, label: str) -> AccuracyClassStat:
    if label == report.overall.label:
        return report.overall
    for item in report.classes:
        if item.label == label:
            return item
    raise KeyError(label)


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    temporary.replace(path)
    return path


def write_retrieval_reports(
    report: RetrievalReport, output_dir: str | Path
) -> dict[str, Path]:
    """Write JSON and per-class CSV summaries for the figure/paper tables."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    accuracy_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    for database, accuracy, timing in (
        ("raw", report.raw_accuracy, report.raw_timing),
        ("skeleton", report.skeleton_accuracy, report.skeleton_timing),
    ):
        for item in [accuracy.overall, *accuracy.classes]:
            accuracy_rows.append(
                {
                    "database": database,
                    "class": item.label,
                    "total": item.total,
                    "correct": item.correct,
                    "accuracy": "" if item.accuracy is None else f"{item.accuracy:.12f}",
                }
            )
        for item in [timing.overall, *timing.classes]:
            timing_rows.append(
                {
                    "database": database,
                    "class": item.label,
                    "n": item.total,
                    "mean_s": "" if item.mean_s is None else f"{item.mean_s:.12f}",
                    "median_s": "" if item.median_s is None else f"{item.median_s:.12f}",
                    "min_s": "" if item.min_s is None else f"{item.min_s:.12f}",
                    "max_s": "" if item.max_s is None else f"{item.max_s:.12f}",
                    "stdev_s": "" if item.stdev_s is None else f"{item.stdev_s:.12f}",
                }
            )
    accuracy_csv = _write_csv(
        output / "retrieval_accuracy_by_class.csv",
        ["database", "class", "total", "correct", "accuracy"],
        accuracy_rows,
    )
    timing_csv = _write_csv(
        output / "retrieval_timing_by_class.csv",
        ["database", "class", "n", "mean_s", "median_s", "min_s", "max_s", "stdev_s"],
        timing_rows,
    )
    summary = report.to_dict()
    summary["outputs"] = {
        "accuracy_csv": str(accuracy_csv),
        "timing_csv": str(timing_csv),
    }
    summary_path = output / "retrieval_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "summary_json": summary_path,
        "accuracy_csv": accuracy_csv,
        "timing_csv": timing_csv,
    }


def check_acceptance(
    report: RetrievalReport, acceptance: AcceptanceConfig
) -> dict[str, Any]:
    """Compare measured overall values with the manuscript's reported values."""

    measured = {
        "raw_mean_s": report.raw_mean_s,
        "skeleton_mean_s": report.skeleton_mean_s,
        "raw_accuracy": report.raw_accuracy_value,
        "skeleton_accuracy": report.skeleton_accuracy_value,
    }
    expected = {
        "raw_mean_s": acceptance.raw_mean_s,
        "skeleton_mean_s": acceptance.skeleton_mean_s,
        "raw_accuracy": acceptance.raw_accuracy,
        "skeleton_accuracy": acceptance.skeleton_accuracy,
    }
    tolerances = {
        "raw_mean_s": acceptance.tolerance_s,
        "skeleton_mean_s": acceptance.tolerance_s,
        "raw_accuracy": acceptance.tolerance_accuracy,
        "skeleton_accuracy": acceptance.tolerance_accuracy,
    }
    checks: dict[str, dict[str, Any]] = {}
    for key, expected_value in expected.items():
        actual = measured[key]
        if expected_value is None:
            checks[key] = {
                "expected": None,
                "measured": actual,
                "passed": True,
                "skipped": True,
            }
            continue
        difference = None if actual is None else actual - expected_value
        checks[key] = {
            "expected": expected_value,
            "measured": actual,
            "difference": difference,
            "tolerance": tolerances[key],
            "passed": actual is not None and abs(difference) <= tolerances[key],
        }
    return {
        "passed": all(item["passed"] for item in checks.values()),
        "checks": checks,
    }


def plot_retrieval_figure(
    report: RetrievalReport,
    path: str | Path,
    *,
    figure: FigureConfig,
    classes: Sequence[str] | None = None,
    banner: str | None = None,
) -> Path:
    """Render the reference-style two-panel time/accuracy bar figure.

    ``banner`` adds a prominent figure-level notice; it is used for synthetic
    archived smoke-test fixtures so their provenance is visible in the image.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if classes is None:
        classes = tuple(item.label for item in report.raw_accuracy.classes)
    labels = [figure.overall_label, *classes]
    x = np.arange(len(labels))
    width = 0.38

    raw_time = [report.raw_timing.overall.mean_s]
    skeleton_time = [report.skeleton_timing.overall.mean_s]
    raw_acc = [report.raw_accuracy.overall.accuracy]
    skeleton_acc = [report.skeleton_accuracy.overall.accuracy]
    raw_time_by_class = {item.label: item.mean_s for item in report.raw_timing.classes}
    skeleton_time_by_class = {
        item.label: item.mean_s for item in report.skeleton_timing.classes
    }
    raw_acc_by_class = {item.label: item.accuracy for item in report.raw_accuracy.classes}
    skeleton_acc_by_class = {
        item.label: item.accuracy for item in report.skeleton_accuracy.classes
    }
    raw_time.extend(raw_time_by_class.get(label) for label in classes)
    skeleton_time.extend(skeleton_time_by_class.get(label) for label in classes)
    raw_acc.extend(raw_acc_by_class.get(label) for label in classes)
    skeleton_acc.extend(skeleton_acc_by_class.get(label) for label in classes)

    figure_obj, axes = plt.subplots(1, 2, figsize=(figure.width, figure.height))
    time_axis, accuracy_axis = axes
    time_bars = time_axis.bar(
        x - width / 2,
        [value if value is not None and value > 0 else np.nan for value in raw_time],
        width,
        label=figure.raw_label,
        color=figure.raw_color,
    )
    skeleton_time_bars = time_axis.bar(
        x + width / 2,
        [
            value if value is not None and value > 0 else np.nan
            for value in skeleton_time
        ],
        width,
        label=figure.skeleton_label,
        color=figure.skeleton_color,
    )
    time_axis.set_yscale("log")
    time_axis.set_ylabel(figure.time_ylabel, fontsize=11)
    time_axis.set_ylim(*figure.time_ylim)
    time_axis.grid(alpha=0.3, axis="y")
    time_axis.legend(loc="upper right", fontsize=9, frameon=False)

    accuracy_bars = accuracy_axis.bar(
        x - width / 2,
        [value if value is not None else np.nan for value in raw_acc],
        width,
        label=figure.raw_label,
        color=figure.raw_color,
    )
    skeleton_accuracy_bars = accuracy_axis.bar(
        x + width / 2,
        [value if value is not None else np.nan for value in skeleton_acc],
        width,
        label=figure.skeleton_label,
        color=figure.skeleton_color,
    )
    accuracy_axis.set_ylabel(figure.accuracy_ylabel, fontsize=11)
    accuracy_axis.set_ylim(*figure.accuracy_ylim)
    accuracy_axis.grid(alpha=0.3, axis="y")
    accuracy_axis.legend(loc="upper right", fontsize=9, frameon=False)

    for axis in axes:
        axis.set_xticks(x)
        axis.set_xticklabels(labels, fontsize=9)
        axis.tick_params(axis="y", labelsize=9)

    def annotate(axis: Any, bars: Any, values: Sequence[float | None], offset: float) -> None:
        for bar, value in zip(bars, values):
            if value is None or not math.isfinite(value):
                continue
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + offset,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    annotate(time_axis, time_bars, raw_time, 0.08)
    annotate(time_axis, skeleton_time_bars, skeleton_time, 0.08)
    annotate(accuracy_axis, accuracy_bars, raw_acc, 0.015)
    annotate(accuracy_axis, skeleton_accuracy_bars, skeleton_acc, 0.015)

    top = 0.95
    if banner:
        figure_obj.suptitle(
            banner,
            x=0.5,
            y=0.995,
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            color="#B22222",
            linespacing=1.35,
            bbox={
                "facecolor": "#FFF7D6",
                "edgecolor": "#B22222",
                "boxstyle": "round,pad=0.35",
            },
        )
        top = 0.83

    figure_obj.subplots_adjust(
        left=0.07, right=0.98, top=top, bottom=0.25, wspace=0.25
    )
    figure_obj.savefig(
        output,
        dpi=figure.dpi,
        transparent=figure.transparent,
        bbox_inches="tight",
    )
    plt.close(figure_obj)
    return output
