"""Regional aggregation and table formatting for Tables 2 and 3."""

from __future__ import annotations

import math
from typing import Any, Sequence

import pandas as pd

from .config import MetricsConfig

__all__ = [
    "aggregate_by_region",
    "format_retained_table",
    "format_validity_table",
    "order_methods",
]


def order_methods(
    present_methods: Sequence[str],
    config: MetricsConfig,
    methods: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Order methods by the configured Table 2 order, then unknown names."""
    present = set(present_methods)
    allowed = present if methods is None else present.intersection(methods)
    known = [
        method
        for method, _ in config.method_labels
        if method in allowed
    ]
    unknown = sorted(allowed.difference(known))
    return tuple(known + unknown)


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _group_stats(series: pd.Series, ddof: int) -> tuple[int, float, float]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    count = int(values.size)
    if count == 0:
        return 0, float("nan"), float("nan")
    mean = float(values.mean())
    std = float(values.std(ddof=ddof)) if count > ddof else float("nan")
    return count, mean, std


def aggregate_by_region(
    frame: pd.DataFrame,
    value_columns: Sequence[str],
    *,
    config: MetricsConfig,
    methods: Sequence[str],
    include_all_regions: bool,
    ddof: int | None = None,
) -> pd.DataFrame:
    """Aggregate one or more metrics by method and major brain region.

    Rows whose region is not in ``config.regions`` are excluded.  Statistics
    are computed per value column over non-missing values, so an undefined
    bifurcation ratio does not discard the other two retained ratios for that
    axon.  ``n_records`` counts all rows in the group; per-value counts are
    reported as ``n_<value>``.
    """
    if "method" not in frame.columns or "region" not in frame.columns:
        raise ValueError("frame must contain 'method' and 'region' columns")
    for column in value_columns:
        if column not in frame.columns:
            raise ValueError(f"frame is missing value column {column!r}")

    statistics_ddof = config.std_ddof if ddof is None else int(ddof)
    if statistics_ddof not in (0, 1):
        raise ValueError("ddof must be 0 or 1")

    region_order = list(config.regions)
    region_set = set(region_order)
    method_order = list(methods)
    filtered = frame[
        frame["method"].isin(method_order) & frame["region"].isin(region_set)
    ]

    rows: list[dict[str, Any]] = []
    for method in method_order:
        method_frame = filtered[filtered["method"] == method]
        for region in region_order:
            group = method_frame[method_frame["region"] == region]
            row: dict[str, Any] = {
                "method": method,
                "region": region,
                "n_records": int(len(group)),
            }
            for column in value_columns:
                count, mean, std = _group_stats(group[column], statistics_ddof)
                row[f"n_{column}"] = count
                row[f"mean_{column}"] = mean
                row[f"std_{column}"] = std
            rows.append(row)

        if include_all_regions:
            group = method_frame
            row = {
                "method": method,
                "region": config.all_regions_label,
                "n_records": int(len(group)),
            }
            for column in value_columns:
                count, mean, std = _group_stats(group[column], statistics_ddof)
                row[f"n_{column}"] = count
                row[f"mean_{column}"] = mean
                row[f"std_{column}"] = std
            rows.append(row)

    return pd.DataFrame(rows)


def format_validity_table(
    summary: pd.DataFrame,
    *,
    config: MetricsConfig,
    methods: Sequence[str],
    include_all_regions: bool,
) -> pd.DataFrame:
    """Pivot a Table-2-style summary into ``Region`` x method columns.

    Cells are formatted as ``mean ± SD`` with the manuscript's four-decimal
    presentation.  The function does not change the underlying numeric data,
    which remain available in the regional summary CSV.
    """
    method_order = list(methods)
    region_order = list(config.regions)
    if include_all_regions:
        region_order.append(config.all_regions_label)

    indexed = {
        (str(row.method), str(row.region)): row
        for row in summary.itertuples(index=False)
    }
    table_rows: list[dict[str, str]] = []
    for region in region_order:
        table_row = {"Region": region}
        for method in method_order:
            row = indexed.get((method, region))
            if row is None:
                table_row[config.method_label(method)] = ""
                continue
            n_value = int(getattr(row, "n_ps_validity", 0))
            mean = float(getattr(row, "mean_ps_validity", float("nan")))
            std = float(getattr(row, "std_ps_validity", float("nan")))
            if n_value == 0 or not _finite(mean):
                table_row[config.method_label(method)] = ""
                continue
            if _finite(std):
                table_row[config.method_label(method)] = f"{mean:.4f} ± {std:.4f}"
            else:
                # One observation has no sample SD; display the estimable mean.
                table_row[config.method_label(method)] = f"{mean:.4f}"
        table_rows.append(table_row)
    return pd.DataFrame(table_rows)


def format_retained_table(
    summary: pd.DataFrame,
    *,
    method: str,
    config: MetricsConfig,
) -> pd.DataFrame:
    """Format one method's retained ratios as Table 3 percentages."""
    method_frame = summary[summary["method"] == method]
    indexed = {str(row.region): row for row in method_frame.itertuples(index=False)}
    columns = [
        "Region",
        "R(Path length)",
        "R(Bifurcations)",
        "R(Volume)",
    ]
    value_columns = {
        "R(Path length)": "mean_path_length",
        "R(Bifurcations)": "mean_bifurcations",
        "R(Volume)": "mean_volume",
    }
    table_rows: list[dict[str, str]] = []
    for region in config.regions:
        row = indexed.get(region)
        table_row = {"Region": region}
        for label, column in value_columns.items():
            if row is None:
                table_row[label] = ""
                continue
            mean = float(getattr(row, column, float("nan")))
            table_row[label] = f"{mean * 100.0:.2f}%" if _finite(mean) else ""
        table_rows.append(table_row)
    return pd.DataFrame(table_rows, columns=columns)
