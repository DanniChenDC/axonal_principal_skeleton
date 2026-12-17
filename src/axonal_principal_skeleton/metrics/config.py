"""Configuration and shared definitions for PSValidity evaluation.

The metric formulas themselves are fixed by the manuscript; this file
centralizes the input/output conventions needed to reproduce Tables 2 and 3:
which SWC types identify the principal skeleton and axon, the major-region
order, display names for the comparison methods, and the standard-deviation
convention used for the tabulated ``mean ± SD`` values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "DEFAULT_METHOD_LABELS",
    "DEFAULT_REGIONS",
    "METRICS_CONFIG_KEYS",
    "MetricsConfig",
    "MetricsConfigError",
    "load_metrics_config",
]

DEFAULT_REGIONS = (
    "Isocortex",
    "OLF",
    "HPF",
    "CTXsp",
    "CNU",
    "HY",
    "HB",
    "TH",
)

DEFAULT_METHOD_LABELS = (
    ("OUR2_method", "Our method"),
    ("Gao2_method", "Gao's method"),
    ("Liu_method", "Liu's method"),
    ("Markram_method", "Petkantchin's method"),
)

METRICS_CONFIG_KEYS = frozenset(
    {
        "skeleton_type",
        "axon_type",
        "default_method",
        "std_ddof",
        "all_regions_label",
        "regions",
        "method_labels",
    }
)

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "metrics.yaml"
)


class MetricsConfigError(ValueError):
    """Raised for an invalid evaluation-metrics configuration."""


def _as_int(name: str, value: Any, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or value is None:
        raise MetricsConfigError(
            f"{name} must be an integer in [{minimum}, {maximum}], got {value!r}"
        )
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise MetricsConfigError(
            f"{name} must be an integer in [{minimum}, {maximum}], got {value!r}"
        ) from exc
    if not math.isfinite(number) or not number.is_integer():
        raise MetricsConfigError(
            f"{name} must be an integer in [{minimum}, {maximum}], got {value!r}"
        )
    integer = int(number)
    if not minimum <= integer <= maximum:
        raise MetricsConfigError(
            f"{name} must be an integer in [{minimum}, {maximum}], got {value!r}"
        )
    return integer


@dataclass(frozen=True)
class MetricsConfig:
    """Validated conventions for metric aggregation and table generation."""

    skeleton_type: int = 6
    axon_type: int = 2
    default_method: str = "OUR2_method"
    std_ddof: int = 1
    all_regions_label: str = "All regions"
    regions: tuple[str, ...] = DEFAULT_REGIONS
    method_labels: tuple[tuple[str, str], ...] = DEFAULT_METHOD_LABELS

    def __post_init__(self) -> None:
        skeleton_type = _as_int(
            "skeleton_type", self.skeleton_type, minimum=0, maximum=255
        )
        axon_type = _as_int("axon_type", self.axon_type, minimum=0, maximum=255)
        std_ddof = _as_int("std_ddof", self.std_ddof, minimum=0, maximum=1)

        default_method = str(self.default_method).strip()
        if not default_method:
            raise MetricsConfigError("default_method must be non-empty")
        all_regions_label = str(self.all_regions_label).strip()
        if not all_regions_label:
            raise MetricsConfigError("all_regions_label must be non-empty")

        if isinstance(self.regions, (str, bytes)):
            raise MetricsConfigError("regions must be a sequence of region names")
        regions = tuple(str(region).strip() for region in self.regions)
        if not regions or any(not region for region in regions):
            raise MetricsConfigError("regions must contain non-empty region names")
        if len(set(regions)) != len(regions):
            raise MetricsConfigError("regions must not contain duplicates")

        labels = tuple(
            (str(method).strip(), str(label).strip())
            for method, label in self.method_labels
        )
        if any(not method or not label for method, label in labels):
            raise MetricsConfigError("method_labels keys and labels must be non-empty")
        if len({method for method, _ in labels}) != len(labels):
            raise MetricsConfigError("method_labels contains duplicate method keys")
        if len({label for _, label in labels}) != len(labels):
            raise MetricsConfigError("method_labels contains duplicate display labels")
        if all_regions_label in regions:
            raise MetricsConfigError(
                "all_regions_label must not duplicate one of the region names"
            )

        object.__setattr__(self, "skeleton_type", skeleton_type)
        object.__setattr__(self, "axon_type", axon_type)
        object.__setattr__(self, "default_method", default_method)
        object.__setattr__(self, "std_ddof", std_ddof)
        object.__setattr__(self, "all_regions_label", all_regions_label)
        object.__setattr__(self, "regions", regions)
        object.__setattr__(self, "method_labels", labels)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "MetricsConfig":
        """Build a config from a YAML-like mapping, rejecting unknown keys."""
        if values is None:
            return cls()
        if not isinstance(values, Mapping):
            raise MetricsConfigError(
                "metrics configuration must be a mapping, "
                f"got {type(values).__name__}"
            )
        unknown = sorted(set(values).difference(METRICS_CONFIG_KEYS))
        if unknown:
            raise MetricsConfigError(
                "unknown metrics configuration key(s): " + ", ".join(unknown)
            )

        prepared = {key: value for key, value in values.items() if value is not None}
        if "regions" in prepared:
            if isinstance(prepared["regions"], (str, bytes)):
                raise MetricsConfigError("regions must be a sequence of region names")
            prepared["regions"] = tuple(prepared["regions"])
        if "method_labels" in prepared:
            labels = prepared["method_labels"]
            if not isinstance(labels, Mapping):
                raise MetricsConfigError("method_labels must be a mapping")
            prepared["method_labels"] = tuple(
                (method, label) for method, label in labels.items()
            )
        return cls(**prepared)

    @property
    def method_label_map(self) -> dict[str, str]:
        """Mapping from method key to table display label."""
        return dict(self.method_labels)

    def method_label(self, method: str) -> str:
        """Return the configured display label, falling back to the key."""
        return self.method_label_map.get(method, method)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-friendly dictionary."""
        return {
            "skeleton_type": self.skeleton_type,
            "axon_type": self.axon_type,
            "default_method": self.default_method,
            "std_ddof": self.std_ddof,
            "all_regions_label": self.all_regions_label,
            "regions": list(self.regions),
            "method_labels": self.method_label_map,
        }


def load_metrics_config(path: str | Path | None = None) -> MetricsConfig:
    """Read metrics settings from YAML; an empty file means defaults."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise MetricsConfigError(
            "PyYAML is required to read metrics.yaml; install PyYAML>=6"
        ) from exc

    if not config_path.is_file():
        raise MetricsConfigError(f"metrics configuration not found: {config_path}")
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise MetricsConfigError(
            f"cannot read metrics configuration {config_path}: {exc}"
        ) from exc
    try:
        payload = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise MetricsConfigError(
            f"invalid YAML in metrics configuration {config_path}: {exc}"
        ) from exc
    return MetricsConfig.from_mapping(payload)
