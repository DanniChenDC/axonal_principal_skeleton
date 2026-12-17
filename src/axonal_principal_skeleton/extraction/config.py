"""Configuration for principal-skeleton extraction (Algorithm 1).

The three thresholds are the parameters used by the manuscript:

* ``tau_factor``: baseline-subtracted KDE cutoff, ``tau = tau_factor * max(rho_tilde)``;
* ``relative_length``: a candidate subtree path is retained when
  ``L_i >= relative_length * max_j(L_j)``;
* ``subtree_fraction``: subtree candidates are considered only when
  ``max_i(L_i) >= subtree_fraction * Length(P)``.

All values live in one YAML file so extraction, tests, and the batch script
can be checked against the same settings.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "CONFIG_KEYS",
    "ConfigError",
    "DEFAULT_CONFIG_PATH",
    "ExtractionConfig",
    "load_extraction_config",
]

DEFAULT_TAU_FACTOR = 0.8
DEFAULT_RELATIVE_LENGTH = 0.5
DEFAULT_SUBTREE_FRACTION = 0.1
DEFAULT_PRIMARY_FALLBACK_FRACTION = 0.5
DEFAULT_SKELETON_TYPE = 6
DEFAULT_COORDINATE_PRECISION = 6

# ``parents[3]`` resolves from this module to the repository root in a source
# checkout, where the central YAML file lives.
DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "extraction.yaml"
)

CONFIG_KEYS = frozenset(
    {
        "tau_factor",
        "relative_length",
        "subtree_fraction",
        "primary_fallback_fraction",
        "terminal_density_guard",
        "include_terminal_subtrees",
        "skeleton_type",
        "coordinate_precision",
    }
)


class ConfigError(ValueError):
    """Raised for a missing, malformed, or inconsistent extraction config."""


def _as_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or value is None:
        raise ConfigError(f"{name} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ConfigError(f"{name} must be finite, got {value!r}")
    return number


def _as_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or value is None:
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, int):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be an integer, got {value!r}") from exc
    if not math.isfinite(number) or not number.is_integer():
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    return int(number)


@dataclass(frozen=True)
class ExtractionConfig:
    """Validated settings for Algorithm 1."""

    tau_factor: float = DEFAULT_TAU_FACTOR
    relative_length: float = DEFAULT_RELATIVE_LENGTH
    subtree_fraction: float = DEFAULT_SUBTREE_FRACTION
    primary_fallback_fraction: float = DEFAULT_PRIMARY_FALLBACK_FRACTION
    terminal_density_guard: bool = True
    include_terminal_subtrees: bool = False
    skeleton_type: int = DEFAULT_SKELETON_TYPE
    coordinate_precision: int = DEFAULT_COORDINATE_PRECISION

    def __post_init__(self) -> None:
        tau_factor = _as_float("tau_factor", self.tau_factor)
        if not 0.0 < tau_factor <= 1.0:
            raise ConfigError("tau_factor must satisfy 0 < tau_factor <= 1")

        relative_length = _as_float("relative_length", self.relative_length)
        if not 0.0 <= relative_length <= 1.0:
            raise ConfigError("relative_length must satisfy 0 <= relative_length <= 1")

        subtree_fraction = _as_float("subtree_fraction", self.subtree_fraction)
        if not 0.0 <= subtree_fraction <= 1.0:
            raise ConfigError(
                "subtree_fraction must satisfy 0 <= subtree_fraction <= 1"
            )

        primary_fallback_fraction = _as_float(
            "primary_fallback_fraction", self.primary_fallback_fraction
        )
        if not 0.0 <= primary_fallback_fraction <= 1.0:
            raise ConfigError(
                "primary_fallback_fraction must satisfy 0 <= value <= 1"
            )

        if not isinstance(self.terminal_density_guard, bool):
            raise ConfigError(
                "terminal_density_guard must be true or false, got "
                f"{self.terminal_density_guard!r}"
            )

        if not isinstance(self.include_terminal_subtrees, bool):
            raise ConfigError(
                "include_terminal_subtrees must be true or false, got "
                f"{self.include_terminal_subtrees!r}"
            )

        skeleton_type = _as_int("skeleton_type", self.skeleton_type)
        if not 0 <= skeleton_type <= 255:
            raise ConfigError("skeleton_type must be an integer in [0, 255]")

        precision = _as_int("coordinate_precision", self.coordinate_precision)
        if not 0 <= precision <= 12:
            raise ConfigError("coordinate_precision must be an integer in [0, 12]")

        object.__setattr__(self, "tau_factor", tau_factor)
        object.__setattr__(self, "relative_length", relative_length)
        object.__setattr__(self, "subtree_fraction", subtree_fraction)
        object.__setattr__(
            self, "primary_fallback_fraction", primary_fallback_fraction
        )
        object.__setattr__(self, "skeleton_type", skeleton_type)
        object.__setattr__(self, "coordinate_precision", precision)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "ExtractionConfig":
        """Build a config from a YAML-like mapping, rejecting unknown keys."""
        if values is None:
            return cls()
        if not isinstance(values, Mapping):
            raise ConfigError(
                f"extraction configuration must be a mapping, got {type(values).__name__}"
            )
        unknown = sorted(set(values).difference(CONFIG_KEYS))
        if unknown:
            raise ConfigError(
                "unknown extraction configuration key(s): " + ", ".join(unknown)
            )
        return cls(**{key: value for key, value in values.items() if value is not None})

    def replace(self, **changes: Any) -> "ExtractionConfig":
        """Return a validated copy with selected fields changed."""
        unknown = sorted(set(changes).difference(CONFIG_KEYS))
        if unknown:
            raise ConfigError(
                "unknown extraction configuration key(s): " + ", ".join(unknown)
            )
        merged = asdict(self)
        merged.update({key: value for key, value in changes.items() if value is not None})
        return ExtractionConfig(**merged)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-friendly dictionary."""
        return asdict(self)


def load_extraction_config(
    path: str | Path | None = None,
) -> ExtractionConfig:
    """Read settings from a YAML file.

    An empty file is treated as "use defaults".  Unknown keys and invalid
    values raise :class:`ConfigError` instead of silently changing behaviour.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise ConfigError(
            "PyYAML is required to read extraction.yaml; install PyYAML>=6"
        ) from exc

    if not config_path.is_file():
        raise ConfigError(f"extraction configuration not found: {config_path}")
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read extraction configuration {config_path}: {exc}") from exc
    try:
        payload = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in extraction configuration {config_path}: {exc}") from exc
    return ExtractionConfig.from_mapping(payload)
