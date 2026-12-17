"""Configuration for manuscript visualization (step 5).

The visualization scripts share one YAML file so that canvas settings, colors,
hemisphere handling, common-pathway voxelization, and bifurcation KDE settings
are deterministic and documented in one place.  As in the extraction and
metrics packages, unknown keys and out-of-range values are rejected instead of
being silently ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = [
    "BifurcationConfig",
    "ColorsConfig",
    "CommonPathwayConfig",
    "CompareConfig",
    "DEFAULT_CONFIG_PATH",
    "PcSkeletorConfig",
    "ThreeViewConfig",
    "VISUALIZATION_CONFIG_KEYS",
    "VisualizationConfig",
    "VisualizationConfigError",
    "load_visualization_config",
]

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "visualization.yaml"
)

VISUALIZATION_CONFIG_KEYS = frozenset(
    {
        "skeleton_type",
        "axon_type",
        "dpi",
        "format",
        "transparent",
        "background",
        "colors",
        "compare",
        "three_view",
        "common_pathway",
        "bifurcation",
    }
)

_ALLOWED_FORMATS = frozenset({"png", "pdf", "svg", "tif", "tiff", "jpg", "jpeg"})
_ALLOWED_PLANES = frozenset({"xy", "xz", "yz"})


class VisualizationConfigError(ValueError):
    """Raised for a missing, malformed, or inconsistent visualization config."""


def _as_mapping(name: str, value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise VisualizationConfigError(
            f"{name} must be a mapping, got {type(value).__name__}"
        )
    return value


def _reject_unknown(name: str, values: Mapping[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(set(values).difference(allowed))
    if unknown:
        raise VisualizationConfigError(
            f"unknown {name} configuration key(s): " + ", ".join(unknown)
        )


def _as_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise VisualizationConfigError(
            f"{name} must be true or false, got {value!r}"
        )
    return value


def _as_int(name: str, value: Any, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or value is None:
        raise VisualizationConfigError(
            f"{name} must be an integer in [{minimum}, {maximum}], got {value!r}"
        )
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise VisualizationConfigError(
            f"{name} must be an integer in [{minimum}, {maximum}], got {value!r}"
        ) from exc
    if not math.isfinite(number) or not number.is_integer():
        raise VisualizationConfigError(
            f"{name} must be an integer in [{minimum}, {maximum}], got {value!r}"
        )
    integer = int(number)
    if not minimum <= integer <= maximum:
        raise VisualizationConfigError(
            f"{name} must be an integer in [{minimum}, {maximum}], got {value!r}"
        )
    return integer


def _as_float(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_inclusive: bool = True,
    maximum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or value is None:
        raise VisualizationConfigError(f"{name} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise VisualizationConfigError(
            f"{name} must be a finite number, got {value!r}"
        ) from exc
    if not math.isfinite(number):
        raise VisualizationConfigError(f"{name} must be finite, got {value!r}")
    if minimum is not None:
        if number < minimum or (number == minimum and not minimum_inclusive):
            comparison = ">" if not minimum_inclusive else ">="
            raise VisualizationConfigError(
                f"{name} must be {comparison} {minimum:g}, got {value!r}"
            )
    if maximum is not None:
        if number > maximum or (number == maximum and not maximum_inclusive):
            comparison = "<" if not maximum_inclusive else "<="
            raise VisualizationConfigError(
                f"{name} must be {comparison} {maximum:g}, got {value!r}"
            )
    return number


def _as_color(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise VisualizationConfigError(f"{name} must be a non-empty color string")
    color = value.strip()
    try:
        from matplotlib.colors import is_color_like
    except ImportError as exc:  # pragma: no cover - matplotlib is a dependency
        raise VisualizationConfigError(
            "matplotlib is required to validate visualization colors"
        ) from exc
    if not is_color_like(color):
        raise VisualizationConfigError(f"{name} is not a valid matplotlib color: {value!r}")
    return color


def _as_planes(value: Any) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise VisualizationConfigError(
            "three_view.planes must be a sequence of plane names"
        )
    if not isinstance(value, Sequence):
        raise VisualizationConfigError(
            "three_view.planes must be a sequence of plane names"
        )
    planes = tuple(str(plane).strip().lower() for plane in value)
    if not planes:
        raise VisualizationConfigError("three_view.planes must not be empty")
    invalid = [plane for plane in planes if plane not in _ALLOWED_PLANES]
    if invalid:
        raise VisualizationConfigError(
            "unsupported projection plane(s): "
            + ", ".join(sorted(set(invalid)))
            + "; expected xy, xz, or yz"
        )
    if len(set(planes)) != len(planes):
        raise VisualizationConfigError("three_view.planes must not contain duplicates")
    return planes


@dataclass(frozen=True)
class ColorsConfig:
    """Colors shared by the visualization figures."""

    axon: str = "#427AB2"
    skeleton: str = "#E53528"
    soma: str = "#000000"
    method: str = "#21918c"
    low_density: str = "#bfbfbf"

    def to_dict(self) -> dict[str, str]:
        return {
            "axon": self.axon,
            "skeleton": self.skeleton,
            "soma": self.soma,
            "method": self.method,
            "low_density": self.low_density,
        }

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "ColorsConfig":
        if values is None:
            return cls()
        values = _as_mapping("colors", values)
        _reject_unknown("colors", values, frozenset(cls.__dataclass_fields__))
        data = dict(values)
        for key in tuple(data):
            data[key] = _as_color(f"colors.{key}", data[key])
        return cls(**data)


@dataclass(frozen=True)
class CompareConfig:
    """Settings for the axon-versus-skeleton comparison gallery."""

    max_examples: int = 6
    ncols: int = 3
    view_elevation: float = 24.0
    view_azimuth: float = -58.0
    show_metrics: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_examples": self.max_examples,
            "ncols": self.ncols,
            "view_elevation": self.view_elevation,
            "view_azimuth": self.view_azimuth,
            "show_metrics": self.show_metrics,
        }

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "CompareConfig":
        if values is None:
            return cls()
        values = _as_mapping("compare", values)
        _reject_unknown("compare", values, frozenset(cls.__dataclass_fields__))
        data = dict(values)
        if "max_examples" in data:
            data["max_examples"] = _as_int(
                "compare.max_examples", data["max_examples"], minimum=1, maximum=100
            )
        if "ncols" in data:
            data["ncols"] = _as_int(
                "compare.ncols", data["ncols"], minimum=1, maximum=10
            )
        if "view_elevation" in data:
            data["view_elevation"] = _as_float(
                "compare.view_elevation",
                data["view_elevation"],
                minimum=-90.0,
                maximum=90.0,
            )
        if "view_azimuth" in data:
            data["view_azimuth"] = _as_float(
                "compare.view_azimuth",
                data["view_azimuth"],
                minimum=-360.0,
                maximum=360.0,
            )
        if "show_metrics" in data:
            data["show_metrics"] = _as_bool(
                "compare.show_metrics", data["show_metrics"]
            )
        return cls(**data)


@dataclass(frozen=True)
class ThreeViewConfig:
    """Settings for the XY/XZ/YZ planar projections."""

    max_examples: int = 3
    planes: tuple[str, ...] = ("xy", "xz", "yz")
    axon_alpha: float = 0.45
    skeleton_alpha: float = 1.0
    axon_linewidth: float = 1.2
    skeleton_linewidth: float = 2.6
    combined: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_examples": self.max_examples,
            "planes": list(self.planes),
            "axon_alpha": self.axon_alpha,
            "skeleton_alpha": self.skeleton_alpha,
            "axon_linewidth": self.axon_linewidth,
            "skeleton_linewidth": self.skeleton_linewidth,
            "combined": self.combined,
        }

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "ThreeViewConfig":
        if values is None:
            return cls()
        values = _as_mapping("three_view", values)
        _reject_unknown("three_view", values, frozenset(cls.__dataclass_fields__))
        data = dict(values)
        if "max_examples" in data:
            data["max_examples"] = _as_int(
                "three_view.max_examples",
                data["max_examples"],
                minimum=1,
                maximum=100,
            )
        if "planes" in data:
            data["planes"] = _as_planes(data["planes"])
        if "axon_alpha" in data:
            data["axon_alpha"] = _as_float(
                "three_view.axon_alpha",
                data["axon_alpha"],
                minimum=0.0,
                maximum=1.0,
            )
        if "skeleton_alpha" in data:
            data["skeleton_alpha"] = _as_float(
                "three_view.skeleton_alpha",
                data["skeleton_alpha"],
                minimum=0.0,
                maximum=1.0,
            )
        if "axon_linewidth" in data:
            data["axon_linewidth"] = _as_float(
                "three_view.axon_linewidth",
                data["axon_linewidth"],
                minimum=0.05,
                maximum=20.0,
            )
        if "skeleton_linewidth" in data:
            data["skeleton_linewidth"] = _as_float(
                "three_view.skeleton_linewidth",
                data["skeleton_linewidth"],
                minimum=0.05,
                maximum=20.0,
            )
        if "combined" in data:
            data["combined"] = _as_bool("three_view.combined", data["combined"])
        if data.get("skeleton_linewidth", cls.skeleton_linewidth) < data.get(
            "axon_linewidth", cls.axon_linewidth
        ):
            raise VisualizationConfigError(
                "three_view.skeleton_linewidth must be >= three_view.axon_linewidth"
            )
        return cls(**data)


@dataclass(frozen=True)
class PcSkeletorConfig:
    """Optional PC-Skeletor Laplacian-based contraction settings."""

    down_sample: float = 0.008
    allow_fallback: bool = True
    fallback_k_neighbors: int = 8

    def to_dict(self) -> dict[str, Any]:
        return {
            "down_sample": self.down_sample,
            "allow_fallback": self.allow_fallback,
            "fallback_k_neighbors": self.fallback_k_neighbors,
        }

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "PcSkeletorConfig":
        if values is None:
            return cls()
        values = _as_mapping("common_pathway.pc_skeletor", values)
        _reject_unknown(
            "common_pathway.pc_skeletor",
            values,
            frozenset(cls.__dataclass_fields__),
        )
        data = dict(values)
        if "down_sample" in data:
            data["down_sample"] = _as_float(
                "common_pathway.pc_skeletor.down_sample",
                data["down_sample"],
                minimum=0.0,
                maximum=1e6,
                minimum_inclusive=False,
            )
        if "allow_fallback" in data:
            data["allow_fallback"] = _as_bool(
                "common_pathway.pc_skeletor.allow_fallback",
                data["allow_fallback"],
            )
        if "fallback_k_neighbors" in data:
            data["fallback_k_neighbors"] = _as_int(
                "common_pathway.pc_skeletor.fallback_k_neighbors",
                data["fallback_k_neighbors"],
                minimum=1,
                maximum=128,
            )
        return cls(**data)


@dataclass(frozen=True)
class CommonPathwayConfig:
    """Settings for population-level common-pathway analysis."""

    voxel_size_um: float = 30.0
    density_fraction: float = 0.15
    max_points: int = 1_000_000
    reflect_right_hemisphere: bool = True
    midline_z_um: float = 5700.0
    reflection_total_z_um: float = 11400.0
    pc_skeletor: PcSkeletorConfig = PcSkeletorConfig()

    def to_dict(self) -> dict[str, Any]:
        return {
            "voxel_size_um": self.voxel_size_um,
            "density_fraction": self.density_fraction,
            "max_points": self.max_points,
            "reflect_right_hemisphere": self.reflect_right_hemisphere,
            "midline_z_um": self.midline_z_um,
            "reflection_total_z_um": self.reflection_total_z_um,
            "pc_skeletor": self.pc_skeletor.to_dict(),
        }

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "CommonPathwayConfig":
        if values is None:
            return cls()
        values = _as_mapping("common_pathway", values)
        _reject_unknown(
            "common_pathway", values, frozenset(cls.__dataclass_fields__)
        )
        data = dict(values)
        if "voxel_size_um" in data:
            data["voxel_size_um"] = _as_float(
                "common_pathway.voxel_size_um",
                data["voxel_size_um"],
                minimum=0.0,
                minimum_inclusive=False,
            )
        if "density_fraction" in data:
            data["density_fraction"] = _as_float(
                "common_pathway.density_fraction",
                data["density_fraction"],
                minimum=0.0,
                maximum=1.0,
                minimum_inclusive=False,
            )
        if "max_points" in data:
            data["max_points"] = _as_int(
                "common_pathway.max_points",
                data["max_points"],
                minimum=1,
                maximum=50_000_000,
            )
        for key in ("reflect_right_hemisphere",):
            if key in data:
                data[key] = _as_bool(f"common_pathway.{key}", data[key])
        for key in ("midline_z_um", "reflection_total_z_um"):
            if key in data:
                data[key] = _as_float(
                    f"common_pathway.{key}", data[key], minimum=0.0
                )
        if "pc_skeletor" in data:
            data["pc_skeletor"] = PcSkeletorConfig.from_mapping(
                data["pc_skeletor"]
            )
        return cls(**data)


@dataclass(frozen=True)
class BifurcationConfig:
    """Settings for the population bifurcation-density figure."""

    top_fraction: float = 0.10
    max_points: int = 10_000
    reflect_right_hemisphere: bool = True
    midline_z_um: float = 5700.0
    reflection_total_z_um: float = 11400.0
    zoom_padding_fraction: float = 0.15
    kde_chunk_size: int = 512
    random_seed: int = 0
    bandwidth: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_fraction": self.top_fraction,
            "max_points": self.max_points,
            "reflect_right_hemisphere": self.reflect_right_hemisphere,
            "midline_z_um": self.midline_z_um,
            "reflection_total_z_um": self.reflection_total_z_um,
            "zoom_padding_fraction": self.zoom_padding_fraction,
            "kde_chunk_size": self.kde_chunk_size,
            "random_seed": self.random_seed,
            "bandwidth": self.bandwidth,
        }

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "BifurcationConfig":
        if values is None:
            return cls()
        values = _as_mapping("bifurcation", values)
        _reject_unknown("bifurcation", values, frozenset(cls.__dataclass_fields__))
        data = dict(values)
        if "top_fraction" in data:
            data["top_fraction"] = _as_float(
                "bifurcation.top_fraction",
                data["top_fraction"],
                minimum=0.0,
                maximum=1.0,
                minimum_inclusive=False,
            )
        if "max_points" in data:
            data["max_points"] = _as_int(
                "bifurcation.max_points",
                data["max_points"],
                minimum=3,
                maximum=5_000_000,
            )
        if "reflect_right_hemisphere" in data:
            data["reflect_right_hemisphere"] = _as_bool(
                "bifurcation.reflect_right_hemisphere",
                data["reflect_right_hemisphere"],
            )
        for key in ("midline_z_um", "reflection_total_z_um"):
            if key in data:
                data[key] = _as_float(
                    f"bifurcation.{key}", data[key], minimum=0.0
                )
        if "zoom_padding_fraction" in data:
            data["zoom_padding_fraction"] = _as_float(
                "bifurcation.zoom_padding_fraction",
                data["zoom_padding_fraction"],
                minimum=0.0,
                maximum=2.0,
            )
        if "kde_chunk_size" in data:
            data["kde_chunk_size"] = _as_int(
                "bifurcation.kde_chunk_size",
                data["kde_chunk_size"],
                minimum=16,
                maximum=100_000,
            )
        if "random_seed" in data:
            data["random_seed"] = _as_int(
                "bifurcation.random_seed",
                data["random_seed"],
                minimum=0,
                maximum=2**32 - 1,
            )
        if "bandwidth" in data:
            if data["bandwidth"] is None:
                pass
            else:
                data["bandwidth"] = _as_float(
                    "bifurcation.bandwidth",
                    data["bandwidth"],
                    minimum=0.0,
                    minimum_inclusive=False,
                )
        return cls(**data)


@dataclass(frozen=True)
class VisualizationConfig:
    """Validated settings shared by scripts 06-09."""

    skeleton_type: int = 6
    axon_type: int = 2
    dpi: int = 300
    format: str = "png"
    transparent: bool = True
    background: str = "#ffffff"
    colors: ColorsConfig = ColorsConfig()
    compare: CompareConfig = CompareConfig()
    three_view: ThreeViewConfig = ThreeViewConfig()
    common_pathway: CommonPathwayConfig = CommonPathwayConfig()
    bifurcation: BifurcationConfig = BifurcationConfig()

    def to_dict(self) -> dict[str, Any]:
        return {
            "skeleton_type": self.skeleton_type,
            "axon_type": self.axon_type,
            "dpi": self.dpi,
            "format": self.format,
            "transparent": self.transparent,
            "background": self.background,
            "colors": self.colors.to_dict(),
            "compare": self.compare.to_dict(),
            "three_view": self.three_view.to_dict(),
            "common_pathway": self.common_pathway.to_dict(),
            "bifurcation": self.bifurcation.to_dict(),
        }

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "VisualizationConfig":
        if values is None:
            return cls()
        values = _as_mapping("visualization", values)
        _reject_unknown("visualization", values, VISUALIZATION_CONFIG_KEYS)
        data = dict(values)
        if "skeleton_type" in data:
            data["skeleton_type"] = _as_int(
                "skeleton_type", data["skeleton_type"], minimum=0, maximum=255
            )
        if "axon_type" in data:
            data["axon_type"] = _as_int(
                "axon_type", data["axon_type"], minimum=0, maximum=255
            )
        if "dpi" in data:
            data["dpi"] = _as_int("dpi", data["dpi"], minimum=30, maximum=1200)
        if "format" in data:
            value = str(data["format"]).strip().lower().lstrip(".")
            if value not in _ALLOWED_FORMATS:
                raise VisualizationConfigError(
                    "format must be one of " + ", ".join(sorted(_ALLOWED_FORMATS))
                )
            data["format"] = value
        if "transparent" in data:
            data["transparent"] = _as_bool("transparent", data["transparent"])
        if "background" in data:
            data["background"] = _as_color("background", data["background"])
        for key, section in (
            ("colors", ColorsConfig),
            ("compare", CompareConfig),
            ("three_view", ThreeViewConfig),
            ("common_pathway", CommonPathwayConfig),
            ("bifurcation", BifurcationConfig),
        ):
            if key in data:
                data[key] = section.from_mapping(data[key])
        return cls(**data)


def load_visualization_config(
    path: str | Path | None = None,
) -> VisualizationConfig:
    """Read ``configs/visualization.yaml`` (or an explicit path).

    An empty file means "use defaults", matching the extraction and metrics
    configuration loaders.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise VisualizationConfigError(
            "PyYAML is required to read visualization.yaml; install PyYAML>=6"
        ) from exc

    if not config_path.is_file():
        raise VisualizationConfigError(
            f"visualization configuration not found: {config_path}"
        )
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise VisualizationConfigError(
            f"cannot read visualization configuration {config_path}: {exc}"
        ) from exc
    try:
        payload = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise VisualizationConfigError(
            f"invalid YAML in visualization configuration {config_path}: {exc}"
        ) from exc
    return VisualizationConfig.from_mapping(payload)
