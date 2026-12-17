"""Population bifurcation-density analysis and top-density close-up.

The reference ``nrn_bifurcation_observation.ipynb`` collects bifurcation nodes
from principal skeletons, normalizes right-hemisphere neurons, fits a 3-D
Gaussian KDE with Scott's rule, and uses the highest-density points to locate
critical bifurcation zones.  This module evaluates the same KDE in chunks,
selects the top 10% by density, and renders the full distribution next to a
zoomed close-up of that top band.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ._shared import normalise_hemisphere
from .config import BifurcationConfig, VisualizationConfig

__all__ = [
    "BifurcationAnalysis",
    "analyse_bifurcation_points",
    "collect_bifurcation_points",
    "kde_density",
    "plot_bifurcation_density",
    "select_top_density",
    "write_bifurcation_data",
]


@dataclass(frozen=True)
class BifurcationAnalysis:
    """Bifurcation coordinates, KDE density, and top-density selection."""

    points: np.ndarray
    density: np.ndarray
    top_mask: np.ndarray
    top_fraction: float
    n_skeletons: int
    n_bifurcations_total: int
    points_sampled: bool
    scott_factor: float
    bandwidth: float | None
    kde_chunk_size: int

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_top(self) -> int:
        return int(np.count_nonzero(self.top_mask))

    @property
    def top_points(self) -> np.ndarray:
        return self.points[self.top_mask]

    @property
    def top_density(self) -> np.ndarray:
        return self.density[self.top_mask]

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_skeletons": self.n_skeletons,
            "n_bifurcations_total": self.n_bifurcations_total,
            "n_points_analyzed": self.n_points,
            "points_sampled": self.points_sampled,
            "top_fraction": self.top_fraction,
            "n_top": self.n_top,
            "scott_factor": self.scott_factor,
            "bandwidth": self.bandwidth,
            "kde_chunk_size": self.kde_chunk_size,
        }


def _as_points(points: Any, name: str = "points") -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(-1, 3) if array.size else np.empty((0, 3))
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite coordinates")
    return array


def _coerce_bifurcation_config(config: Any | None) -> BifurcationConfig:
    if config is None:
        return BifurcationConfig()
    if isinstance(config, BifurcationConfig):
        return config
    if isinstance(config, VisualizationConfig):
        return config.bifurcation
    if isinstance(config, Mapping):
        return BifurcationConfig.from_mapping(config)
    if hasattr(config, "bifurcation"):
        return config.bifurcation
    raise TypeError("config must be a BifurcationConfig or visualization config")


def collect_bifurcation_points(
    trees: Sequence[Any],
    config: Any | None = None,
) -> np.ndarray:
    """Collect and hemisphere-normalize all skeleton bifurcation nodes."""
    cfg = _coerce_bifurcation_config(config)
    chunks: list[np.ndarray] = []
    for tree in trees:
        bifurcations = getattr(tree, "bifurcations", [])
        if not bifurcations:
            continue
        xyz = np.asarray([node.xyz() for node in bifurcations], dtype=np.float64)
        xyz = normalise_hemisphere(
            xyz,
            root_z=float(tree.root.z),
            reflect_right_hemisphere=cfg.reflect_right_hemisphere,
            midline_z_um=cfg.midline_z_um,
            reflection_total_z_um=cfg.reflection_total_z_um,
        )
        if xyz.size:
            chunks.append(xyz)
    if not chunks:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(chunks)


def _kde_parameters(
    points: np.ndarray,
    *,
    bandwidth: float | None,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Return inverse covariance, log normalization, Scott factor, covariance."""
    n_points, dimension = points.shape
    if n_points < 2:
        variance = np.eye(dimension) * 1e-6
        factor = 1.0
        covariance = variance
    else:
        centered = points - points.mean(axis=0)
        covariance = centered.T @ centered / float(n_points - 1)
        factor = float(n_points ** (-1.0 / (dimension + 4)))
        if bandwidth is not None:
            factor = float(bandwidth)
        covariance = np.asarray(covariance, dtype=np.float64) * factor**2

    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    scale = max(float(np.max(np.abs(eigenvalues))), 1.0)
    floor = max(scale * 1e-9, 1e-12)
    eigenvalues = np.maximum(eigenvalues, floor)
    inverse = (eigenvectors / eigenvalues) @ eigenvectors.T
    log_determinant = float(np.sum(np.log(eigenvalues)))
    log_normalization = -0.5 * (
        dimension * math.log(2.0 * math.pi) + log_determinant
    )
    return inverse, log_normalization, factor, covariance


def kde_density(
    points: Any,
    *,
    chunk_size: int = 512,
    bandwidth: float | None = None,
) -> np.ndarray:
    """Evaluate a 3-D Gaussian KDE at every input point.

    The bandwidth convention matches ``scipy.stats.gaussian_kde``: a scalar
    ``bandwidth`` multiplies the data covariance, and ``None`` uses Scott's
    factor ``N ** (-1 / (d + 4))``.  A tiny eigenvalue floor keeps degenerate
    point sets (for example all points at one voxel) numerically defined.
    """
    array = _as_points(points)
    if array.shape[0] == 0:
        raise ValueError("cannot estimate a KDE from an empty point cloud")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    inverse, log_normalization, _, _ = _kde_parameters(
        array, bandwidth=bandwidth
    )
    n_points = array.shape[0]
    density = np.empty(n_points, dtype=np.float64)
    for start in range(0, n_points, chunk_size):
        stop = min(start + chunk_size, n_points)
        differences = array[start:stop, None, :] - array[None, :, :]
        mahalanobis = np.einsum(
            "cni,ij,cnj->cn", differences, inverse, differences, optimize=True
        )
        exponent = np.exp(-0.5 * np.maximum(mahalanobis, 0.0))
        density[start:stop] = (
            exponent.sum(axis=1) * math.exp(log_normalization) / n_points
        )
    return density


def select_top_density(density: Any, *, fraction: float = 0.10) -> np.ndarray:
    """Return a boolean mask selecting the highest-density fraction."""
    values = np.asarray(density, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("density must be non-empty")
    if not np.isfinite(values).all():
        raise ValueError("density contains non-finite values")
    if not math.isfinite(float(fraction)) or not 0.0 < float(fraction) <= 1.0:
        raise ValueError("fraction must satisfy 0 < fraction <= 1")
    # The reference notebook uses int(len * 0.1) (floor) for the top band.
    # Always keep at least one node so small regional populations still get a
    # non-empty close-up.
    n_top = max(1, int(values.size * float(fraction)))
    n_top = min(n_top, values.size)
    order = np.argsort(-values, kind="stable")[:n_top]
    mask = np.zeros(values.size, dtype=bool)
    mask[order] = True
    return mask


def analyse_bifurcation_points(
    points: Any,
    config: Any | None = None,
    *,
    n_skeletons: int = 0,
    n_bifurcations_total: int | None = None,
) -> BifurcationAnalysis:
    """Fit the KDE, select the top fraction, and record sampling provenance."""
    cfg = _coerce_bifurcation_config(config)
    array = _as_points(points, "bifurcation points")
    if array.shape[0] == 0:
        raise ValueError("no bifurcation nodes were found")
    n_total = int(n_bifurcations_total if n_bifurcations_total is not None else array.shape[0])
    sampled = array.shape[0] > cfg.max_points
    if sampled:
        rng = np.random.default_rng(cfg.random_seed)
        chosen = np.sort(rng.choice(array.shape[0], size=cfg.max_points, replace=False))
        used = array[chosen]
    else:
        used = array

    density = kde_density(
        used,
        chunk_size=cfg.kde_chunk_size,
        bandwidth=cfg.bandwidth,
    )
    top_mask = select_top_density(density, fraction=cfg.top_fraction)
    _, _, scott_factor, _ = _kde_parameters(used, bandwidth=cfg.bandwidth)
    return BifurcationAnalysis(
        points=used,
        density=density,
        top_mask=top_mask,
        top_fraction=cfg.top_fraction,
        n_skeletons=int(n_skeletons),
        n_bifurcations_total=n_total,
        points_sampled=sampled,
        scott_factor=float(scott_factor),
        bandwidth=cfg.bandwidth,
        kde_chunk_size=cfg.kde_chunk_size,
    )


def _save_figure(fig: Any, path: Path, config: VisualizationConfig) -> Path:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=config.dpi,
        format=config.format,
        transparent=config.transparent,
        bbox_inches="tight",
    )
    plt.close(fig)
    return path


def _set_3d_limits(ax: Any, points: np.ndarray) -> None:
    if points.shape[0] == 0:
        return
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    spans = np.maximum(maximum - minimum, 1.0)
    margin = spans * 0.04
    ax.set_xlim(minimum[0] - margin[0], maximum[0] + margin[0])
    ax.set_ylim(minimum[1] - margin[1], maximum[1] + margin[1])
    ax.set_zlim(minimum[2] - margin[2], maximum[2] + margin[2])
    ax.set_box_aspect(tuple(spans / spans.max()))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("none")


def _top_limits(analysis: BifurcationAnalysis, padding_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    top = analysis.top_points
    minimum = top.min(axis=0)
    maximum = top.max(axis=0)
    span = maximum - minimum
    overall_span = np.maximum(
        analysis.points.max(axis=0) - analysis.points.min(axis=0), 1.0
    )
    padding = np.maximum(span * padding_fraction, overall_span * 0.03)
    return minimum - padding, maximum + padding


def _apply_limits(ax: Any, minimum: np.ndarray, maximum: np.ndarray) -> None:
    span = np.maximum(maximum - minimum, 1.0)
    ax.set_xlim(minimum[0], maximum[0])
    ax.set_ylim(minimum[1], maximum[1])
    ax.set_zlim(minimum[2], maximum[2])
    ax.set_box_aspect(tuple(span / span.max()))


def plot_bifurcation_density(
    analysis: BifurcationAnalysis,
    output_dir: str | Path,
    *,
    config: VisualizationConfig,
    stem: str = "critical_bifurcation",
) -> Path:
    """Render KDE density, XZ projection, and the top-density close-up."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    points = analysis.points
    density = analysis.density
    top_points = analysis.top_points
    vmin = float(density.min())
    vmax = float(density.max())
    if not math.isfinite(vmax) or vmax <= vmin:
        vmax = vmin + 1.0
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = "viridis"
    percent = f"{analysis.top_fraction * 100:g}%"

    fig = plt.figure(figsize=(18.0, 6.4), constrained_layout=True)
    grid = fig.add_gridspec(1, 3)
    ax_full = fig.add_subplot(grid[0, 0], projection="3d")
    ax_xz = fig.add_subplot(grid[0, 1])
    ax_top = fig.add_subplot(grid[0, 2], projection="3d")

    scatter = ax_full.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=density,
        cmap=cmap,
        norm=norm,
        s=14,
        alpha=0.85,
        linewidths=0,
        depthshade=False,
        rasterized=True,
    )
    _set_3d_limits(ax_full, points)
    ax_full.view_init(elev=22, azim=-62)
    ax_full.set_title(
        f"(a) Bifurcation KDE density "
        f"(n={analysis.n_points}, neurons={analysis.n_skeletons})",
        fontsize=10,
    )

    ax_xz.scatter(
        points[:, 0],
        points[:, 2],
        c=density,
        cmap=cmap,
        norm=norm,
        s=12,
        alpha=0.8,
        linewidths=0,
        label="All bifurcations",
        rasterized=True,
    )
    ax_xz.scatter(
        top_points[:, 0],
        top_points[:, 2],
        facecolors="none",
        edgecolors="#d62728",
        s=20,
        linewidths=0.5,
        label=f"Top {percent}",
    )
    ax_xz.set_aspect("equal", adjustable="datalim")
    ax_xz.set_xlabel("X position (\u00b5m)")
    ax_xz.set_ylabel("Z position (\u00b5m)")
    ax_xz.set_title(
        f"(b) XZ projection (top {percent}: {analysis.n_top} nodes)", fontsize=10
    )
    ax_xz.legend(loc="upper right", fontsize=7, frameon=False)

    ax_top.scatter(
        top_points[:, 0],
        top_points[:, 1],
        top_points[:, 2],
        c=analysis.top_density,
        cmap=cmap,
        norm=norm,
        s=34,
        alpha=0.95,
        linewidths=0,
        depthshade=False,
    )
    minimum, maximum = _top_limits(analysis, config.bifurcation.zoom_padding_fraction)
    _apply_limits(ax_top, minimum, maximum)
    ax_top.view_init(elev=22, azim=-62)
    ax_top.set_title(
        f"(c) Top {percent} density close-up ({analysis.n_top} nodes)",
        fontsize=10,
    )

    fig.colorbar(
        scatter,
        ax=[ax_full, ax_xz, ax_top],
        label="Gaussian KDE density",
        shrink=0.7,
        pad=0.015,
    )
    note = (
        f"Scott factor: {analysis.scott_factor:.4g}; "
        f"KDE chunk: {analysis.kde_chunk_size}"
    )
    if analysis.points_sampled:
        note += (
            f"; analyzed {analysis.n_points} of "
            f"{analysis.n_bifurcations_total} bifurcations"
        )
    fig.suptitle(note, fontsize=9)
    path = output_dir / f"{stem}.{config.format}"
    return _save_figure(fig, path, config)


def write_bifurcation_data(
    analysis: BifurcationAnalysis,
    output_dir: str | Path,
    *,
    stem: str = "critical_bifurcation",
) -> dict[str, Path]:
    """Write per-node KDE values, the top subset, and a JSON summary."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    frame = pd.DataFrame(
        {
            "x": analysis.points[:, 0],
            "y": analysis.points[:, 1],
            "z": analysis.points[:, 2],
            "density": analysis.density,
            "is_top": analysis.top_mask.astype(bool),
        }
    )
    all_path = output_dir / f"{stem}_density.csv"
    frame.to_csv(all_path, index=False)
    paths["density"] = all_path

    top_path = output_dir / f"{stem}_top{analysis.top_fraction * 100:g}.csv"
    frame.loc[analysis.top_mask].sort_values("density", ascending=False).to_csv(
        top_path, index=False
    )
    paths["top"] = top_path

    summary_path = output_dir / f"{stem}_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(analysis.as_dict(), handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    paths["summary"] = summary_path
    return paths
