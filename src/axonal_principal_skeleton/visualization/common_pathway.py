"""Population common-pathway analysis.

The reference common-pathway workflow pools principal-skeleton nodes across
neurons, normalizes right-hemisphere neurons to the left hemisphere, voxelizes
the pooled cloud at 30 um, projects the voxels onto XZ, retains the top
10-20% density band, restores a mean Y coordinate, and runs PC-Skeletor's
Laplacian-based contraction on the resulting 3-D point cloud.

This module keeps the analysis steps separate and testable:

* :func:`voxelize_xz_density` --- 30 um 3-D voxelization and XZ pixel counts;
* :func:`select_high_density_pixels` --- reference density cutoff;
* :func:`high_density_points` --- restore one mean-Y point per high-density
  XZ pixel;
* :func:`pc_skeletor_path` --- optional PC-Skeletor call;
* :func:`extract_representative_path` --- PC-Skeletor with a deterministic MST
  fallback when ``pc-skeletor``/``open3d`` is unavailable;
* :func:`build_common_pathway` and :func:`plot_common_pathway` --- end-to-end
  analysis and figure.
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
from .config import CommonPathwayConfig, VisualizationConfig

__all__ = [
    "CommonPathwayResult",
    "RepresentativePath",
    "VoxelDensityResult",
    "build_common_pathway",
    "extract_representative_path",
    "high_density_points",
    "high_density_threshold",
    "pc_skeletor_path",
    "plot_common_pathway",
    "pool_tree_points",
    "select_high_density_pixels",
    "voxelize_xz_density",
    "write_common_pathway_data",
]


@dataclass(frozen=True)
class VoxelDensityResult:
    """XZ pixel-density table and the restored high-density 3-D points."""

    voxel_size_um: float
    density_fraction: float
    threshold_count: int
    pixel_table: pd.DataFrame
    high_density_pixels: pd.DataFrame
    high_density_points: np.ndarray
    high_density_density: np.ndarray

    @property
    def n_pixels(self) -> int:
        return int(len(self.pixel_table))

    @property
    def n_high_density_pixels(self) -> int:
        return int(len(self.high_density_pixels))

    @property
    def n_high_density_points(self) -> int:
        return int(self.high_density_points.shape[0])


@dataclass(frozen=True)
class RepresentativePath:
    """Contracted skeleton cloud and its ordered common path."""

    points: np.ndarray
    path_points: np.ndarray
    method: str
    message: str = ""

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_path_points(self) -> int:
        return int(self.path_points.shape[0])

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "message": self.message,
            "n_points": self.n_points,
            "n_path_points": self.n_path_points,
        }


@dataclass(frozen=True)
class CommonPathwayResult:
    """Complete common-pathway result, including sampling provenance."""

    voxel: VoxelDensityResult
    representative: RepresentativePath
    n_skeletons: int
    n_points_pooled: int
    n_points_used: int
    points_sampled: bool

    def as_dict(self) -> dict[str, Any]:
        voxel = self.voxel
        return {
            "n_skeletons": self.n_skeletons,
            "n_points_pooled": self.n_points_pooled,
            "n_points_used": self.n_points_used,
            "points_sampled": self.points_sampled,
            "voxel_size_um": voxel.voxel_size_um,
            "density_fraction": voxel.density_fraction,
            "threshold_count": voxel.threshold_count,
            "n_xz_pixels": voxel.n_pixels,
            "n_high_density_pixels": voxel.n_high_density_pixels,
            "n_high_density_points": voxel.n_high_density_points,
            "representative": self.representative.as_dict(),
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


def _coerce_common_config(config: Any | None) -> CommonPathwayConfig:
    if config is None:
        return CommonPathwayConfig()
    if isinstance(config, CommonPathwayConfig):
        return config
    if isinstance(config, VisualizationConfig):
        return config.common_pathway
    if isinstance(config, Mapping):
        return CommonPathwayConfig.from_mapping(config)
    if hasattr(config, "common_pathway"):
        return config.common_pathway
    raise TypeError("config must be a CommonPathwayConfig or visualization config")


def pool_tree_points(
    trees: Sequence[Any],
    *,
    reflect_right_hemisphere: bool = True,
    midline_z_um: float = 5700.0,
    reflection_total_z_um: float = 11400.0,
) -> np.ndarray:
    """Pool all skeleton nodes after optional hemisphere normalization."""
    chunks: list[np.ndarray] = []
    for tree in trees:
        xyz = np.asarray(tree.xyz, dtype=np.float64)
        normalised = normalise_hemisphere(
            xyz,
            root_z=float(tree.root.z),
            reflect_right_hemisphere=reflect_right_hemisphere,
            midline_z_um=midline_z_um,
            reflection_total_z_um=reflection_total_z_um,
        )
        if normalised.size:
            chunks.append(normalised)
    if not chunks:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(chunks)


def voxelize_xz_density(
    points: Any,
    *,
    voxel_size_um: float = 30.0,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
) -> pd.DataFrame:
    """Voxelize at ``voxel_size_um`` and count points per XZ pixel.

    The 3-D voxel index is ``floor((coordinate - origin) / voxel_size)``.  The
    Y index is then discarded and the remaining ``(i, k)`` pairs are counted,
    exactly as in the reference analysis.
    """
    array = _as_points(points)
    if array.shape[0] == 0:
        raise ValueError("cannot voxelize an empty point cloud")
    if not math.isfinite(float(voxel_size_um)) or float(voxel_size_um) <= 0:
        raise ValueError("voxel_size_um must be positive and finite")
    origin_array = np.asarray(origin, dtype=np.float64).reshape(-1)
    if origin_array.size != 3:
        raise ValueError("origin must contain three values")

    voxel = np.floor((array - origin_array) / float(voxel_size_um)).astype(np.int64)
    unique_xz, counts = np.unique(voxel[:, [0, 2]], axis=0, return_counts=True)
    table = pd.DataFrame(
        {
            "pixel_i": unique_xz[:, 0],
            "pixel_k": unique_xz[:, 1],
            "point_count": counts.astype(np.int64),
        }
    )
    return table.sort_values(
        ["point_count", "pixel_i", "pixel_k"],
        ascending=[False, True, True],
        kind="stable",
    ).reset_index(drop=True)


def high_density_threshold(pixel_table: pd.DataFrame, density_fraction: float) -> int:
    """Return the reference density cutoff, at least one point."""
    if "point_count" not in pixel_table.columns or pixel_table.empty:
        raise ValueError("pixel_table must be non-empty and contain point_count")
    fraction = float(density_fraction)
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("density_fraction must satisfy 0 < fraction <= 1")
    maximum = int(pixel_table["point_count"].max())
    return max(1, int(maximum * fraction))


def select_high_density_pixels(
    pixel_table: pd.DataFrame,
    *,
    density_fraction: float = 0.15,
) -> pd.DataFrame:
    """Keep pixels whose count reaches the top density cutoff."""
    threshold = high_density_threshold(pixel_table, density_fraction)
    selected = pixel_table.loc[pixel_table["point_count"] >= threshold].copy()
    return selected.reset_index(drop=True)


def high_density_points(
    points: Any,
    high_pixels: pd.DataFrame,
    *,
    voxel_size_um: float = 30.0,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Restore one 3-D point per high-density XZ pixel.

    X and Z are pixel centers; Y is the mean Y of all pooled nodes in that
    voxel.  Returns ``(xyz, point_counts)`` aligned with ``high_pixels``.
    """
    array = _as_points(points)
    if array.shape[0] == 0:
        raise ValueError("cannot restore points from an empty point cloud")
    if high_pixels.empty:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.int64)
    origin_array = np.asarray(origin, dtype=np.float64).reshape(-1)
    if origin_array.size != 3:
        raise ValueError("origin must contain three values")
    voxel = np.floor((array - origin_array) / float(voxel_size_um)).astype(np.int64)
    frame = pd.DataFrame(
        {
            "pixel_i": voxel[:, 0],
            "pixel_k": voxel[:, 2],
            "y": array[:, 1],
        }
    )
    means = (
        frame.groupby(["pixel_i", "pixel_k"], sort=False)["y"]
        .mean()
        .reset_index()
    )
    merged = high_pixels[["pixel_i", "pixel_k", "point_count"]].merge(
        means,
        on=["pixel_i", "pixel_k"],
        how="left",
        sort=False,
    )
    x = merged["pixel_i"].to_numpy(dtype=np.float64) * float(voxel_size_um) + origin_array[0]
    z = merged["pixel_k"].to_numpy(dtype=np.float64) * float(voxel_size_um) + origin_array[2]
    x = x + float(voxel_size_um) / 2.0
    z = z + float(voxel_size_um) / 2.0
    y = merged["y"].to_numpy(dtype=np.float64)
    xyz = np.column_stack([x, y, z])
    return xyz, merged["point_count"].to_numpy(dtype=np.int64)


def _normalise_minmax(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    minimum = points.min(axis=0)
    span = points.max(axis=0) - minimum
    safe_span = np.where(span > 0, span, 1.0)
    return (points - minimum) / safe_span, minimum, safe_span


def pc_skeletor_path(points: Any, *, down_sample: float = 0.008) -> np.ndarray:
    """Run PC-Skeletor LBC on ``points`` and restore micrometre coordinates.

    PC-Skeletor expects a normalized Open3D point cloud.  This mirror of the
    reference workflow normalizes to ``[0, 1]``, calls
    ``LBC(...).extract_skeleton()``, and maps the contracted cloud back to the
    original coordinate frame.  ``open3d`` and ``pc-skeletor`` are optional
    dependencies; callers wanting an offline fallback should use
    :func:`extract_representative_path`.
    """
    array = _as_points(points)
    if array.shape[0] == 0:
        raise ValueError("cannot skeletonize an empty point cloud")
    if not math.isfinite(float(down_sample)) or float(down_sample) <= 0:
        raise ValueError("down_sample must be positive and finite")

    normalized, minimum, span = _normalise_minmax(array)
    try:
        import open3d as o3d  # type: ignore[import-not-found]
        from pc_skeletor import LBC  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "PC-Skeletor requires both pc-skeletor and open3d; "
            f"import failed: {exc}"
        ) from exc

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(normalized)
    lbc = LBC(point_cloud=point_cloud, down_sample=float(down_sample))
    lbc.extract_skeleton()
    contracted = getattr(lbc, "contracted_point_cloud", None)
    if contracted is None:
        raise RuntimeError("PC-Skeletor did not produce contracted_point_cloud")
    restored = np.asarray(contracted.points, dtype=np.float64)
    if restored.size == 0:
        raise RuntimeError("PC-Skeletor returned an empty contracted point cloud")
    finite = np.all(np.isfinite(restored), axis=1)
    restored = restored[finite]
    if restored.shape[0] == 0:
        raise RuntimeError("PC-Skeletor returned only non-finite points")
    return restored * span + minimum


def _mst_diameter_path(
    points: np.ndarray,
    *,
    k_neighbors: int = 8,
) -> np.ndarray:
    """Return an ordered diameter path through an unorganized point cloud."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import (
        connected_components,
        dijkstra,
        minimum_spanning_tree,
    )
    from scipy.spatial import cKDTree

    array = _as_points(points)
    if array.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)
    # Repeated locations create zero-length edges; keep one representative.
    _, unique_indices = np.unique(array, axis=0, return_index=True)
    array = array[np.sort(unique_indices)]
    n_points = array.shape[0]
    if n_points <= 1:
        return array

    k = max(1, min(int(k_neighbors), n_points - 1))
    tree = cKDTree(array)
    distances, indices = tree.query(array, k=k + 1)
    distances = np.atleast_2d(distances)
    indices = np.atleast_2d(indices)

    rows: list[int] = []
    columns: list[int] = []
    weights: list[float] = []
    for i in range(n_points):
        for column in range(1, min(k + 1, indices.shape[1])):
            j = int(indices[i, column])
            distance = float(distances[i, column])
            if j == i or not math.isfinite(distance) or distance <= 0:
                continue
            rows.extend((i, j))
            columns.extend((j, i))
            weights.extend((distance, distance))
    if not rows:
        return array[[0]]

    graph = coo_matrix((weights, (rows, columns)), shape=(n_points, n_points)).tocsr()
    spanning = minimum_spanning_tree(graph).tocsr()
    n_components, labels = connected_components(spanning, directed=False)
    if n_components > 1:
        # Outlier components can arise when very sparse points are connected
        # only through a long k-NN edge.  The largest component is the
        # representative trunk; keep the fallback deterministic and valid.
        counts = np.bincount(labels, minlength=n_components)
        keep_label = int(np.argmax(counts))
        keep = np.flatnonzero(labels == keep_label)
        if keep.size < 2:
            return array[keep]
        array = array[keep]
        spanning = spanning[keep][:, keep].tocsr()
        n_points = array.shape[0]
        if n_points <= 1:
            return array

    first_distances = dijkstra(spanning, directed=False, indices=0)
    if not np.isfinite(first_distances).any():
        return array[[0]]
    endpoint = int(np.nanargmax(np.where(np.isfinite(first_distances), first_distances, -np.inf)))
    second_distances, predecessors = dijkstra(
        spanning, directed=False, indices=endpoint, return_predecessors=True
    )
    finite = np.isfinite(second_distances)
    start = int(np.argmax(np.where(finite, second_distances, -np.inf)))
    if start == endpoint:
        return array[[start]]
    path_indices = [start]
    current = start
    while current != endpoint:
        next_node = int(predecessors[current])
        if next_node < 0:
            break
        path_indices.append(next_node)
        current = next_node
    return array[path_indices]


def extract_representative_path(
    points: Any,
    *,
    down_sample: float = 0.008,
    allow_fallback: bool = True,
    fallback_k_neighbors: int = 8,
) -> RepresentativePath:
    """Prefer PC-Skeletor, falling back to a deterministic MST path."""
    array = _as_points(points)
    if array.shape[0] == 0:
        raise ValueError("cannot extract a path from an empty point cloud")
    message = ""
    try:
        cloud = pc_skeletor_path(array, down_sample=down_sample)
        method = "pc_skeletor"
    except Exception as exc:  # noqa: BLE001 - optional dependency/backend boundary
        if not allow_fallback:
            raise RuntimeError(f"PC-Skeletor failed: {exc}") from exc
        cloud = array
        method = "fallback_mst"
        message = f"PC-Skeletor unavailable or failed: {exc}"
    path = _mst_diameter_path(cloud, k_neighbors=fallback_k_neighbors)
    if path.shape[0] == 0:
        raise RuntimeError("representative path is empty")
    return RepresentativePath(points=cloud, path_points=path, method=method, message=message)


def build_common_pathway(
    points: Any,
    config: Any | None = None,
    *,
    n_skeletons: int = 0,
) -> CommonPathwayResult:
    """Run voxelization, density selection, and skeletonization end to end."""
    cfg = _coerce_common_config(config)
    pooled = _as_points(points, "points")
    if pooled.shape[0] == 0:
        raise ValueError("cannot build a common pathway from an empty point cloud")

    n_pooled = int(pooled.shape[0])
    sampled = n_pooled > cfg.max_points
    if sampled:
        rng = np.random.default_rng(0)
        chosen = np.sort(rng.choice(n_pooled, size=cfg.max_points, replace=False))
        used = pooled[chosen]
    else:
        used = pooled

    pixel_table = voxelize_xz_density(used, voxel_size_um=cfg.voxel_size_um)
    high_pixels = select_high_density_pixels(
        pixel_table, density_fraction=cfg.density_fraction
    )
    threshold = high_density_threshold(pixel_table, cfg.density_fraction)
    dense_points, dense_counts = high_density_points(
        used,
        high_pixels,
        voxel_size_um=cfg.voxel_size_um,
    )
    voxel = VoxelDensityResult(
        voxel_size_um=cfg.voxel_size_um,
        density_fraction=cfg.density_fraction,
        threshold_count=threshold,
        pixel_table=pixel_table,
        high_density_pixels=high_pixels,
        high_density_points=dense_points,
        high_density_density=dense_counts,
    )
    representative = extract_representative_path(
        dense_points,
        down_sample=cfg.pc_skeletor.down_sample,
        allow_fallback=cfg.pc_skeletor.allow_fallback,
        fallback_k_neighbors=cfg.pc_skeletor.fallback_k_neighbors,
    )
    return CommonPathwayResult(
        voxel=voxel,
        representative=representative,
        n_skeletons=int(n_skeletons),
        n_points_pooled=n_pooled,
        n_points_used=int(used.shape[0]),
        points_sampled=sampled,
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


def _set_3d_limits(ax: Any, arrays: Sequence[np.ndarray]) -> None:
    arrays = [np.asarray(array, dtype=np.float64) for array in arrays if np.asarray(array).size]
    if not arrays:
        return
    xyz = np.vstack(arrays)
    minimum = xyz.min(axis=0)
    maximum = xyz.max(axis=0)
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


def plot_common_pathway(
    result: CommonPathwayResult,
    output_dir: str | Path,
    *,
    config: VisualizationConfig,
    stem: str = "common_pathway",
) -> Path:
    """Render the XZ density map and the 3-D high-density common path."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.cm import ScalarMappable

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    voxel = result.voxel
    representative = result.representative
    size = voxel.voxel_size_um
    pixel_table = voxel.pixel_table
    high = voxel.high_density_pixels
    vmin = float(pixel_table["point_count"].min())
    vmax = float(pixel_table["point_count"].max())
    if not math.isfinite(vmax) or vmax <= vmin:
        vmax = vmin + 1.0
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = "viridis"

    fig = plt.figure(figsize=(13.2, 6.2), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15])

    ax_map = fig.add_subplot(grid[0, 0])
    low = pixel_table.loc[pixel_table["point_count"] < voxel.threshold_count]
    if not low.empty:
        ax_map.scatter(
            low["pixel_i"] * size + size / 2,
            low["pixel_k"] * size + size / 2,
            c=config.colors.low_density,
            s=4,
            alpha=0.25,
            linewidths=0,
            label="Below cutoff",
            rasterized=True,
        )
    if not high.empty:
        scatter = ax_map.scatter(
            high["pixel_i"] * size + size / 2,
            high["pixel_k"] * size + size / 2,
            c=high["point_count"],
            cmap=cmap,
            norm=norm,
            s=18,
            alpha=0.9,
            linewidths=0,
            label="High-density XZ pixels",
            rasterized=True,
        )
    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.set_xlabel("X position (\u00b5m)")
    ax_map.set_ylabel("Z position (\u00b5m)")
    ax_map.set_title(
        f"(a) XZ voxel density (voxel={size:g} \u00b5m, "
        f"top cutoff \u2265 {voxel.threshold_count})",
        fontsize=10,
    )
    ax_map.legend(loc="upper right", fontsize=7, frameon=False, markerscale=1.5)

    ax_path = fig.add_subplot(grid[0, 1], projection="3d")
    if voxel.high_density_points.shape[0]:
        ax_path.scatter(
            voxel.high_density_points[:, 0],
            voxel.high_density_points[:, 1],
            voxel.high_density_points[:, 2],
            c=voxel.high_density_density,
            cmap=cmap,
            norm=norm,
            s=12,
            alpha=0.45,
            linewidths=0,
            depthshade=False,
            rasterized=True,
        )
    if representative.method == "pc_skeletor" and representative.points.shape[0]:
        ax_path.scatter(
            representative.points[:, 0],
            representative.points[:, 1],
            representative.points[:, 2],
            color=config.colors.method,
            s=10,
            alpha=0.75,
            linewidths=0,
            depthshade=False,
            label="PC-Skeletor contracted points",
        )
    if representative.path_points.shape[0]:
        ax_path.plot(
            representative.path_points[:, 0],
            representative.path_points[:, 1],
            representative.path_points[:, 2],
            color=config.colors.skeleton,
            linewidth=1.5,
            alpha=0.95,
            label="Representative common path",
        )
    _set_3d_limits(
        ax_path,
        [voxel.high_density_points, representative.points, representative.path_points],
    )
    ax_path.view_init(elev=22, azim=-62)
    method_label = (
        "PC-Skeletor" if representative.method == "pc_skeletor" else "MST fallback"
    )
    ax_path.set_title(
        f"(b) High-density points and {method_label} path", fontsize=10
    )
    handles = [
        Line2D(
            [], [], marker="o", linestyle="None", color="#440154",
            markersize=5, label="High-density point",
        ),
    ]
    if representative.method == "pc_skeletor":
        handles.append(
            Line2D(
                [], [], color=config.colors.method, marker="o", markersize=4,
                label="PC-Skeletor cloud",
            )
        )
    handles.append(
        Line2D(
            [], [], color=config.colors.skeleton, linewidth=2,
            label="Representative path",
        )
    )
    ax_path.legend(handles=handles, loc="upper left", fontsize=7, frameon=False)
    ax_path.text2D(
        0.03,
        0.03,
        "\n".join(
            [
                f"neurons: {result.n_skeletons}",
                f"nodes used: {result.n_points_used}",
                f"high pixels: {voxel.n_high_density_pixels}",
                f"representative method: {representative.method}",
            ]
        ),
        transform=ax_path.transAxes,
        fontsize=8,
        va="bottom",
    )

    scalar = ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    fig.colorbar(
        scalar,
        ax=[ax_map, ax_path],
        label="Skeleton nodes per XZ voxel",
        shrink=0.75,
        pad=0.02,
    )
    path = output_dir / f"{stem}.{config.format}"
    return _save_figure(fig, path, config)


def write_common_pathway_data(
    result: CommonPathwayResult,
    output_dir: str | Path,
    *,
    stem: str = "common_pathway",
) -> dict[str, Path]:
    """Write pixel tables, point clouds, the path, and a JSON summary."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    voxel = result.voxel
    paths: dict[str, Path] = {}

    pixel_path = output_dir / f"{stem}_pixel_density.csv"
    voxel.pixel_table.to_csv(pixel_path, index=False)
    paths["pixel_density"] = pixel_path

    high_path = output_dir / f"{stem}_high_density_pixels.csv"
    voxel.high_density_pixels.to_csv(high_path, index=False)
    paths["high_density_pixels"] = high_path

    points_path = output_dir / f"{stem}_high_density_points.csv"
    pd.DataFrame(
        {
            "x": voxel.high_density_points[:, 0] if len(voxel.high_density_points) else [],
            "y": voxel.high_density_points[:, 1] if len(voxel.high_density_points) else [],
            "z": voxel.high_density_points[:, 2] if len(voxel.high_density_points) else [],
            "point_count": voxel.high_density_density,
        }
    ).to_csv(points_path, index=False)
    paths["high_density_points"] = points_path

    cloud_path = output_dir / f"{stem}_skeleton_points.csv"
    pd.DataFrame(
        result.representative.points,
        columns=["x", "y", "z"],
    ).to_csv(cloud_path, index=False)
    paths["skeleton_points"] = cloud_path

    path_path = output_dir / f"{stem}_representative_path.csv"
    pd.DataFrame(
        result.representative.path_points,
        columns=["x", "y", "z"],
    ).to_csv(path_path, index=False)
    paths["representative_path"] = path_path

    summary_path = output_dir / f"{stem}_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(result.as_dict(), handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    paths["summary"] = summary_path
    return paths
