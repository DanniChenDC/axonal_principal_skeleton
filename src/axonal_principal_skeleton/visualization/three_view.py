"""Planar three-view projections and complete-axon/skeleton comparisons.

The reference ``decom_methods.ipynb`` draws the complete axon in blue and the
principal skeleton in red from the same root-to-leaf paths.  This module uses
the equivalent parent-to-child edge set, which avoids plotting shared proximal
edges repeatedly and keeps large axons fast.  It provides:

* XY, XZ, and YZ projections with equal aspect and micrometre axes;
* a 3-D comparison overlay used by script 06;
* length, bifurcation-count, and bounding-box-volume summaries for the
  annotations shown in the comparison figures.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

__all__ = [
    "MorphologyMetrics",
    "PLANES",
    "PLANE_LABELS",
    "draw_axon_skeleton_3d",
    "draw_tree_projection",
    "morphology_metrics",
    "render_comparison_gallery",
    "render_comparison_panel",
    "render_three_view",
]

PLANES = ("xy", "xz", "yz")
PLANE_LABELS = {
    "xy": ("X axis (\u00b5m)", "Y axis (\u00b5m)"),
    "xz": ("X axis (\u00b5m)", "Z axis (\u00b5m)"),
    "yz": ("Y axis (\u00b5m)", "Z axis (\u00b5m)"),
}
_AXIS_INDEX = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}


@dataclass(frozen=True)
class MorphologyMetrics:
    """Simple morphological descriptors reported alongside the figures."""

    path_length_um: float
    bifurcations: int
    volume_um3: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "path_length_um": self.path_length_um,
            "bifurcations": self.bifurcations,
            "volume_um3": self.volume_um3,
        }


def morphology_metrics(tree: Any) -> MorphologyMetrics:
    """Return path length, bifurcation count, and bounding-box volume.

    These are the three reference descriptors: sum of Euclidean parent-child
    edge lengths, number of nodes with two children (the reference data are
    predominantly binary), and the axis-aligned bounding-box volume.
    """
    xyz = np.asarray(tree.xyz, dtype=np.float64)
    if xyz.size == 0:
        return MorphologyMetrics(0.0, 0, 0.0)
    span = xyz.max(axis=0) - xyz.min(axis=0)
    # Use the validated tree arrays instead of counting child lists per node.
    # A node is a bifurcation when it has more than one child.
    child_counts = np.zeros(tree.n_nodes, dtype=np.int64)
    ids = np.asarray(tree.ids)
    index_by_id = {int(node_id): index for index, node_id in enumerate(ids)}
    for parent_id in tree.parent_ids:
        parent = index_by_id.get(int(parent_id))
        if parent is not None:
            child_counts[parent] += 1
    return MorphologyMetrics(
        path_length_um=float(tree.total_length),
        bifurcations=int(np.count_nonzero(child_counts > 1)),
        volume_um3=float(np.prod(span)),
    )


def _edge_segments(tree: Any) -> np.ndarray:
    """Return ``(n_edges, 2, 3)`` parent-to-child segments."""
    xyz = np.asarray(tree.xyz, dtype=np.float64)
    ids = np.asarray(tree.ids)
    parent_ids = np.asarray(tree.parent_ids)
    root_id = int(tree.root_id)
    index_by_id = {int(node_id): index for index, node_id in enumerate(ids)}
    root_index = index_by_id[root_id]
    segments: list[list[np.ndarray]] = []
    for index in range(tree.n_nodes):
        if index == root_index:
            continue
        parent_index = index_by_id.get(int(parent_ids[index]))
        if parent_index is None:
            # Some legacy files mark the root with pid 0; the tree validator
            # already resolved that case, so a missing parent here means the
            # root's special marker.  Skip only the root edge.
            continue
        segments.append([xyz[parent_index], xyz[index]])
    if not segments:
        return np.empty((0, 2, 3), dtype=np.float64)
    return np.asarray(segments, dtype=np.float64)


def _project(segments: np.ndarray, plane: str) -> np.ndarray:
    if plane not in _AXIS_INDEX:
        raise ValueError(f"unsupported projection plane: {plane!r}")
    first, second = _AXIS_INDEX[plane]
    return segments[:, :, [first, second]]


def draw_tree_projection(
    ax: Any,
    tree: Any,
    plane: str,
    *,
    color: str,
    linewidth: float = 1.2,
    alpha: float = 1.0,
    label: str | None = None,
    zorder: float | None = None,
) -> None:
    """Draw a tree's XY, XZ, or YZ projection on a 2-D axes."""
    from matplotlib.collections import LineCollection

    segments = _project(_edge_segments(tree), plane)
    if segments.shape[0]:
        collection = LineCollection(
            segments,
            colors=color,
            linewidths=linewidth,
            alpha=alpha,
            label=label,
            zorder=zorder,
        )
        ax.add_collection(collection)
    x_index, y_index = _AXIS_INDEX[plane]
    xyz = np.asarray(tree.xyz, dtype=np.float64)
    ax.scatter(
        xyz[:, x_index],
        xyz[:, y_index],
        color=color,
        s=8,
        alpha=alpha,
        linewidths=0,
        zorder=3 if zorder is None else zorder + 0.1,
    )
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="datalim")


def _set_projection_axes(ax: Any, plane: str, title: str | None = None) -> None:
    x_label, y_label = PLANE_LABELS[plane]
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.tick_params(axis="both", labelsize=9)
    ax.grid(False)
    if title:
        ax.set_title(title, fontsize=11)


def _set_3d_limits(ax: Any, trees: Sequence[Any]) -> None:
    xyz_arrays = [np.asarray(tree.xyz, dtype=np.float64) for tree in trees if tree is not None]
    xyz_arrays = [array for array in xyz_arrays if array.size]
    if not xyz_arrays:
        return
    xyz = np.vstack(xyz_arrays)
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


def _style_3d_axes(ax: Any) -> None:
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("none")


def draw_axon_skeleton_3d(
    ax: Any,
    axon_tree: Any | None,
    skeleton_tree: Any,
    *,
    axon_color: str,
    skeleton_color: str,
    soma_color: str,
    axon_alpha: float = 0.3,
    axon_linewidth: float = 1.0,
    skeleton_alpha: float = 1.0,
    skeleton_linewidth: float = 2.4,
    view_elevation: float = 24.0,
    view_azimuth: float = -58.0,
    show_legend: bool = True,
) -> None:
    """Draw a complete axon (ghosted) with its principal skeleton highlighted."""
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    if axon_tree is not None:
        axon_segments = _edge_segments(axon_tree)
        if axon_segments.shape[0]:
            ax.add_collection3d(
                Line3DCollection(
                    axon_segments,
                    colors=axon_color,
                    linewidths=axon_linewidth,
                    alpha=axon_alpha,
                    label="Complete axon",
                )
            )
        root = axon_tree.root
        ax.scatter(
            [root.x],
            [root.y],
            [root.z],
            color=soma_color,
            marker=".",
            s=80,
            depthshade=False,
            label="Soma",
        )
    skeleton_segments = _edge_segments(skeleton_tree)
    if skeleton_segments.shape[0]:
        ax.add_collection3d(
            Line3DCollection(
                skeleton_segments,
                colors=skeleton_color,
                linewidths=skeleton_linewidth,
                alpha=skeleton_alpha,
                label="Principal skeleton",
            )
        )
    if axon_tree is None:
        root = skeleton_tree.root
        ax.scatter(
            [root.x],
            [root.y],
            [root.z],
            color=soma_color,
            marker=".",
            s=80,
            depthshade=False,
            label="Root / soma",
        )

    trees = [tree for tree in (axon_tree, skeleton_tree) if tree is not None]
    _set_3d_limits(ax, trees)
    _style_3d_axes(ax)
    ax.view_init(elev=float(view_elevation), azim=float(view_azimuth))
    if show_legend:
        ax.legend(loc="upper left", fontsize=7, frameon=False)


def _figure_format(config: Any) -> str:
    return str(config.format)


def _save_figure(fig: Any, path: Path, config: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=config.dpi,
        format=_figure_format(config),
        transparent=config.transparent,
        bbox_inches="tight",
    )
    return path


def _new_figure(*, three_d: bool, width: float, height: float) -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    if three_d:
        fig = plt.figure(figsize=(width, height), constrained_layout=True)
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
    return fig, ax


def render_comparison_panel(
    axon_tree: Any | None,
    skeleton_tree: Any,
    output_path: str | Path,
    *,
    config: Any,
    title: str | None = None,
) -> Path:
    """Render and save one complete-axon/principal-skeleton comparison panel."""
    fig, ax = _new_figure(
        three_d=True,
        width=5.8,
        height=5.4,
    )
    colors = config.colors
    draw_axon_skeleton_3d(
        ax,
        axon_tree,
        skeleton_tree,
        axon_color=colors.axon,
        skeleton_color=colors.skeleton,
        soma_color=colors.soma,
        view_elevation=config.compare.view_elevation,
        view_azimuth=config.compare.view_azimuth,
    )
    if title:
        ax.set_title(title, fontsize=10)
    if config.compare.show_metrics:
        skeleton_metrics = morphology_metrics(skeleton_tree)
        if axon_tree is not None:
            axon_metrics = morphology_metrics(axon_tree)
            length_ratio = (
                skeleton_metrics.path_length_um / axon_metrics.path_length_um
                if axon_metrics.path_length_um
                else 0.0
            )
            text = (
                f"length {skeleton_metrics.path_length_um / 1000:.2f} mm "
                f"({length_ratio * 100:.1f}%)\n"
                f"bifurcations {skeleton_metrics.bifurcations}\n"
                f"volume {skeleton_metrics.volume_um3 / 1e9:.4g} mm\u00b3"
            )
        else:
            text = (
                f"length {skeleton_metrics.path_length_um / 1000:.2f} mm\n"
                f"bifurcations {skeleton_metrics.bifurcations}\n"
                f"source axon unavailable"
            )
        ax.text2D(
            0.02,
            0.02,
            text,
            transform=ax.transAxes,
            fontsize=7,
            va="bottom",
            ha="left",
            color="#333333",
        )
    path = _save_figure(fig, Path(output_path), config)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def render_three_view(
    axon_tree: Any | None,
    skeleton_tree: Any,
    output_dir: str | Path,
    *,
    config: Any,
    stem: str,
    title: str | None = None,
) -> dict[str, Path]:
    """Write one image per configured plane and an optional combined figure.

    The returned mapping uses the plane names (``xy``, ``xz``, ``yz``) and
    ``combined`` for the three-panel summary.
    """
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "." + config.format
    written: dict[str, Path] = {}
    view = config.three_view
    colors = config.colors

    for plane in view.planes:
        fig, ax = _new_figure(three_d=False, width=6.4, height=6.0)
        if axon_tree is not None:
            draw_tree_projection(
                ax,
                axon_tree,
                plane,
                color=colors.axon,
                linewidth=view.axon_linewidth,
                alpha=view.axon_alpha,
                label="Complete axon",
            )
        draw_tree_projection(
            ax,
            skeleton_tree,
            plane,
            color=colors.skeleton,
            linewidth=view.skeleton_linewidth,
            alpha=view.skeleton_alpha,
            label="Principal skeleton",
            zorder=5,
        )
        x_index, y_index = _AXIS_INDEX[plane]
        root = skeleton_tree.root
        root_xyz = np.asarray([root.x, root.y, root.z], dtype=np.float64)
        ax.scatter(
            [root_xyz[x_index]],
            [root_xyz[y_index]],
            color=colors.soma,
            marker=".",
            s=80,
            zorder=20,
            label="Soma",
        )
        # Recompute limits from both trees because draw_tree_projection
        # autoscales each collection separately.
        arrays = [
            np.asarray(tree.xyz, dtype=np.float64)
            for tree in (axon_tree, skeleton_tree)
            if tree is not None
        ]
        xyz = np.vstack(arrays)
        x_values = xyz[:, x_index]
        y_values = xyz[:, y_index]
        x_padding = max(float(x_values.max() - x_values.min()) * 0.04, 1.0)
        y_padding = max(float(y_values.max() - y_values.min()) * 0.04, 1.0)
        ax.set_xlim(x_values.min() - x_padding, x_values.max() + x_padding)
        ax.set_ylim(y_values.min() - y_padding, y_values.max() + y_padding)
        _set_projection_axes(ax, plane, f"{plane.upper()} projection")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        path = output_dir / f"{stem}_{plane}{suffix}"
        _save_figure(fig, path, config)
        written[plane] = path
        plt.close(fig)

    if view.combined:
        columns = len(view.planes)
        fig = plt.figure(figsize=(5.2 * columns, 5.4), constrained_layout=True)
        for column, plane in enumerate(view.planes, start=1):
            ax = fig.add_subplot(1, columns, column)
            if axon_tree is not None:
                draw_tree_projection(
                    ax,
                    axon_tree,
                    plane,
                    color=colors.axon,
                    linewidth=view.axon_linewidth,
                    alpha=view.axon_alpha,
                    label="Complete axon",
                )
            draw_tree_projection(
                ax,
                skeleton_tree,
                plane,
                color=colors.skeleton,
                linewidth=view.skeleton_linewidth,
                alpha=view.skeleton_alpha,
                label="Principal skeleton",
                zorder=5,
            )
            arrays = [
                np.asarray(tree.xyz, dtype=np.float64)
                for tree in (axon_tree, skeleton_tree)
                if tree is not None
            ]
            xyz = np.vstack(arrays)
            x_index, y_index = _AXIS_INDEX[plane]
            x_values = xyz[:, x_index]
            y_values = xyz[:, y_index]
            x_padding = max(float(x_values.max() - x_values.min()) * 0.04, 1.0)
            y_padding = max(float(y_values.max() - y_values.min()) * 0.04, 1.0)
            ax.set_xlim(x_values.min() - x_padding, x_values.max() + x_padding)
            ax.set_ylim(y_values.min() - y_padding, y_values.max() + y_padding)
            root = skeleton_tree.root
            root_xyz = np.asarray([root.x, root.y, root.z], dtype=np.float64)
            ax.scatter(
                [root_xyz[x_index]],
                [root_xyz[y_index]],
                color=colors.soma,
                marker=".",
                s=80,
                zorder=20,
                label="Soma",
            )
            _set_projection_axes(
                ax, plane, f"({chr(96 + column)}) {plane.upper()}"
            )
            ax.legend(loc="upper right", fontsize=7, frameon=False)
        if title:
            fig.suptitle(title, fontsize=13)
        path = output_dir / f"{stem}_three_view{suffix}"
        _save_figure(fig, path, config)
        written["combined"] = path
        plt.close(fig)
    return written


def render_comparison_gallery(
    examples: Sequence[tuple[str, Any, Any | None]],
    output_path: str | Path,
    *,
    config: Any,
) -> Path:
    """Render a grid of comparisons from ``(label, skeleton, axon)`` examples."""
    import matplotlib.pyplot as plt

    examples = list(examples)
    if not examples:
        raise ValueError("comparison gallery requires at least one example")
    ncols = min(int(config.compare.ncols), len(examples))
    nrows = int(np.ceil(len(examples) / ncols))
    fig = plt.figure(figsize=(5.2 * ncols, 4.9 * nrows), constrained_layout=True)
    colors = config.colors
    for index, (label, skeleton_tree, axon_tree) in enumerate(examples):
        ax = fig.add_subplot(nrows, ncols, index + 1, projection="3d")
        draw_axon_skeleton_3d(
            ax,
            axon_tree,
            skeleton_tree,
            axon_color=colors.axon,
            skeleton_color=colors.skeleton,
            soma_color=colors.soma,
            view_elevation=config.compare.view_elevation,
            view_azimuth=config.compare.view_azimuth,
        )
        ax.set_title(label, fontsize=9)
        if config.compare.show_metrics:
            metrics = morphology_metrics(skeleton_tree)
            ax.text2D(
                0.02,
                0.02,
                f"length {metrics.path_length_um / 1000:.2f} mm\n"
                f"bifurcations {metrics.bifurcations}",
                transform=ax.transAxes,
                fontsize=7,
                va="bottom",
                ha="left",
                color="#333333",
            )
    path = _save_figure(fig, Path(output_path), config)
    plt.close(fig)
    return path
