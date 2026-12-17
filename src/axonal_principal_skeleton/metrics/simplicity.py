"""PSSimplicity and the geometric quantities used to compute it.

The manuscript defines

.. math::

    \\mathrm{PSSimplicity} = \\frac{\\operatorname{Length}(PS)}
                                     {\\operatorname{Volume}(PS)},

where skeleton length is the sum of its retained edge lengths and volume is the
volume of its axis-aligned three-dimensional bounding box.  Length and volume
are deliberately not rounded here; table formatting happens at aggregation
time so that small values are not lost before averaging.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..extraction.tree import Tree

__all__ = [
    "bounding_box_extent",
    "bounding_box_volume",
    "ps_simplicity",
    "simplicity",
    "tree_len",
    "tree_length",
    "volume",
]


def tree_length(tree: Tree) -> float:
    """Return the sum of all edge lengths in an SWC tree."""
    if not isinstance(tree, Tree):
        raise TypeError("tree must be an axonal_principal_skeleton Tree")
    return float(tree.total_length)


def _as_xyz(value: Tree | Any) -> np.ndarray:
    if isinstance(value, Tree):
        return np.asarray(value.xyz, dtype=np.float64)
    points = np.asarray(value, dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    if points.ndim != 2:
        raise ValueError("coordinates must have shape (n_points, 3)")
    if points.shape[0] == 0:
        raise ValueError("coordinates must contain at least one point")
    if points.shape[1] != 3:
        raise ValueError("coordinates must have three columns (x, y, z)")
    if not np.isfinite(points).all():
        raise ValueError("coordinates contain non-finite values")
    return points


def bounding_box_extent(value: Tree | Any) -> tuple[float, float, float]:
    """Return the axis-aligned ``(x_range, y_range, z_range)`` extent."""
    points = _as_xyz(value)
    extent = points.max(axis=0) - points.min(axis=0)
    return (float(extent[0]), float(extent[1]), float(extent[2]))


def bounding_box_volume(value: Tree | Any) -> float:
    """Return the axis-aligned bounding-box volume in cubic input units."""
    extent = bounding_box_extent(value)
    return float(extent[0] * extent[1] * extent[2])


def ps_simplicity(skeleton_tree: Tree) -> float:
    """Return ``Length(PS) / Volume(PS)``.

    A zero-volume bounding box makes the ratio undefined and returns ``nan``.
    No fallback definition is invented because axial skeletons can be planar;
    downstream aggregation excludes undefined values rather than treating them
    as infinitely simple.
    """
    if not isinstance(skeleton_tree, Tree):
        raise TypeError("skeleton_tree must be an axonal_principal_skeleton Tree")
    volume_value = bounding_box_volume(skeleton_tree)
    if volume_value <= 0.0 or not math.isfinite(volume_value):
        return float("nan")
    return tree_length(skeleton_tree) / volume_value


# Reference-workflow names retained as aliases.
tree_len = tree_length
volume = bounding_box_volume
simplicity = ps_simplicity
