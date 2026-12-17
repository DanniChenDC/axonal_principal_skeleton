"""Symmetric Hausdorff distance between two 3-D point sets.

For point sets :math:`A` (principal skeleton) and :math:`B` (complete axon),

.. math::

    H(A,B) = \\max\\{h(A,B), h(B,A)\\}, \\qquad
    h(X,Y) = \\max_{x \\in X} \\min_{y \\in Y} \\lVert x-y \\rVert_2.

The manuscript notes that :math:`A \\subseteq B`, so :math:`h(A,B)=0` and the
distance is the largest gap from an axon node to its nearest skeleton node.  The
implementation still evaluates both directions so that it remains correct when
the caller does not guarantee subset inclusion.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..extraction.tree import Tree

__all__ = [
    "directed_hausdorff_distance",
    "hausdorff_distance",
    "hausdorff_distance_optimized",
    "tree_hausdorff_distance",
]


def _as_points(value: Tree | Any, name: str) -> np.ndarray:
    if isinstance(value, Tree):
        points = np.asarray(value.xyz, dtype=np.float64)
    else:
        points = np.asarray(value, dtype=np.float64)
        if points.ndim == 1:
            points = points.reshape(1, -1)
    if points.ndim != 2:
        raise ValueError(f"{name} must have shape (n_points, n_dimensions)")
    if points.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one point")
    if points.shape[1] == 0:
        raise ValueError(f"{name} points must have at least one coordinate")
    if not np.isfinite(points).all():
        raise ValueError(f"{name} contains non-finite coordinates")
    return points


def directed_hausdorff_distance(
    points_a: Tree | Any,
    points_b: Tree | Any,
) -> float:
    """Return ``max_a min_b ||a-b||`` using a k-d tree over ``points_b``."""
    first = _as_points(points_a, "points_a")
    second = _as_points(points_b, "points_b")
    if first.shape[1] != second.shape[1]:
        raise ValueError("point sets must have the same number of coordinates")
    distances, _ = cKDTree(second).query(first, k=1)
    return float(np.max(distances))


def hausdorff_distance(
    points_a: Tree | Any,
    points_b: Tree | Any,
) -> float:
    """Return the symmetric Hausdorff distance between two point sets."""
    first = _as_points(points_a, "points_a")
    second = _as_points(points_b, "points_b")
    if first.shape[1] != second.shape[1]:
        raise ValueError("point sets must have the same number of coordinates")

    tree_a = cKDTree(first)
    tree_b = cKDTree(second)
    forward, _ = tree_b.query(first, k=1)
    backward, _ = tree_a.query(second, k=1)
    return float(max(float(np.max(forward)), float(np.max(backward))))


def tree_hausdorff_distance(skeleton_tree: Tree, axon_tree: Tree) -> float:
    """Return the Hausdorff distance between skeleton and axon node coordinates."""
    if not isinstance(skeleton_tree, Tree) or not isinstance(axon_tree, Tree):
        raise TypeError(
            "skeleton_tree and axon_tree must be axonal_principal_skeleton Trees"
        )
    return hausdorff_distance(skeleton_tree.xyz, axon_tree.xyz)


# Name used in the reference notebook; the implementation is the same
# symmetric k-d-tree calculation.
hausdorff_distance_optimized = hausdorff_distance
