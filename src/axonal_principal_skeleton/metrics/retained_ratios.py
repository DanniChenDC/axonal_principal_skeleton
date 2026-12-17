"""Retained-property ratios for manuscript Table 3.

For a complete axon tree :math:`\\mathcal{T}` and a principal skeleton tree
:math:`PS`, the three retained fractions are

.. math::

    R(q) = q(PS) / q(\\mathcal{T}), \\quad
    q \\in \\{\\text{path length}, \\text{bifurcations}, \\text{volume}\\}.

Path length is the sum of edge lengths, bifurcations are nodes with more than
one child in the tree being measured (so a selected path that leaves an
original branch point as a degree-2 node is no longer a bifurcation within the
skeleton), and volume is the axis-aligned bounding-box volume.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..extraction.tree import Tree
from .simplicity import bounding_box_volume, tree_length

__all__ = [
    "RetainedRatios",
    "bifurcation_count",
    "retained_properties",
    "retained_ratios",
]


@dataclass(frozen=True)
class RetainedRatios:
    """The three ratios and the values used to compute them."""

    path_length: float
    bifurcations: float
    volume: float
    skeleton_length: float
    axon_length: float
    skeleton_bifurcations: int
    axon_bifurcations: int
    skeleton_volume: float
    axon_volume: float

    @property
    def path_length_ratio(self) -> float:
        return self.path_length

    @property
    def bifurcation_ratio(self) -> float:
        return self.bifurcations

    @property
    def volume_ratio(self) -> float:
        return self.volume

    @property
    def is_defined(self) -> bool:
        return all(
            math.isfinite(value)
            for value in (self.path_length, self.bifurcations, self.volume)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path_length": self.path_length,
            "bifurcations": self.bifurcations,
            "volume": self.volume,
            "skeleton_length": self.skeleton_length,
            "axon_length": self.axon_length,
            "skeleton_bifurcations": self.skeleton_bifurcations,
            "axon_bifurcations": self.axon_bifurcations,
            "skeleton_volume": self.skeleton_volume,
            "axon_volume": self.axon_volume,
            "is_defined": self.is_defined,
        }


def bifurcation_count(tree: Tree) -> int:
    """Return the number of nodes with more than one child."""
    if not isinstance(tree, Tree):
        raise TypeError("tree must be an axonal_principal_skeleton Tree")
    return int(tree.bifurcation_ids.size)


def _ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0.0 or not math.isfinite(denominator):
        return float("nan")
    value = numerator / denominator
    return float(value) if math.isfinite(value) else float("nan")


def retained_ratios(
    skeleton_tree: Tree,
    axon_tree: Tree,
) -> RetainedRatios:
    """Compute the three Table 3 retained-property ratios.

    A zero denominator (for example an unbranched complete axon) makes that
    individual ratio undefined and returns ``nan``; the other two ratios are
    still reported.
    """
    if not isinstance(skeleton_tree, Tree) or not isinstance(axon_tree, Tree):
        raise TypeError(
            "skeleton_tree and axon_tree must be axonal_principal_skeleton Trees"
        )

    skeleton_length = tree_length(skeleton_tree)
    axon_length = tree_length(axon_tree)
    skeleton_bifurcations = bifurcation_count(skeleton_tree)
    axon_bifurcations = bifurcation_count(axon_tree)
    skeleton_volume = bounding_box_volume(skeleton_tree)
    axon_volume = bounding_box_volume(axon_tree)

    return RetainedRatios(
        path_length=_ratio(skeleton_length, axon_length),
        bifurcations=_ratio(
            float(skeleton_bifurcations), float(axon_bifurcations)
        ),
        volume=_ratio(skeleton_volume, axon_volume),
        skeleton_length=float(skeleton_length),
        axon_length=float(axon_length),
        skeleton_bifurcations=skeleton_bifurcations,
        axon_bifurcations=axon_bifurcations,
        skeleton_volume=float(skeleton_volume),
        axon_volume=float(axon_volume),
    )


# Name aligned with the script and manuscript table caption.
retained_properties = retained_ratios
