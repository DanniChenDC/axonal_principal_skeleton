"""PSValidity: structural simplicity combined with spatial discrepancy.

.. math::

    \\mathrm{PSValidity} = \\mathrm{PSSimplicity} \\cdot H(A,B).

Lower values are better.  ``evaluate_validity`` returns the scalar score plus
its components; ``ps_validity`` returns only the scalar for callers that need
one number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..extraction.tree import Tree
from .hausdorff import tree_hausdorff_distance
from .simplicity import ps_simplicity, tree_length, bounding_box_volume

__all__ = [
    "PSValidityResult",
    "ValidityResult",
    "evaluate_validity",
    "ps_validity",
    "validity",
]


@dataclass(frozen=True)
class PSValidityResult:
    """PSValidity and the intermediate values from which it is computed."""

    skeleton_length: float
    skeleton_volume: float
    ps_simplicity: float
    hausdorff: float
    ps_validity: float

    @property
    def simple(self) -> float:
        """Alias for the PSSimplicity component."""
        return self.ps_simplicity

    @property
    def is_defined(self) -> bool:
        return math.isfinite(self.ps_validity)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skeleton_length": self.skeleton_length,
            "skeleton_volume": self.skeleton_volume,
            "ps_simplicity": self.ps_simplicity,
            "hausdorff": self.hausdorff,
            "ps_validity": self.ps_validity,
            "is_defined": self.is_defined,
        }


def evaluate_validity(
    skeleton_tree: Tree,
    axon_tree: Tree,
) -> PSValidityResult:
    """Compute PSValidity and its components for a skeleton/axon pair.

    The skeleton must be a standalone tree whose edge lengths and bounding box
    describe the retained representation.  The complete axon is used only for
    the Hausdorff distance.  A zero-volume skeleton produces ``nan`` for the
    simplicity and combined components while still reporting the Hausdorff
    distance.
    """
    if not isinstance(skeleton_tree, Tree) or not isinstance(axon_tree, Tree):
        raise TypeError(
            "skeleton_tree and axon_tree must be axonal_principal_skeleton Trees"
        )
    length = tree_length(skeleton_tree)
    volume_value = bounding_box_volume(skeleton_tree)
    simplicity = ps_simplicity(skeleton_tree)
    hausdorff = tree_hausdorff_distance(skeleton_tree, axon_tree)
    combined = float(simplicity * hausdorff)
    return PSValidityResult(
        skeleton_length=float(length),
        skeleton_volume=float(volume_value),
        ps_simplicity=float(simplicity),
        hausdorff=float(hausdorff),
        ps_validity=combined,
    )


def ps_validity(skeleton_tree: Tree, axon_tree: Tree) -> float:
    """Return the scalar PSValidity score."""
    return evaluate_validity(skeleton_tree, axon_tree).ps_validity


# Short aliases for callers that treat validity as a single metric.
ValidityResult = PSValidityResult
validity = ps_validity
