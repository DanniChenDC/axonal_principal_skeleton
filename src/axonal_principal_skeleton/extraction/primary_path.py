"""Farthest-leaf paths and the density-truncated primary path.

The primary-path stage of Algorithm 1 is:

1. find the leaf maximizing tree-path distance from the soma (or from the
   supplied subtree root);
2. collect the bifurcations on that path from leaf toward soma;
3. estimate a baseline-subtracted KDE at their landmark positions;
4. truncate at the last qualifying bifurcation when at least two qualify.

The implementation is iterative throughout, so long axonal chains do not hit
Python's recursion limit.  It also works on a rooted subtree without copying
the tree: the candidate path starts at the supplied ``root_id`` rather than at
the soma.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import numpy as np

from .density import (
    DensityProfile,
    compute_density_profile,
    cutoff_bifurcation,
)
from .tree import Tree

__all__ = [
    "PrimaryPathResult",
    "bifurcations_on_path",
    "extract_primary_path",
    "farthest_leaf_path",
    "find_farthest_leaf",
    "initial_path_ids",
]


@dataclass(frozen=True)
class PrimaryPathResult:
    """All intermediate values of one primary-path extraction.

    ``bifurcation_ids`` and ``density_profile.positions`` are ordered from the
    farthest leaf toward the soma, matching the manuscript.  ``path_ids`` is
    ordered from the path root toward the retained endpoint (the cutoff node),
    i.e. the final primary path is always a root-to-node prefix.
    """

    root_id: int
    farthest_leaf_id: int
    initial_path_ids: tuple[int, ...]
    initial_length: float
    bifurcation_ids: tuple[int, ...]
    density_profile: DensityProfile | None
    qualifying_bifurcation_ids: tuple[int, ...]
    cutoff_id: int
    path_ids: tuple[int, ...]
    path_length: float
    truncated: bool
    fallback_reason: str = ""

    @property
    def farthest_leaf_path_ids(self) -> tuple[int, ...]:
        return self.initial_path_ids

    @property
    def initial_path(self) -> tuple[int, ...]:
        return self.initial_path_ids

    @property
    def primary_path(self) -> tuple[int, ...]:
        return self.path_ids

    @property
    def primary_path_ids(self) -> tuple[int, ...]:
        return self.path_ids

    @property
    def bifurcations(self) -> tuple[int, ...]:
        return self.bifurcation_ids

    @property
    def density(self) -> DensityProfile | None:
        return self.density_profile

    @property
    def length(self) -> float:
        return self.path_length

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable description of every step."""
        return {
            "root_id": self.root_id,
            "farthest_leaf_id": self.farthest_leaf_id,
            "initial_path_ids": list(self.initial_path_ids),
            "initial_length_um": self.initial_length,
            "bifurcation_ids_leaf_to_soma": list(self.bifurcation_ids),
            "density": (
                None if self.density_profile is None else self.density_profile.to_dict()
            ),
            "qualifying_bifurcation_ids": list(self.qualifying_bifurcation_ids),
            "cutoff_id": self.cutoff_id,
            "path_ids": list(self.path_ids),
            "path_length_um": self.path_length,
            "truncated": self.truncated,
            "fallback_reason": self.fallback_reason,
        }


def _path_to_ancestor(tree: Tree, node_id: int, ancestor_id: int) -> tuple[int, ...]:
    """Return identifiers from ``ancestor_id`` down to ``node_id``."""
    if ancestor_id == node_id:
        tree.node(node_id)  # validate the identifier
        return (int(node_id),)
    path: list[int] = []
    current = tree.node(node_id)
    while current is not None:
        if current.id == ancestor_id:
            path.append(current.id)
            path.reverse()
            return tuple(path)
        path.append(current.id)
        current = current.parent()
    raise ValueError(
        f"node {node_id} is not a descendant of node {ancestor_id}"
    )


def _path_length(tree: Tree, path_ids: Sequence[int]) -> float:
    """Sum edges along a root-to-node path, excluding the root's parent edge."""
    return float(sum(tree.edge_length(node_id) for node_id in path_ids[1:]))


def _iter_descendant_leaves(tree: Tree, root_id: int) -> Iterator[int]:
    """Yield leaf identifiers under ``root_id`` in deterministic child order."""
    stack = [int(root_id)]
    while stack:
        current_id = stack.pop()
        children = tree.children(current_id)
        if not children:
            yield int(current_id)
        else:
            for child in reversed(children):
                stack.append(child.id)


def _as_root_id(tree: Tree, root_id: int | None) -> int:
    resolved = tree.root_id if root_id is None else int(root_id)
    tree.node(resolved)
    return resolved


def find_farthest_leaf(tree: Tree, root_id: int | None = None) -> int:
    """Return the leaf farthest from ``root_id`` by tree-path distance.

    When ``root_id`` is omitted, the soma/root of the tree is used.  Ties are
    resolved by the caller-visible leaf order (SWC file order for a whole tree,
    depth-first child order inside a subtree).
    """
    root = _as_root_id(tree, root_id)
    if root == tree.root_id:
        leaf_ids = [leaf.id for leaf in tree.leaves]
    else:
        leaf_ids = list(_iter_descendant_leaves(tree, root))
    if not leaf_ids:
        raise ValueError(f"node {root} has no descendant leaves")

    root_distance = tree.distance_to_root(root)
    best_leaf = leaf_ids[0]
    best_distance = tree.distance_to_root(best_leaf) - root_distance
    for leaf_id in leaf_ids[1:]:
        distance = tree.distance_to_root(leaf_id) - root_distance
        if distance > best_distance:
            best_leaf = leaf_id
            best_distance = distance
    return int(best_leaf)


def farthest_leaf_path(tree: Tree, root_id: int | None = None) -> tuple[int, ...]:
    """Return the root-to-farthest-leaf identifier path."""
    root = _as_root_id(tree, root_id)
    leaf = find_farthest_leaf(tree, root)
    return _path_to_ancestor(tree, leaf, root)


# A descriptive alias; ``primary_path.initial_path_ids`` is the result form.
def initial_path_ids(tree: Tree, root_id: int | None = None) -> tuple[int, ...]:
    """Return the untrimmed root-to-farthest-leaf path."""
    return farthest_leaf_path(tree, root_id=root_id)


def bifurcations_on_path(
    tree: Tree, path_ids: Sequence[int]
) -> tuple[int, ...]:
    """Return bifurcations on a root-to-leaf path, ordered leaf toward soma.

    A bifurcation is any node with more than one child, including a root or
    subtree root when it branches.  Supporting multifurcations here mirrors the
    tree model and does not change binary-SWC behaviour.
    """
    path = tuple(int(node_id) for node_id in path_ids)
    # Validate all identifiers and detect malformed path sequences early.
    for node_id in path:
        tree.node(node_id)
    return tuple(
        node_id
        for node_id in reversed(path)
        if len(tree.children(node_id)) > 1
    )


def _landmark_positions(
    tree: Tree,
    farthest_leaf_id: int,
    bifurcation_ids: Sequence[int],
) -> np.ndarray:
    """Cumulative Euclidean landmark separations from leaf toward soma."""
    landmarks = [farthest_leaf_id, *[int(node_id) for node_id in bifurcation_ids]]
    xyz = [tree.node(node_id).xyz() for node_id in landmarks]
    separations = [
        float(np.linalg.norm(xyz[index + 1] - xyz[index]))
        for index in range(len(xyz) - 1)
    ]
    return np.cumsum(np.asarray(separations, dtype=np.float64))


def _validate_tau_factor(tau_factor: float) -> float:
    if isinstance(tau_factor, bool):
        raise ValueError("tau_factor must be a finite number in (0, 1]")
    try:
        value = float(tau_factor)
    except (TypeError, ValueError) as exc:
        raise ValueError("tau_factor must be a finite number in (0, 1]") from exc
    if not np.isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError("tau_factor must be a finite number in (0, 1]")
    return value


def _validate_fraction(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number in [0, 1]") from exc
    if not np.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return number


def extract_primary_path(
    tree: Tree,
    root_id: int | None = None,
    *,
    tau_factor: float = 0.8,
    primary_fallback_fraction: float = 0.5,
    terminal_density_guard: bool = True,
) -> PrimaryPathResult:
    """Extract the primary path according to Algorithm 1.

    Parameters
    ----------
    tree:
        Validated project tree.
    root_id:
        Soma for the whole axon, or the root of an attached subtree.  The
        returned paths start at this node; no edge above it is included.
    tau_factor:
        KDE cutoff multiplier, normally read from ``ExtractionConfig``.
    primary_fallback_fraction:
        Reference-workflow safeguard.  If the density-truncated path retains
        at most this fraction of the initial longest path, the initial path is
        kept instead.  Set to ``0`` to disable this ratio check.
    terminal_density_guard:
        When true (the reference default), retain the initial path if the
        soma-most path bifurcation qualifies.  This prevents a proximal dense
        cluster from collapsing the primary path.  Set false for the literal
        Algorithm 1 pseudocode behaviour.

    The initial path is always retained when there are fewer than two
    bifurcations or fewer than two bifurcations above the density threshold.
    Those cases are reported through ``fallback_reason`` instead of being
    silently hidden.
    """
    tau = _validate_tau_factor(tau_factor)
    fallback_fraction = _validate_fraction(
        "primary_fallback_fraction", primary_fallback_fraction
    )
    if not isinstance(terminal_density_guard, bool):
        raise ValueError("terminal_density_guard must be true or false")
    root = _as_root_id(tree, root_id)
    initial_path = farthest_leaf_path(tree, root_id=root)
    far_leaf = int(initial_path[-1])
    bifs = bifurcations_on_path(tree, initial_path)
    initial_length = _path_length(tree, initial_path)

    profile: DensityProfile | None = None
    qualifying_ids: tuple[int, ...] = ()
    cutoff_id = far_leaf
    fallback_reason = ""

    if len(bifs) < 2:
        fallback_reason = (
            "no_bifurcations_on_initial_path"
            if not bifs
            else "fewer_than_two_bifurcations"
        )
    else:
        positions = _landmark_positions(tree, far_leaf, bifs)
        profile = compute_density_profile(positions, tau_factor=tau)
        qualifying_ids = tuple(
            bifs[int(index)] for index in profile.qualifying_indices
        )
        selected = cutoff_bifurcation(profile, bifs, min_qualifying=2)
        if selected is None:
            fallback_reason = (
                "degenerate_kde"
                if profile.is_degenerate
                else "fewer_than_two_qualifying_bifurcations"
            )
        elif (
            terminal_density_guard
            and profile.qualifying_indices[-1] == len(bifs) - 1
        ):
            # The highest-density region reaches the soma-most bifurcation:
            # truncating there would remove almost the whole path.  This guard
            # is present in the reference extraction workflow.
            fallback_reason = "terminal_bifurcation_qualifies"
        else:
            cutoff_id = int(selected)

    primary_path = _path_to_ancestor(tree, cutoff_id, root)
    path_length = _path_length(tree, primary_path)

    if (
        cutoff_id != far_leaf
        and initial_length > 0.0
        and fallback_fraction > 0.0
        and (path_length / initial_length) <= fallback_fraction
    ):
        cutoff_id = far_leaf
        primary_path = initial_path
        path_length = initial_length
        fallback_reason = "below_primary_fallback_fraction"

    return PrimaryPathResult(
        root_id=root,
        farthest_leaf_id=far_leaf,
        initial_path_ids=tuple(int(node_id) for node_id in initial_path),
        initial_length=float(initial_length),
        bifurcation_ids=bifs,
        density_profile=profile,
        qualifying_bifurcation_ids=qualifying_ids,
        cutoff_id=int(cutoff_id),
        path_ids=tuple(int(node_id) for node_id in primary_path),
        path_length=float(path_length),
        truncated=bool(cutoff_id != far_leaf),
        fallback_reason=fallback_reason,
    )
