"""Gao-style rule-based axon decomposition.

Reference implementation: ``Gao2_method_parallel.py`` in the manuscript code
package.  The reference chooses the primary axon manually from cell-type
annotations (IT/PT/CT rules).  This implementation replaces that manual
direction selection with the **farthest soma-to-leaf path** (tree-path
distance), which is also the primary-path rule used by Algorithm 1.

The remaining rule-based collateral selection follows the reference:

1. mark the primary path as skeleton (type 6; the soma is type 5);
2. at every non-primary subtree, mark the route to its first bifurcation and
   then continue through the straightest continuation while the angle rules
   allow it;
3. retain the *single longest* resulting first-order collateral as skeleton.

The returned object keeps the complete isolated axon, so the writer produces
the marked SWC consumed by ``CutByType(6)`` in the reference Table 2 code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..extraction.primary_path import farthest_leaf_path
from ..extraction.tree import Tree, cut_by_type
from .common import (
    BaselineConfigError,
    BaselineResult,
    children_from_parents,
    coerce_choice,
    coerce_float,
    coerce_types,
    load_yaml_mapping,
    parent_index_array,
    read_swc_if_needed,
    subtree_preorder,
    validate_type,
)

__all__ = [
    "GaoConfig",
    "GaoResult",
    "decompose_gao",
    "extract_gao_skeleton",
    "load_gao_config",
]

DEFAULT_GAO_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "baselines" / "gao.yaml"
)
CONFIG_KEYS = frozenset(
    {
        "method",
        "axon_type",
        "skeleton_type",
        "soma_type",
        "primary_path_mode",
        "angle_threshold_deg",
        "inner_angle_ratio",
        "coordinate_precision",
    }
)


@dataclass(frozen=True)
class GaoConfig:
    """Validated settings for the Gao baseline."""

    method: str = "Gao2_method"
    axon_type: int = 2
    skeleton_type: int = 6
    soma_type: int = 5
    primary_path_mode: str = "farthest"
    angle_threshold_deg: float = 45.0
    inner_angle_ratio: float = 1.7
    coordinate_precision: int = 6

    def __post_init__(self) -> None:
        method = str(self.method).strip()
        if not method:
            raise BaselineConfigError("method must be non-empty")
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "axon_type", validate_type("axon_type", self.axon_type))
        object.__setattr__(
            self, "skeleton_type", validate_type("skeleton_type", self.skeleton_type)
        )
        object.__setattr__(self, "soma_type", validate_type("soma_type", self.soma_type))
        object.__setattr__(
            self,
            "primary_path_mode",
            coerce_choice(
                "primary_path_mode",
                self.primary_path_mode,
                ("farthest",),
            ),
        )
        threshold = coerce_float("angle_threshold_deg", self.angle_threshold_deg)
        if not 0.0 <= threshold <= 180.0:
            raise BaselineConfigError("angle_threshold_deg must be in [0, 180]")
        ratio = coerce_float("inner_angle_ratio", self.inner_angle_ratio)
        if ratio <= 0.0:
            raise BaselineConfigError("inner_angle_ratio must be positive")
        precision = validate_type(
            "coordinate_precision", self.coordinate_precision
        )
        if precision > 12:
            raise BaselineConfigError("coordinate_precision must be in [0, 12]")
        object.__setattr__(self, "angle_threshold_deg", threshold)
        object.__setattr__(self, "inner_angle_ratio", ratio)
        object.__setattr__(self, "coordinate_precision", precision)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "GaoConfig":
        if values is None:
            return cls()
        if not isinstance(values, Mapping):
            raise BaselineConfigError(
                "Gao configuration must be a mapping, got "
                f"{type(values).__name__}"
            )
        unknown = sorted(set(values).difference(CONFIG_KEYS))
        if unknown:
            raise BaselineConfigError(
                "unknown Gao configuration key(s): " + ", ".join(unknown)
            )
        return cls(**{key: value for key, value in values.items() if value is not None})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# A short alias used by callers that name the result after the module.
GaoResult = BaselineResult


def load_gao_config(path: str | Path | None = None) -> GaoConfig:
    config_path = Path(path) if path is not None else DEFAULT_GAO_CONFIG_PATH
    return GaoConfig.from_mapping(
        load_yaml_mapping(config_path, "Gao baseline")
    )


def _coerce_config(
    config: GaoConfig | Mapping[str, Any] | str | Path | None,
) -> GaoConfig:
    if config is None:
        return GaoConfig()
    if isinstance(config, GaoConfig):
        return config
    if isinstance(config, Mapping):
        return GaoConfig.from_mapping(config)
    if isinstance(config, (str, Path)):
        return load_gao_config(config)
    raise TypeError(
        "config must be a GaoConfig, a mapping, a YAML path, or None"
    )


def _angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
    """Angle between two vectors in degrees; degenerate vectors behave as 0."""
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if not math.isfinite(denominator) or denominator == 0.0:
        return 0.0
    cosine = float(np.dot(first, second) / denominator)
    if not math.isfinite(cosine):
        return 0.0
    cosine = min(1.0, max(-1.0, cosine))
    return math.degrees(math.acos(cosine))


def _path_to_ancestor_excluding_ancestor(
    node: int,
    ancestor: int,
    parents: np.ndarray,
) -> list[int]:
    """Path from the child of ``ancestor`` down to ``node``.

    This mirrors ``nrn.get_path_to_parentnode``: the ancestor itself is
    excluded unless ``node`` is the ancestor, in which case it is returned.
    """
    if node == ancestor:
        return [node]
    path = [node]
    current = node
    while int(parents[current]) != ancestor:
        current = int(parents[current])
        if current < 0:
            raise ValueError(
                f"node {node} is not a descendant of node {ancestor}"
            )
        path.append(current)
    path.reverse()
    return path


def extract_gao_skeleton(
    tree: Tree | str | Path,
    config: GaoConfig | Mapping[str, Any] | str | Path | None = None,
) -> GaoResult:
    """Run the Gao rule-based baseline on one complete neuron/axon tree.

    ``tree`` may be a validated :class:`Tree` or an SWC path.  The input is
    not modified.  The returned marked SWC keeps the isolated type-2 axon.
    """
    settings = _coerce_config(config)
    source_tree = read_swc_if_needed(tree)

    if settings.axon_type is not None:
        if not bool((source_tree.types == settings.axon_type).any()):
            raise ValueError(
                f"SWC tree has no nodes of axon type {settings.axon_type}"
            )
        axon_tree = cut_by_type(source_tree, settings.axon_type)
    else:  # pragma: no cover - the config validator does not expose None
        axon_tree = source_tree

    ids = [int(value) for value in axon_tree.ids.tolist()]
    id_to_index = {node_id: index for index, node_id in enumerate(ids)}
    parents = parent_index_array(axon_tree)
    children = children_from_parents(parents)
    types = coerce_types(axon_tree, axon_tree.types.copy())
    root_index = int(np.flatnonzero(parents < 0)[0])

    # --- 1. Primary path: farthest soma-to-leaf path ---------------------
    primary_path = farthest_leaf_path(axon_tree)
    primary_indices = [id_to_index[int(node_id)] for node_id in primary_path]
    for index in primary_indices:
        types[index] = settings.skeleton_type
    # The reference marks the soma after the primary path and then writes type
    # 5; the result is the same here.
    types[root_index] = settings.soma_type

    # --- 2. First-order collateral candidates ----------------------------
    # nrn.get_skt_STid(tree, 6): skeleton nodes that have type-2 children.
    # If a skeleton node has two type-2 children, the subtree starts at that
    # node; with one type-2 child it starts at that child.
    subtree_roots: list[int] = []
    for index in range(axon_tree.n_nodes):
        if types[index] != settings.skeleton_type:
            continue
        type_two_children = [
            child
            for child in children[index]
            if types[child] == settings.axon_type
        ]
        if len(type_two_children) == 2:
            subtree_roots.append(index)
        elif len(type_two_children) == 1:
            subtree_roots.append(type_two_children[0])

    branch_type = 7
    discard_type = 0
    candidate_endnodes: list[int] = []
    for subtree_root in subtree_roots:
        order = subtree_preorder(subtree_root, children)
        bifurcation_positions = [
            position
            for position, index in enumerate(order)
            if len(children[index]) == 2
        ]
        if bifurcation_positions:
            first_bifurcation = order[bifurcation_positions[0]]
            branch_path = _path_to_ancestor_excluding_ancestor(
                first_bifurcation, subtree_root, parents
            )
            for index in branch_path:
                types[index] = branch_type
            candidate_endnodes.append(first_bifurcation)
        else:
            for index in order:
                types[index] = branch_type

    # --- 3. Follow the straightest continuation where angle rules allow ---
    for start_endnode in candidate_endnodes:
        endnode = start_endnode
        while True:
            node_children = children[endnode]
            if len(node_children) <= 1:
                break
            first_child = node_children[0]
            second_child = node_children[1]
            parent = int(parents[endnode])
            if parent < 0:
                break
            point_o = axon_tree.xyz[parent]
            point_a = axon_tree.xyz[endnode]
            point_b = axon_tree.xyz[first_child]
            point_c = axon_tree.xyz[second_child]
            vector_ao = point_a - point_o
            vector_ab = point_b - point_a
            vector_ac = point_c - point_a

            angle_oab = _angle_degrees(vector_ao, vector_ab)
            angle_bac = _angle_degrees(vector_ab, vector_ac)
            angle_oac = _angle_degrees(vector_ao, vector_ac)

            inner_b = 180.0 - angle_oab
            inner_c = 180.0 - angle_oac
            max_inner = max(inner_b, inner_c)
            min_inner = min(inner_b, inner_c)
            if min_inner == 0.0:
                ratio = math.inf
            else:
                ratio = max_inner / min_inner

            if (
                angle_bac > settings.angle_threshold_deg
                or ratio < settings.inner_angle_ratio
            ):
                types[first_child] = discard_type
                types[second_child] = discard_type
                break

            chosen = first_child if inner_b <= inner_c else second_child
            other = second_child if chosen == first_child else first_child
            types[chosen] = branch_type
            types[other] = discard_type
            endnode = chosen

    # --- 4. Longest first-order collateral --------------------------------
    branch_endnodes: list[int] = []
    for index in range(axon_tree.n_nodes):
        if types[index] != branch_type:
            continue
        child_types = [types[child] for child in children[index]]
        if not child_types or child_types == [discard_type, discard_type]:
            branch_endnodes.append(index)

    edge_lengths = np.asarray(
        [axon_tree.edge_length(node_id) for node_id in ids], dtype=np.float64
    )
    branch_lengths: list[float] = []
    for endnode in branch_endnodes:
        branch_ids = [endnode]
        current = endnode
        while types[current] != settings.skeleton_type:
            parent = int(parents[current])
            if parent < 0:
                break
            branch_ids.append(parent)
            current = parent
        # Reference convention: the sum starts at index 1, so it excludes the
        # end node's own edge and includes the skeleton ancestor's edge.  The
        # quirk is kept because it affects which collateral is selected.
        length = float(sum(edge_lengths[index] for index in branch_ids[1:]))
        branch_lengths.append(length)

    selected_ids: list[int] = []
    selected_length = 0.0
    if branch_lengths:
        best_position = 0
        best_length = branch_lengths[0]
        for position in range(1, len(branch_lengths)):
            if branch_lengths[position] > best_length:
                best_position = position
                best_length = branch_lengths[position]
        selected_endnode = branch_endnodes[best_position]
        selected_length = float(best_length)
        current = selected_endnode
        while types[current] != settings.skeleton_type:
            selected_ids.append(current)
            parent = int(parents[current])
            if parent < 0:
                break
            current = parent
        for index in selected_ids:
            types[index] = settings.skeleton_type

    # The reference reassigns the soma type after all marking.
    types[root_index] = settings.soma_type
    types = coerce_types(axon_tree, types)

    skeleton_ids = tuple(
        ids[index]
        for index in range(axon_tree.n_nodes)
        if types[index] == settings.skeleton_type
    )
    metadata: dict[str, Any] = {
        "farthest_leaf_id": int(primary_path[-1]),
        "primary_path_length_um": float(
            sum(edge_lengths[index] for index in primary_indices[1:])
        ),
        "n_primary_path_nodes": len(primary_indices),
        "n_subtree_candidates": len(subtree_roots),
        "n_collateral_endnodes": len(branch_endnodes),
        "collateral_lengths_um": branch_lengths,
        "selected_collateral_length_um": selected_length,
        "primary_path_source": "farthest_leaf",
    }

    return GaoResult(
        method=settings.method,
        tree=axon_tree,
        types=tuple(int(value) for value in types.tolist()),
        skeleton_ids=skeleton_ids,
        primary_path_ids=tuple(int(node_id) for node_id in primary_path),
        selected_branch_ids=tuple(ids[index] for index in selected_ids),
        metadata=metadata,
        config=settings.to_dict(),
        skeleton_type=settings.skeleton_type,
        coordinate_precision=settings.coordinate_precision,
    )


def decompose_gao(
    tree: Tree | str | Path,
    config: GaoConfig | Mapping[str, Any] | str | Path | None = None,
) -> GaoResult:
    """Alias of :func:`extract_gao_skeleton` using the reference method name."""
    return extract_gao_skeleton(tree, config)
