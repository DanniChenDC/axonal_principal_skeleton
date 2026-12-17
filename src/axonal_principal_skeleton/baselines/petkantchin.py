"""Petkantchin/Markram-style leaf-clustering axon decomposition.

Reference implementation: ``acced_Markram_method_parallel.py`` in the
manuscript code package, run with ``radius_parameter = [300, 1000]``.  The
method clusters axon tips whose Euclidean separation is at most the sphere
radius and whose root-path separation is at most the maximum path distance.
For every resulting tip cluster, the shared soma-rooted path is retained.

Two reference details are kept by default because they materially affect the
Table 2 result:

* when an axon has more than 30 tips, only every eighth tip is used for
  pairing; and
* the reference path-distance loop sums the first ``m - 1`` whole-tree edge
  lengths (where ``m`` is the number of nodes below the LCA) by using its loop
  counter as an edge-list index rather than the path's node identifiers.
  ``path_distance_mode: reference`` reproduces that convention and
  ``path_distance_mode: true`` uses the exact tree-path distance.

The output is the marked complete axon, like the other baselines.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..extraction.tree import Tree, cut_by_type
from .common import (
    BaselineConfigError,
    BaselineResult,
    children_from_parents,
    coerce_choice,
    coerce_float,
    coerce_int,
    coerce_types,
    load_yaml_mapping,
    parent_index_array,
    read_swc_if_needed,
    sort_nodes_like_swcgeom,
    validate_type,
)

__all__ = [
    "PetkantchinConfig",
    "PetkantchinResult",
    "decompose_markram",
    "decompose_petkantchin",
    "extract_petkantchin_skeleton",
    "load_petkantchin_config",
]

DEFAULT_PETKANTCHIN_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "baselines" / "petkantchin.yaml"
)
CONFIG_KEYS = frozenset(
    {
        "method",
        "axon_type",
        "skeleton_type",
        "soma_type",
        "sphere_radius",
        "max_path_distance",
        "leaf_subsample_threshold",
        "leaf_subsample_stride",
        "path_distance_mode",
        "include_singleton_clusters",
        "sort_nodes",
        "coordinate_precision",
    }
)


@dataclass(frozen=True)
class PetkantchinConfig:
    """Validated settings for the Petkantchin/Markram baseline."""

    method: str = "Markram_method"
    axon_type: int = 2
    skeleton_type: int = 6
    soma_type: int = 5
    sphere_radius: float = 300.0
    max_path_distance: float = 1000.0
    leaf_subsample_threshold: int = 30
    leaf_subsample_stride: int = 8
    path_distance_mode: str = "reference"
    include_singleton_clusters: bool = True
    # The full-pipeline reference variant (acced_Markram_method_parallel.py)
    # loads its input without sort_nodes=True.
    sort_nodes: bool = False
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
        sphere = coerce_float("sphere_radius", self.sphere_radius)
        if sphere <= 0.0:
            raise BaselineConfigError("sphere_radius must be positive")
        max_path = coerce_float("max_path_distance", self.max_path_distance)
        if max_path <= 0.0:
            raise BaselineConfigError("max_path_distance must be positive")
        threshold = coerce_int(
            "leaf_subsample_threshold", self.leaf_subsample_threshold
        )
        if threshold < 0:
            raise BaselineConfigError("leaf_subsample_threshold must be non-negative")
        stride = coerce_int("leaf_subsample_stride", self.leaf_subsample_stride)
        if stride < 1:
            raise BaselineConfigError("leaf_subsample_stride must be at least 1")
        mode = coerce_choice(
            "path_distance_mode",
            self.path_distance_mode,
            ("reference", "true"),
        )
        if not isinstance(self.include_singleton_clusters, bool):
            raise BaselineConfigError(
                "include_singleton_clusters must be true or false"
            )
        if not isinstance(self.sort_nodes, bool):
            raise BaselineConfigError("sort_nodes must be true or false")
        precision = validate_type(
            "coordinate_precision", self.coordinate_precision
        )
        if precision > 12:
            raise BaselineConfigError("coordinate_precision must be in [0, 12]")
        object.__setattr__(self, "sphere_radius", sphere)
        object.__setattr__(self, "max_path_distance", max_path)
        object.__setattr__(self, "leaf_subsample_threshold", threshold)
        object.__setattr__(self, "leaf_subsample_stride", stride)
        object.__setattr__(self, "path_distance_mode", mode)
        object.__setattr__(self, "coordinate_precision", precision)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "PetkantchinConfig":
        if values is None:
            return cls()
        if not isinstance(values, Mapping):
            raise BaselineConfigError(
                "Petkantchin configuration must be a mapping, got "
                f"{type(values).__name__}"
            )
        unknown = sorted(set(values).difference(CONFIG_KEYS))
        if unknown:
            raise BaselineConfigError(
                "unknown Petkantchin configuration key(s): " + ", ".join(unknown)
            )
        return cls(**{key: value for key, value in values.items() if value is not None})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PetkantchinResult = BaselineResult


def load_petkantchin_config(path: str | Path | None = None) -> PetkantchinConfig:
    config_path = (
        Path(path) if path is not None else DEFAULT_PETKANTCHIN_CONFIG_PATH
    )
    return PetkantchinConfig.from_mapping(
        load_yaml_mapping(config_path, "Petkantchin baseline")
    )


def _coerce_config(
    config: PetkantchinConfig | Mapping[str, Any] | str | Path | None,
) -> PetkantchinConfig:
    if config is None:
        return PetkantchinConfig()
    if isinstance(config, PetkantchinConfig):
        return config
    if isinstance(config, Mapping):
        return PetkantchinConfig.from_mapping(config)
    if isinstance(config, (str, Path)):
        return load_petkantchin_config(config)
    raise TypeError(
        "config must be a PetkantchinConfig, a mapping, a YAML path, or None"
    )


def _depth_array(
    parents: np.ndarray, children: tuple[tuple[int, ...], ...]
) -> np.ndarray:
    depth = np.zeros(len(parents), dtype=np.int64)
    root = int(np.flatnonzero(parents < 0)[0])
    stack = [root]
    while stack:
        index = stack.pop()
        for child in children[index]:
            depth[child] = depth[index] + 1
            stack.append(child)
    return depth


def _binary_lifting(parents: np.ndarray) -> np.ndarray:
    levels = max(1, int(len(parents)).bit_length())
    table = np.empty((levels, len(parents)), dtype=np.int64)
    table[0] = parents
    for level in range(1, levels):
        previous = table[level - 1]
        # -1 stays -1; only valid positions are indexed.
        valid = previous >= 0
        row = np.full(len(parents), -1, dtype=np.int64)
        row[valid] = table[level - 1][previous[valid]]
        table[level] = row
    return table


def _lift(node: int, steps: int, table: np.ndarray) -> int:
    current = int(node)
    level = 0
    while steps > 0 and current >= 0:
        if steps & 1:
            current = int(table[level][current])
        steps >>= 1
        level += 1
    return current


def _lca(first: int, second: int, depth: np.ndarray, table: np.ndarray) -> int:
    left = int(first)
    right = int(second)
    if depth[left] < depth[right]:
        left, right = right, left
    left = _lift(left, int(depth[left] - depth[right]), table)
    if left == right:
        return left
    for level in range(table.shape[0] - 1, -1, -1):
        left_parent = int(table[level][left])
        right_parent = int(table[level][right])
        if left_parent != right_parent:
            left = left_parent
            right = right_parent
    return int(table[0][left])


def _union_find_groups(
    count: int, pairs: list[tuple[int, int]]
) -> list[list[int]]:
    roots = list(range(count))

    def find(index: int) -> int:
        root = index
        while roots[root] != root:
            root = roots[root]
        while roots[index] != index:
            parent = roots[index]
            roots[index] = root
            index = parent
        return root

    for first, second in pairs:
        root_first = find(first)
        root_second = find(second)
        if root_first != root_second:
            # Union by index keeps the grouping deterministic.
            if root_first < root_second:
                roots[root_second] = root_first
            else:
                roots[root_first] = root_second
    groups: dict[int, list[int]] = {}
    for index in range(count):
        groups.setdefault(find(index), []).append(index)
    return [groups[key] for key in sorted(groups)]


def extract_petkantchin_skeleton(
    tree: Tree | str | Path,
    config: PetkantchinConfig | Mapping[str, Any] | str | Path | None = None,
) -> PetkantchinResult:
    """Run the Petkantchin/Markram baseline on one complete neuron/axon tree."""
    settings = _coerce_config(config)
    source_tree = read_swc_if_needed(tree)
    if settings.sort_nodes:
        source_tree = sort_nodes_like_swcgeom(source_tree)
    if not bool((source_tree.types == settings.axon_type).any()):
        raise ValueError(
            f"SWC tree has no nodes of axon type {settings.axon_type}"
        )
    axon_tree = cut_by_type(source_tree, settings.axon_type)

    ids = [int(value) for value in axon_tree.ids.tolist()]
    parents = parent_index_array(axon_tree)
    children = children_from_parents(parents)
    types = coerce_types(axon_tree, axon_tree.types.copy())
    root_index = int(np.flatnonzero(parents < 0)[0])
    n_nodes = axon_tree.n_nodes

    # swcgeom stores coordinates as float32; the reference distances and
    # branches are computed from those values.
    coordinates = np.asarray(axon_tree.xyz, dtype=np.float32).astype(np.float64)
    edge_lengths = np.zeros(n_nodes, dtype=np.float64)
    for index in range(n_nodes):
        parent = int(parents[index])
        if parent >= 0:
            edge_lengths[index] = float(
                np.linalg.norm(coordinates[index] - coordinates[parent])
            )
    # Root distances for the corrected path-distance mode.
    root_distance = np.zeros(n_nodes, dtype=np.float64)
    depth = _depth_array(parents, children)
    order = np.argsort(depth, kind="stable")
    for index in order.tolist():
        parent = int(parents[index])
        if parent >= 0:
            root_distance[index] = root_distance[parent] + edge_lengths[index]
    table = _binary_lifting(parents)
    # The reference loop sums edge_lengths[1:m] using the loop counter as the
    # edge-list index, independently of which nodes lie on the leaf path.
    edge_prefix = np.cumsum(edge_lengths)

    all_leaves = [
        index for index in range(n_nodes) if len(children[index]) == 0
    ]
    if len(all_leaves) > settings.leaf_subsample_threshold:
        leaves = all_leaves[:: settings.leaf_subsample_stride]
    else:
        leaves = all_leaves

    candidate_pairs: list[tuple[int, int]] = []
    path_pairs: list[tuple[int, int]] = []
    if len(leaves) >= 2:
        leaf_coords = coordinates[np.asarray(leaves, dtype=np.int64)]
        differences = leaf_coords[:, None, :] - leaf_coords[None, :, :]
        distances = np.sqrt(np.sum(differences * differences, axis=2))
        rows, columns = np.triu_indices(len(leaves), k=1)
        near = np.flatnonzero(
            distances[rows, columns] <= settings.sphere_radius
        )
        for position in near.tolist():
            i = int(rows[position])
            j = int(columns[position])
            leaf_first = leaves[i]
            leaf_second = leaves[j]
            candidate_pairs.append((i, j))
            lca = _lca(leaf_first, leaf_second, depth, table)
            if settings.path_distance_mode == "true":
                path_distance = (
                    root_distance[leaf_first]
                    + root_distance[leaf_second]
                    - 2.0 * root_distance[lca]
                )
            else:
                # Reference convention: for each side, sum edge_lengths[1]
                # through edge_lengths[m-1], where m is the number of nodes
                # after the LCA.  The original loop uses its counter as the
                # index into the whole-tree edge list.
                first_count = int(
                    depth[leaf_first] - depth[lca]
                )
                second_count = int(
                    depth[leaf_second] - depth[lca]
                )
                path_distance = (
                    edge_prefix[first_count - 1]
                    + edge_prefix[second_count - 1]
                )
            path_distance = round(float(path_distance), 2)
            if path_distance <= settings.max_path_distance:
                path_pairs.append((i, j))

    groups = _union_find_groups(len(leaves), path_pairs)
    for group in groups:
        if not settings.include_singleton_clusters and len(group) < 2:
            continue
        members = [leaves[position] for position in group]
        shared = members[0]
        for member in members[1:]:
            shared = _lca(shared, member, depth, table)
        # The reference marks the intersection of root-to-tip paths.  The
        # root itself is finally left as the soma type.
        current = shared
        while current >= 0 and current != root_index:
            types[current] = settings.skeleton_type
            current = int(parents[current])
    types[root_index] = settings.soma_type
    types = coerce_types(axon_tree, types)

    skeleton_ids = tuple(
        ids[index]
        for index in range(n_nodes)
        if types[index] == settings.skeleton_type
    )
    metadata: dict[str, Any] = {
        "n_leaves_total": len(all_leaves),
        "n_leaves_used": len(leaves),
        "n_leaf_pairs_within_sphere": len(candidate_pairs),
        "n_leaf_pairs_within_path_distance": len(path_pairs),
        "n_clusters": len(groups),
        "n_shared_paths": len(groups),
        "path_distance_mode": settings.path_distance_mode,
        "leaf_subsampled": len(leaves) < len(all_leaves),
        "leaf_subsample_threshold": settings.leaf_subsample_threshold,
        "leaf_subsample_stride": settings.leaf_subsample_stride,
        "include_singleton_clusters": settings.include_singleton_clusters,
    }
    return PetkantchinResult(
        method=settings.method,
        tree=axon_tree,
        types=tuple(int(value) for value in types.tolist()),
        skeleton_ids=skeleton_ids,
        primary_path_ids=(),
        selected_branch_ids=(),
        metadata=metadata,
        config=settings.to_dict(),
        skeleton_type=settings.skeleton_type,
        coordinate_precision=settings.coordinate_precision,
    )


def decompose_petkantchin(
    tree: Tree | str | Path,
    config: PetkantchinConfig | Mapping[str, Any] | str | Path | None = None,
) -> PetkantchinResult:
    """Alias of :func:`extract_petkantchin_skeleton`."""
    return extract_petkantchin_skeleton(tree, config)


def decompose_markram(
    tree: Tree | str | Path,
    config: PetkantchinConfig | Mapping[str, Any] | str | Path | None = None,
) -> PetkantchinResult:
    """Alias using the method key used by the reference code and metric tables."""
    return extract_petkantchin_skeleton(tree, config)
