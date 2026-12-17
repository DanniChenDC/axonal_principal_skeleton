"""Liu/AutoArbor-style spectral-clustering axon decomposition.

Reference implementation: ``Liu_method_parallel.py`` (AutoArbor_M3) in the
manuscript code package.  The method works on a compressed version of the
axon containing only the root, branch points, and tips.  An affinity matrix is
built in which parent-child pairs have affinity ``exp(-d/100)`` and all other
pairs have affinity ``min(exp(-d), 1e-4)``.  Spectral clustering is evaluated
for 2..10 clusters; the partition with the smallest mean within-cluster
standard deviation is kept.  For each cluster, the shared soma-rooted path is
marked as skeleton.

The reference extraction of the compressed tree drops the last node added by
its leaf-by-leaf construction (an off-by-one in the reference).  The default
configuration keeps that behavior so baseline results match the reference
Table 2 workflow; set ``drop_last_simplified_node: false`` for the corrected
variant.
"""

from __future__ import annotations

import math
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
    "LiuConfig",
    "LiuResult",
    "adaptive_spectral_clustering",
    "build_simplified_nodes",
    "decompose_liu",
    "extract_liu_skeleton",
    "load_liu_config",
]

DEFAULT_LIU_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "baselines" / "liu.yaml"
)
CONFIG_KEYS = frozenset(
    {
        "method",
        "axon_type",
        "skeleton_type",
        "soma_type",
        "min_clusters",
        "max_clusters",
        "parent_affinity_scale_um",
        "affinity_threshold",
        "random_state",
        "drop_last_simplified_node",
        "spectral_embedding_mode",
        "kmeans_n_init",
        "sort_nodes",
        "coordinate_precision",
    }
)


@dataclass(frozen=True)
class LiuConfig:
    """Validated settings for the Liu baseline."""

    method: str = "Liu_method"
    axon_type: int = 2
    skeleton_type: int = 6
    soma_type: int = 5
    min_clusters: int = 2
    max_clusters: int = 10
    parent_affinity_scale_um: float = 100.0
    affinity_threshold: float = 0.0001
    random_state: int = 0
    drop_last_simplified_node: bool = True
    spectral_embedding_mode: str = "reference"
    kmeans_n_init: int = 10
    sort_nodes: bool = True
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
        min_clusters = coerce_int("min_clusters", self.min_clusters)
        max_clusters = coerce_int("max_clusters", self.max_clusters)
        if min_clusters < 2:
            raise BaselineConfigError("min_clusters must be at least 2")
        if max_clusters < min_clusters:
            raise BaselineConfigError(
                "max_clusters must be greater than or equal to min_clusters"
            )
        scale = coerce_float(
            "parent_affinity_scale_um", self.parent_affinity_scale_um
        )
        if scale <= 0.0:
            raise BaselineConfigError("parent_affinity_scale_um must be positive")
        threshold = coerce_float("affinity_threshold", self.affinity_threshold)
        if not 0.0 < threshold <= 1.0:
            raise BaselineConfigError("affinity_threshold must be in (0, 1]")
        random_state = coerce_int("random_state", self.random_state)
        if not isinstance(self.drop_last_simplified_node, bool):
            raise BaselineConfigError(
                "drop_last_simplified_node must be true or false"
            )
        embedding_mode = str(self.spectral_embedding_mode).strip()
        if embedding_mode not in {"reference", "dense_reuse"}:
            raise BaselineConfigError(
                "spectral_embedding_mode must be 'reference' or 'dense_reuse'"
            )
        if not isinstance(self.sort_nodes, bool):
            raise BaselineConfigError("sort_nodes must be true or false")
        kmeans_n_init = coerce_int("kmeans_n_init", self.kmeans_n_init)
        if kmeans_n_init < 1:
            raise BaselineConfigError("kmeans_n_init must be at least 1")
        precision = validate_type(
            "coordinate_precision", self.coordinate_precision
        )
        if precision > 12:
            raise BaselineConfigError("coordinate_precision must be in [0, 12]")
        object.__setattr__(self, "min_clusters", min_clusters)
        object.__setattr__(self, "max_clusters", max_clusters)
        object.__setattr__(self, "parent_affinity_scale_um", scale)
        object.__setattr__(self, "affinity_threshold", threshold)
        object.__setattr__(self, "random_state", random_state)
        object.__setattr__(self, "spectral_embedding_mode", embedding_mode)
        object.__setattr__(self, "kmeans_n_init", kmeans_n_init)
        object.__setattr__(self, "coordinate_precision", precision)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "LiuConfig":
        if values is None:
            return cls()
        if not isinstance(values, Mapping):
            raise BaselineConfigError(
                "Liu configuration must be a mapping, got "
                f"{type(values).__name__}"
            )
        unknown = sorted(set(values).difference(CONFIG_KEYS))
        if unknown:
            raise BaselineConfigError(
                "unknown Liu configuration key(s): " + ", ".join(unknown)
            )
        return cls(**{key: value for key, value in values.items() if value is not None})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


LiuResult = BaselineResult


def load_liu_config(path: str | Path | None = None) -> LiuConfig:
    config_path = Path(path) if path is not None else DEFAULT_LIU_CONFIG_PATH
    return LiuConfig.from_mapping(
        load_yaml_mapping(config_path, "Liu baseline")
    )


def _coerce_config(
    config: LiuConfig | Mapping[str, Any] | str | Path | None,
) -> LiuConfig:
    if config is None:
        return LiuConfig()
    if isinstance(config, LiuConfig):
        return config
    if isinstance(config, Mapping):
        return LiuConfig.from_mapping(config)
    if isinstance(config, (str, Path)):
        return load_liu_config(config)
    raise TypeError("config must be a LiuConfig, a mapping, a YAML path, or None")


def build_simplified_nodes(
    tree: Tree,
    *,
    include_root: bool = True,
    drop_last: bool = True,
    parents: np.ndarray | None = None,
    children: tuple[tuple[int, ...], ...] | None = None,
    leaf_indices: list[int] | None = None,
) -> tuple[int, ...]:
    """Return the node positions kept by the reference AutoArbor reduction.

    The reference builds the set in leaf order, adding each leaf and the
    branch ancestors along its root path, and then (through an off-by-one in
    ``Tree(max(idx))``) drops the last node that was added.  Root, binary
    branch points, and tips remain.  Returned positions are sorted by storage
    order, matching the reference's sorted SWC ids.
    """
    if parents is None:
        parents = parent_index_array(tree)
    if children is None:
        children = children_from_parents(parents)
    if leaf_indices is None:
        mapping = {int(node_id): index for index, node_id in enumerate(tree.ids.tolist())}
        leaf_indices = [
            mapping[int(node_id)] for node_id in tree.leaf_ids.tolist()
        ]
    root_index = int(np.flatnonzero(parents < 0)[0])
    added: list[int] = []
    added_set: set[int] = set()

    def add(index: int) -> None:
        if index not in added_set:
            added_set.add(index)
            added.append(index)

    if include_root:
        add(root_index)
    for leaf_index in leaf_indices:
        branch_ancestors: list[int] = []
        current = leaf_index
        while current >= 0:
            if len(children[current]) == 2:
                branch_ancestors.append(current)
            current = int(parents[current])
        path_nodes = [leaf_index, *branch_ancestors]
        for index in path_nodes[:-1]:
            add(index)
        add(path_nodes[-1])

    kept = added[:-1] if drop_last and added else list(added)
    if not include_root:
        kept = [index for index in kept if index != root_index]
    return tuple(sorted(kept))


def _parent_affinity_index(
    nodes: tuple[int, ...],
    parents: np.ndarray,
) -> np.ndarray:
    """Nearest kept ancestor for every kept node, as a position in ``nodes``."""
    position = {index: offset for offset, index in enumerate(nodes)}
    result = np.full(len(nodes), -1, dtype=np.int64)
    for offset, index in enumerate(nodes):
        current = int(parents[index])
        while current >= 0 and current not in position:
            current = int(parents[current])
        if current >= 0:
            result[offset] = position[current]
    return result


def _affinity_matrix(
    coords: np.ndarray,
    parent_positions: np.ndarray,
    *,
    parent_scale: float,
    threshold: float,
) -> np.ndarray:
    """Reference affinity: strong parent links, weak all-pairs links."""
    differences = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(differences * differences, axis=2))
    affinity = np.minimum(np.exp(-distances), threshold)
    for index, parent in enumerate(parent_positions.tolist()):
        # The reference skips root (id 1) and children of the root.
        if parent < 1:
            continue
        strong = math.exp(-float(distances[index, parent]) / parent_scale)
        if strong >= threshold:
            affinity[index, parent] = strong
            affinity[parent, index] = strong
    return affinity


def _cluster_score(
    coords: np.ndarray, labels: np.ndarray, n_clusters: int
) -> float:
    score = 0.0
    for cluster in range(n_clusters):
        members = labels == cluster
        cluster_std = np.std(
            coords[members, :],
            axis=0,
            dtype=np.float64,
        )
        score += float(np.linalg.norm(cluster_std))
    return score / float(n_clusters)


def _dense_spectral_embedding(affinity: np.ndarray, n_components: int) -> np.ndarray:
    """One dense normalized-Laplacian eigendecomposition for all cluster counts.

    The eigenvectors are the same normalized-Laplacian solution used by
    ``sklearn.cluster.SpectralClustering(affinity='precomputed',
    eigen_solver='arpack')``; this helper solves the eigenproblem once instead
    of once per candidate cluster count.  It is the optional accelerated mode.
    """
    from scipy.linalg import eigh
    from scipy.sparse.csgraph import laplacian as csgraph_laplacian

    laplacian, diagonal = csgraph_laplacian(
        affinity, normed=True, return_diag=True
    )
    # sklearn's ARPACK path sets the normalized Laplacian diagonal to 1
    # before solving the eigenproblem.
    np.fill_diagonal(laplacian, 1.0)
    _, vectors = eigh(laplacian)
    embedding = vectors[:, :n_components] / diagonal[:, None]
    # sklearn's deterministic sign convention keeps the largest-magnitude
    # entry of every eigenvector positive.
    max_abs = np.argmax(np.abs(embedding), axis=0)
    signs = np.sign(embedding[max_abs, np.arange(embedding.shape[1])])
    signs[signs == 0] = 1.0
    embedding *= signs[None, :]
    return embedding


def adaptive_spectral_clustering(
    coords: np.ndarray,
    parent_positions: np.ndarray,
    *,
    min_clusters: int = 2,
    max_clusters: int = 10,
    parent_scale: float = 100.0,
    threshold: float = 0.0001,
    random_state: int = 0,
    embedding_mode: str = "reference",
    kmeans_n_init: int = 10,
) -> tuple[np.ndarray, int, float] | None:
    """Run the reference adaptive spectral clustering.

    ``embedding_mode='reference'`` calls scikit-learn's ``SpectralClustering``
    once for every cluster count, exactly like the reference code.
    ``embedding_mode='dense_reuse'`` computes one dense eigen-decomposition and
    reuses its first eigenvectors for every cluster count; this is much faster
    on large batches but can occasionally select a different cluster count.
    Both modes use the same affinity matrix, score, and fallback rule.

    Returns ``(labels, best_n_clusters, best_score)`` or ``None``.  The
    reference aborts the whole cluster-count search if any ``fit`` fails
    (for example when there are fewer samples than clusters); that behavior
    is preserved because it affects the fallback rule.
    """
    if embedding_mode not in {"reference", "dense_reuse"}:
        raise BaselineConfigError(
            "embedding_mode must be 'reference' or 'dense_reuse'"
        )
    if len(coords) < 2:
        return None
    affinity = _affinity_matrix(
        coords,
        parent_positions,
        parent_scale=parent_scale,
        threshold=threshold,
    )

    if embedding_mode == "dense_reuse":
        # The reference search fails at the first n > n_samples and returns
        # None, discarding earlier candidates.  Dense reuse needs the same
        # behavior so the fallback rule is unchanged.
        if len(coords) < max_clusters:
            return None
        try:
            from sklearn.cluster import KMeans

            embedding = _dense_spectral_embedding(affinity, max_clusters)
            best_labels: np.ndarray | None = None
            best_score: float | None = None
            best_n = 0
            for n_clusters in range(min_clusters, max_clusters + 1):
                labels = KMeans(
                    n_clusters=n_clusters,
                    n_init=kmeans_n_init,
                    random_state=random_state,
                ).fit_predict(embedding[:, :n_clusters])
                score = _cluster_score(coords, labels, n_clusters)
                if best_score is None or score < best_score:
                    best_score = score
                    best_labels = labels
                    best_n = n_clusters
        except Exception:  # noqa: BLE001 - mirror the reference fallback
            return None
        if best_labels is None or best_score is None:
            return None
        return best_labels, best_n, float(best_score)

    try:
        from sklearn.cluster import SpectralClustering
    except ImportError as exc:  # pragma: no cover - declared dependency
        raise BaselineConfigError(
            "scikit-learn is required for the Liu baseline"
        ) from exc

    best_score: float | None = None
    best_labels: np.ndarray | None = None
    best_n = 0
    for n_clusters in range(min_clusters, max_clusters + 1):
        try:
            # Keep the reference call signature.  Defaults for assign_labels,
            # n_init, and normalization are unchanged across the supported
            # scikit-learn versions.
            estimator = SpectralClustering(
                n_clusters=n_clusters,
                eigen_solver="arpack",
                random_state=random_state,
                affinity="precomputed",
                n_init=kmeans_n_init,
            )
            labels = estimator.fit_predict(affinity)
        except Exception:  # noqa: BLE001 - reference returns None on any failure
            return None
        score = _cluster_score(coords, labels, n_clusters)
        if best_score is None or score < best_score:
            best_score = score
            best_labels = labels
            best_n = n_clusters
    if best_labels is None or best_score is None:
        return None
    return best_labels, best_n, float(best_score)


def _depth_array(parents: np.ndarray) -> np.ndarray:
    depth = np.full(len(parents), -1, dtype=np.int64)
    root = int(np.flatnonzero(parents < 0)[0])
    depth[root] = 0
    for index in range(len(parents)):
        if depth[index] >= 0:
            continue
        path: list[int] = []
        current = index
        while depth[current] < 0:
            path.append(current)
            current = int(parents[current])
            if current < 0:
                break
        base = depth[current] if current >= 0 else -1
        for node in reversed(path):
            base += 1
            depth[node] = base
    return depth


def _lca_index(first: int, second: int, parents: np.ndarray, depth: np.ndarray) -> int:
    left = int(first)
    right = int(second)
    while depth[left] > depth[right]:
        left = int(parents[left])
    while depth[right] > depth[left]:
        right = int(parents[right])
    while left != right:
        left = int(parents[left])
        right = int(parents[right])
    return left


def extract_liu_skeleton(
    tree: Tree | str | Path,
    config: LiuConfig | Mapping[str, Any] | str | Path | None = None,
) -> LiuResult:
    """Run the Liu/AutoArbor baseline on one complete neuron/axon tree."""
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
    leaf_indices = [
        int(index)
        for index, node_id in enumerate(ids)
        if len(children[index]) == 0
    ]

    simplified = build_simplified_nodes(
        axon_tree,
        drop_last=settings.drop_last_simplified_node,
        parents=parents,
        children=children,
        leaf_indices=leaf_indices,
    )

    # The reference reads simplified coordinates back from an SWC written by
    # swcgeom (float32 coordinates formatted to four decimals).
    source_coords = np.round(
        np.asarray(axon_tree.xyz, dtype=np.float32).astype(np.float64), 4
    )
    coords = source_coords[list(simplified)] if simplified else np.empty((0, 3))
    parent_positions = _parent_affinity_index(simplified, parents)
    spectral = adaptive_spectral_clustering(
        coords,
        parent_positions,
        min_clusters=settings.min_clusters,
        max_clusters=settings.max_clusters,
        parent_scale=settings.parent_affinity_scale_um,
        threshold=settings.affinity_threshold,
        random_state=settings.random_state,
        embedding_mode=settings.spectral_embedding_mode,
        kmeans_n_init=settings.kmeans_n_init,
    )

    fallback = False
    n_clusters = 0
    score = math.nan
    if spectral is None:
        fallback = True
        for rank in range(min(axon_tree.n_nodes, 10)):
            types[rank] = settings.skeleton_type
        types[root_index] = settings.soma_type
        cluster_lists: list[list[int]] = []
    else:
        labels, n_clusters, score = spectral
        fallback = False
        cluster_lists = []
        for label in sorted(set(int(value) for value in labels.tolist())):
            members = [
                simplified[offset]
                for offset, value in enumerate(labels.tolist())
                if int(value) == label
            ]
            if members:
                cluster_lists.append(members)
        depths = _depth_array(parents)
        for members in cluster_lists:
            shared = members[0]
            for member in members[1:]:
                shared = _lca_index(shared, member, parents, depths)
            # Intersection of soma-rooted paths = root-to-LCA path.  Root is
            # assigned its soma type below, as in the reference.
            current = shared
            while current >= 0 and current != root_index:
                types[current] = settings.skeleton_type
                current = int(parents[current])
        types[root_index] = settings.soma_type

    types = coerce_types(axon_tree, types)
    skeleton_ids = tuple(
        ids[index]
        for index in range(axon_tree.n_nodes)
        if types[index] == settings.skeleton_type
    )
    metadata: dict[str, Any] = {
        "n_simplified_nodes": len(simplified),
        "n_leaf_nodes": len(leaf_indices),
        "spectral_failed": bool(fallback),
        "fallback_first_n_nodes": min(axon_tree.n_nodes, 10) if fallback else 0,
        "n_clusters": n_clusters,
        "best_cluster_score": None if math.isnan(score) else float(score),
        "n_cluster_shared_paths": len(cluster_lists),
        "drop_last_simplified_node": settings.drop_last_simplified_node,
    }
    return LiuResult(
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


def decompose_liu(
    tree: Tree | str | Path,
    config: LiuConfig | Mapping[str, Any] | str | Path | None = None,
) -> LiuResult:
    """Alias of :func:`extract_liu_skeleton` using the reference method name."""
    return extract_liu_skeleton(tree, config)
