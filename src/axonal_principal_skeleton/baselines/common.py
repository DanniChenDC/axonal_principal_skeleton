"""Shared helpers for the three baseline skeleton methods.

The reference implementations (``Gao2_method_parallel.py``,
``Liu_method_parallel.py``, and ``acced_Markram_method_parallel.py``) all write
a *marked* SWC: the complete isolated axon is kept, retained skeleton nodes
receive type 6, the soma receives type 5, and all other nodes stay type 2.
That layout is what the Table 2 evaluation code in the reference workflow
consumes (``CutByType(6)``), so the baselines here deliberately retain it.

This module keeps the common pieces of those methods in one place:

* mapping SWC identifiers to position-based topology arrays;
* deterministic depth-first traversal in the same order as
  ``swcgeom.core.tree_utils.get_subtree``;
* the marked-SWC writer; and
* a small result object that also renders the retained skeleton on demand.

Nothing in this module mutates an input :class:`Tree`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from ..extraction.tree import Tree, cut_by_type

__all__ = [
    "BaselineConfigError",
    "BaselineResult",
    "ConfigError",
    "children_from_parents",
    "coerce_choice",
    "coerce_float",
    "coerce_int",
    "coerce_types",
    "index_map",
    "load_yaml_mapping",
    "marked_swc_text",
    "node_index",
    "ordered_path_indices",
    "parent_index_array",
    "read_swc_if_needed",
    "root_first_indices",
    "sort_nodes_like_swcgeom",
    "subtree_preorder",
    "validate_type",
]


class BaselineConfigError(ValueError):
    """Raised for a malformed baseline configuration."""


# A short alias that mirrors ``extraction.config.ConfigError``.
ConfigError = BaselineConfigError


def coerce_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or value is None:
        raise BaselineConfigError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, Integral):
        return int(value)
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise BaselineConfigError(f"{name} must be an integer, got {value!r}") from exc
    if not math.isfinite(number) or not number.is_integer():
        raise BaselineConfigError(f"{name} must be an integer, got {value!r}")
    return int(number)


def coerce_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or value is None:
        raise BaselineConfigError(f"{name} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise BaselineConfigError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise BaselineConfigError(f"{name} must be finite, got {value!r}")
    return number


def coerce_choice(name: str, value: Any, choices: Sequence[str]) -> str:
    text = str(value).strip()
    if text not in choices:
        allowed = ", ".join(repr(choice) for choice in choices)
        raise BaselineConfigError(f"{name} must be one of {allowed}, got {text!r}")
    return text


def validate_type(name: str, value: Any) -> int:
    code = coerce_int(name, value)
    if not 0 <= code <= 255:
        raise BaselineConfigError(f"{name} must be an integer in [0, 255]")
    return code


def load_yaml_mapping(path: str | Path, label: str) -> dict[str, Any]:
    """Read a YAML mapping, treating an empty file as an empty mapping."""
    config_path = Path(path)
    if not config_path.is_file():
        raise BaselineConfigError(f"{label} configuration not found: {config_path}")
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - declared dependency
        raise BaselineConfigError(
            "PyYAML is required to read baseline configurations; install PyYAML>=6"
        ) from exc
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BaselineConfigError(
            f"cannot read {label} configuration {config_path}: {exc}"
        ) from exc
    try:
        payload = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise BaselineConfigError(
            f"invalid YAML in {label} configuration {config_path}: {exc}"
        ) from exc
    if payload is None:
        return {}
    if not isinstance(payload, Mapping):
        raise BaselineConfigError(
            f"{label} configuration must be a mapping, got {type(payload).__name__}"
        )
    return dict(payload)


def index_map(tree: Tree) -> dict[int, int]:
    """Return ``SWC id -> position in tree storage``."""
    return {int(node_id): index for index, node_id in enumerate(tree.ids.tolist())}


def node_index(tree: Tree, node_id: int) -> int:
    """Resolve an SWC identifier to its storage position."""
    for index, candidate in enumerate(tree.ids.tolist()):
        if int(candidate) == int(node_id):
            return index
    raise KeyError(f"unknown SWC node id: {node_id!r}")


def parent_index_array(tree: Tree) -> np.ndarray:
    """Parent position per node (``-1`` for the root)."""
    mapping = index_map(tree)
    return np.asarray(
        [
            -1 if int(parent_id) == -1 else mapping[int(parent_id)]
            for parent_id in tree.parent_ids.tolist()
        ],
        dtype=np.int64,
    )


def children_from_parents(
    parent_indices: Sequence[int] | np.ndarray,
) -> tuple[tuple[int, ...], ...]:
    """Build child position lists in storage order."""
    children: list[list[int]] = [[] for _ in range(len(parent_indices))]
    for index, parent in enumerate(parent_indices):
        parent = int(parent)
        if parent >= 0:
            children[parent].append(index)
    return tuple(tuple(items) for items in children)


def children_index_lists(tree: Tree) -> tuple[tuple[int, ...], ...]:
    """Return children position lists in SWC storage order."""
    return children_from_parents(parent_index_array(tree))


def subtree_preorder(
    root_index: int,
    children: Sequence[Sequence[int]],
) -> tuple[int, ...]:
    """Depth-first pre-order, matching ``swcgeom``'s ``get_subtree`` order.

    ``swcgeom`` pushes children in storage order on a stack, so the last child
    is visited first.  Reproducing that order matters for the rule-based Gao
    method, which takes the first bifurcation encountered in this traversal.
    """
    result: list[int] = []
    stack = [int(root_index)]
    while stack:
        index = stack.pop()
        result.append(index)
        stack.extend(int(child) for child in children[index])
    return tuple(result)


def root_first_indices(tree: Tree, parents: np.ndarray | None = None) -> tuple[int, ...]:
    """Return every node position in a deterministic root-first order."""
    if parents is None:
        parents = parent_index_array(tree)
    root_index = int(np.flatnonzero(parents < 0)[0])
    children = children_from_parents(parents)
    # A pre-order is convenient for readers and guarantees parent-before-child.
    # Reverse each child list so the first child in storage order is written
    # first (unlike the reference traversal used by the Gao rule).
    order: list[int] = []
    stack = [root_index]
    while stack:
        index = stack.pop()
        order.append(index)
        stack.extend(reversed(children[index]))
    return tuple(order)


def ordered_path_indices(
    leaf_index: int,
    parents: Sequence[int] | np.ndarray,
) -> tuple[int, ...]:
    """Return positions from the root to ``leaf_index``, inclusive."""
    path: list[int] = []
    current = int(leaf_index)
    while current >= 0:
        path.append(current)
        current = int(parents[current])
    path.reverse()
    return tuple(path)


def coerce_types(tree: Tree, types: Sequence[int] | np.ndarray) -> np.ndarray:
    """Validate a complete per-node type array for ``tree``."""
    array = np.asarray(types)
    if array.shape != (tree.n_nodes,):
        raise ValueError(
            f"expected {tree.n_nodes} node types, got array with shape {array.shape}"
        )
    if not np.issubdtype(array.dtype, np.integer):
        # Accept integer-valued floats but reject non-integral values.
        converted = []
        for value in array.tolist():
            if isinstance(value, bool):
                raise ValueError("node types must be integers in [0, 255]")
            try:
                number = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("node types must be integers in [0, 255]") from exc
            if float(number) != float(value):
                raise ValueError("node types must be integers in [0, 255]")
            converted.append(number)
        array = np.asarray(converted, dtype=np.int64)
    array = array.astype(np.int64, copy=False)
    if array.size and (array.min() < 0 or array.max() > 255):
        raise ValueError("node types must be integers in [0, 255]")
    return array


def marked_swc_text(
    tree: Tree,
    types: Sequence[int] | np.ndarray,
    *,
    precision: int = 6,
    comments: Sequence[str] = (),
) -> str:
    """Render a complete marked SWC in root-first order.

    Original SWC identifiers, coordinates, radii, and parent links are
    preserved.  Only the type column changes for marked nodes.
    """
    if isinstance(precision, bool) or not isinstance(precision, Integral):
        raise ValueError("precision must be an integer in [0, 12]")
    if not 0 <= int(precision) <= 12:
        raise ValueError("precision must be an integer in [0, 12]")
    precision = int(precision)
    array = coerce_types(tree, types)
    parents = parent_index_array(tree)
    number_format = f"{{:.{precision}f}}"
    lines: list[str] = []
    for comment in comments:
        text = str(comment).replace("\r", " ").replace("\n", " ")
        lines.append(f"# {text}")
    for index in root_first_indices(tree, parents):
        node = tree[tree.ids[index]]
        parent_id = -1 if int(parents[index]) < 0 else int(tree.parent_ids[index])
        coordinates = " ".join(
            number_format.format(float(value))
            for value in (node.x, node.y, node.z, node.r)
        )
        lines.append(
            f"{int(node.id)} {int(array[index])} {coordinates} {parent_id}"
        )
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class BaselineResult:
    """Result of one baseline decomposition.

    ``types`` is aligned with the positions of ``tree``.  The SWC output keeps
    the complete isolated axon and marks retained nodes with
    ``skeleton_type``; ``skeleton_ids`` contains those marked identifiers.
    """

    method: str
    tree: Tree
    types: tuple[int, ...]
    skeleton_ids: tuple[int, ...]
    primary_path_ids: tuple[int, ...] = ()
    selected_branch_ids: tuple[int, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    skeleton_type: int = 6
    coordinate_precision: int = 6

    def __post_init__(self) -> None:
        if len(self.types) != self.tree.n_nodes:
            raise ValueError("types must have one entry per tree node")
        if self.skeleton_type < 0 or self.skeleton_type > 255:
            raise ValueError("skeleton_type must be in [0, 255]")

    @property
    def marked_tree(self) -> Tree:
        """Return a :class:`Tree` carrying the marked types."""
        return Tree(
            ids=self.tree.ids,
            parent_ids=self.tree.parent_ids,
            types=np.asarray(self.types, dtype=np.int64),
            xyz=self.tree.xyz,
            radii=self.tree.radii,
            source=self.tree.source,
            comments=[
                *self.tree.comments,
                f"baseline: {self.method}",
                f"skeleton_type={self.skeleton_type}",
            ],
        )

    @property
    def skeleton_tree(self) -> Tree:
        """The retained skeleton subtree (type 6 plus required ancestors)."""
        if not self.skeleton_ids:
            raise ValueError("this baseline retained no skeleton nodes")
        return cut_by_type(self.marked_tree, self.skeleton_type)

    @property
    def n_skeleton_nodes(self) -> int:
        return len(self.skeleton_ids)

    @property
    def skeleton_length(self) -> float:
        if not self.skeleton_ids:
            return 0.0
        return float(self.skeleton_tree.total_length)

    def to_swc_text(self, *, precision: int | None = None) -> str:
        precision = self.coordinate_precision if precision is None else precision
        comments = [
            f"baseline skeleton method: {self.method}",
            "format: marked complete axon (skeleton nodes changed to the "
            f"configured type {self.skeleton_type})",
            f"source: {self.tree.source}",
            f"skeleton_nodes={self.n_skeleton_nodes}",
            f"skeleton_length_um={self.skeleton_length}",
        ]
        return marked_swc_text(
            self.tree,
            self.types,
            precision=precision,
            comments=comments,
        )

    def write_swc(self, output_path: str | Path, *, precision: int | None = None) -> Path:
        """Write the marked SWC using a replace-on-success temporary file."""
        path = Path(output_path)
        text = self.to_swc_text(precision=precision)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        try:
            temporary.write_text(text, encoding="utf-8", newline="\n")
            temporary.replace(path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return path

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "source": self.tree.source,
            "n_nodes": self.tree.n_nodes,
            "n_skeleton_nodes": self.n_skeleton_nodes,
            "skeleton_length_um": self.skeleton_length,
            "primary_path_ids": list(self.primary_path_ids),
            "selected_branch_ids": list(self.selected_branch_ids),
            "skeleton_ids": list(self.skeleton_ids),
            "types": list(self.types),
            "config": dict(self.config),
            "metadata": dict(self.metadata),
        }


def read_swc_if_needed(tree: Tree | str | Path) -> Tree:
    """Accept either a parsed tree or an SWC path."""
    if isinstance(tree, Tree):
        return tree
    from ..extraction.tree import read_swc

    return read_swc(tree)


def sort_nodes_like_swcgeom(tree: Tree) -> Tree:
    """Reorder a tree exactly like ``swcgeom.Tree.from_swc(sort_nodes=True)``.

    The reference Liu and Markram scripts load their inputs with
    ``sort_nodes=True``.  That traversal renumbers nodes depth-first from the
    soma and pushes children in storage order on a stack, so the last child is
    visited first.  Several reference rules depend on the resulting node order
    (the Liu leaf-by-leaf reduction and the Markram edge-list indexing bug), so
    the baselines use the same ordering when the reference code does.
    """
    ids = [int(value) for value in tree.ids.tolist()]
    parent_ids = [int(value) for value in tree.parent_ids.tolist()]
    id_to_index = {node_id: index for index, node_id in enumerate(ids)}
    children: dict[int, list[int]] = {node_id: [] for node_id in ids}
    root_id = None
    for node_id, parent_id in zip(ids, parent_ids):
        if parent_id == -1:
            root_id = node_id
        else:
            children[parent_id].append(node_id)
    if root_id is None:
        raise ValueError("tree has no root")

    order: list[int] = []
    new_parents: list[int] = []
    stack: list[tuple[int, int]] = [(root_id, -1)]
    while stack:
        node_id, new_parent = stack.pop()
        new_id = len(order)
        order.append(id_to_index[node_id])
        new_parents.append(new_parent)
        stack.extend(
            (child_id, new_id) for child_id in children[node_id]
        )
    positions = np.asarray(order, dtype=np.int64)
    return Tree(
        ids=np.arange(len(order), dtype=np.int64),
        parent_ids=np.asarray(new_parents, dtype=np.int64),
        types=tree.types[positions],
        xyz=tree.xyz[positions],
        radii=tree.radii[positions],
        source=tree.source,
        comments=[
            *tree.comments,
            "nodes sorted like swcgeom sort_nodes=True",
        ],
    )
