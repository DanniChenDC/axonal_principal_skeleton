"""SWC parsing and basic neuronal-tree operations.

The module provides a small, dependency-light tree representation for the
input stage of the pipeline.  It is deliberately independent of ``swcgeom``:
``scripts/01_prepare_data.py`` uses ``swcgeom`` as the input validator, while
this module supplies the explicit parent/child topology, tips, bifurcations,
and path distances used by the remaining analysis.

SWC files are expected to contain one root (``pid == -1``) and a connected,
acyclic tree.  Node identifiers may be sparse and a parent may appear after its
children in the file; both cases are supported.  Coordinates and radii are
stored in the units of the source file (micrometres for the datasets used in
this project).
"""

from __future__ import annotations

import math
from numbers import Integral
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

__all__ = [
    "Node",
    "SWCCycleError",
    "SWCError",
    "SWCFormatError",
    "SWCNode",
    "SWCTree",
    "Tree",
    "cut_axon_tree",
    "cut_by_type",
    "parse_swc",
    "read_swc",
]


class SWCError(ValueError):
    """Base exception for malformed SWC input."""


class SWCFormatError(SWCError):
    """The SWC text cannot be parsed or does not describe one tree."""


class SWCCycleError(SWCFormatError):
    """The SWC topology contains a cycle (or a disconnected component)."""


class SWCNode:
    """A view onto one node of a :class:`Tree`.

    Nodes are identified by the integer identifier stored in the SWC file.
    ``parent_id`` and :meth:`parent` refer to the same relationship; the
    parent of a root is ``None``.
    """

    __slots__ = ("_tree", "_index")

    def __init__(self, tree: "Tree", index: int) -> None:
        self._tree = tree
        self._index = int(index)

    @property
    def id(self) -> int:
        """SWC node identifier."""
        return int(self._tree._ids[self._index])

    @property
    def type(self) -> int:
        """SWC structural type code."""
        return int(self._tree._types[self._index])

    @property
    def x(self) -> float:
        return float(self._tree._xyz[self._index, 0])

    @property
    def y(self) -> float:
        return float(self._tree._xyz[self._index, 1])

    @property
    def z(self) -> float:
        return float(self._tree._xyz[self._index, 2])

    @property
    def r(self) -> float:
        return float(self._tree._radii[self._index])

    @property
    def parent_id(self) -> int:
        """Identifier of the parent, or ``-1`` for the root."""
        parent_index = int(self._tree._parents[self._index])
        if parent_index < 0:
            return -1
        return int(self._tree._ids[parent_index])

    def xyz(self) -> np.ndarray:
        """Return ``(x, y, z)`` as a new float64 array."""
        return self._tree._xyz[self._index].copy()

    def parent(self) -> "SWCNode | None":
        """Return the parent node, or ``None`` for the root."""
        parent_index = int(self._tree._parents[self._index])
        if parent_index < 0:
            return None
        return SWCNode(self._tree, parent_index)

    def children(self) -> list["SWCNode"]:
        """Return child nodes in SWC-file order."""
        start, stop = self._tree._children_range(self._index)
        return [
            SWCNode(self._tree, int(child_index))
            for child_index in self._tree._child_indices[start:stop]
        ]

    def is_leaf(self) -> bool:
        return bool(self._tree._child_counts[self._index] == 0)

    def is_bifurcation(self) -> bool:
        return bool(self._tree._child_counts[self._index] > 1)

    def is_root(self) -> bool:
        return self._index == self._tree._root_index

    def __repr__(self) -> str:
        return (
            f"SWCNode(id={self.id}, type={self.type}, "
            f"xyz=({self.x:.4g}, {self.y:.4g}, {self.z:.4g}), r={self.r:.4g}, "
            f"parent_id={self.parent_id})"
        )


# A convenient short name; the class is a node view, not an owner of data.
Node = SWCNode


class Tree:
    """A validated, rooted SWC tree.

    Arrays are stored in file order and indexed internally by position.  Public
    node lookup uses the SWC identifier: ``tree[node_id]`` or ``tree.node(id)``.
    The root need not be the first row in the file.
    """

    def __init__(
        self,
        *,
        ids: np.ndarray,
        parent_ids: np.ndarray,
        types: np.ndarray,
        xyz: np.ndarray,
        radii: np.ndarray,
        source: str = "",
        comments: Sequence[str] = (),
    ) -> None:
        self.source = str(source)
        self.comments = list(comments)

        ids = np.asarray(ids, dtype=np.int64)
        parent_ids = np.asarray(parent_ids, dtype=np.int64)
        types = np.asarray(types, dtype=np.int64)
        xyz = np.asarray(xyz, dtype=np.float64)
        radii = np.asarray(radii, dtype=np.float64)

        n_nodes = ids.shape[0]
        if n_nodes == 0:
            raise SWCFormatError("SWC contains no nodes")
        if not (parent_ids.shape == types.shape == (n_nodes,)):
            raise SWCFormatError("inconsistent SWC node arrays")
        if not (xyz.shape == (n_nodes, 3) and radii.shape == (n_nodes,)):
            raise SWCFormatError("inconsistent SWC coordinate/radius arrays")
        if not np.isfinite(xyz).all() or not np.isfinite(radii).all():
            raise SWCFormatError("SWC contains non-finite coordinates or radii")

        id_to_index: dict[int, int] = {}
        for index, node_id in enumerate(ids):
            key = int(node_id)
            if key in id_to_index:
                raise SWCFormatError(f"duplicate SWC node id: {key}")
            id_to_index[key] = index

        parent_index = np.full(n_nodes, -1, dtype=np.int64)
        root_indices: list[int] = []
        for index, pid in enumerate(parent_ids):
            pid = int(pid)
            if pid == -1:
                root_indices.append(index)
                continue
            # A few writers use 0 as the root marker while numbering nodes
            # from 1.  Treat it as a root only when node 0 is absent.
            if pid == 0 and 0 not in id_to_index:
                root_indices.append(index)
                continue
            parent = id_to_index.get(pid)
            if parent is None:
                raise SWCFormatError(
                    f"node {int(ids[index])} refers to missing parent {pid}"
                )
            if parent == index:
                raise SWCCycleError(f"node {int(ids[index])} is its own parent")
            parent_index[index] = parent

        if len(root_indices) == 0:
            raise SWCCycleError("SWC has no root (pid == -1)")
        if len(root_indices) > 1:
            raise SWCFormatError(
                "SWC has multiple roots: "
                + ", ".join(str(int(ids[i])) for i in root_indices)
            )
        root_index = root_indices[0]

        # Build a compressed-row representation of the children lists.
        valid_children = parent_index >= 0
        child_counts = np.bincount(
            parent_index[valid_children], minlength=n_nodes
        ).astype(np.int64)
        child_offsets = np.empty(n_nodes + 1, dtype=np.int64)
        child_offsets[0] = 0
        np.cumsum(child_counts, out=child_offsets[1:])
        child_indices = np.empty(max(n_nodes - 1, 0), dtype=np.int64)
        write_at = child_offsets[:-1].copy()
        for index in np.flatnonzero(valid_children):
            parent = int(parent_index[index])
            child_indices[write_at[parent]] = index
            write_at[parent] += 1

        # Traverse from the root once.  This establishes that all nodes are
        # reachable (no cycle or detached component) and computes path
        # distances without recursion, which is important for long axons.
        depth = np.zeros(n_nodes, dtype=np.int64)
        edge_lengths = np.zeros(n_nodes, dtype=np.float64)
        distance_to_root = np.zeros(n_nodes, dtype=np.float64)
        visited = np.zeros(n_nodes, dtype=bool)
        stack = [root_index]
        visited[root_index] = True
        visited_count = 0

        while stack:
            index = stack.pop()
            visited_count += 1
            start = int(child_offsets[index])
            stop = int(child_offsets[index + 1])
            for child in child_indices[start:stop]:
                child = int(child)
                if visited[child]:
                    raise SWCCycleError(
                        f"cycle detected at node {int(ids[child])}"
                    )
                visited[child] = True
                depth[child] = depth[index] + 1
                edge = float(np.linalg.norm(xyz[child] - xyz[index]))
                edge_lengths[child] = edge
                distance_to_root[child] = distance_to_root[index] + edge
                stack.append(child)

        if visited_count != n_nodes:
            unreachable = [
                int(ids[i]) for i in np.flatnonzero(~visited)[:10]
            ]
            more = "" if visited_count + 10 >= n_nodes else ", ..."
            raise SWCCycleError(
                "SWC is not one connected acyclic tree; unreachable nodes "
                f"({visited_count} of {n_nodes} reached): "
                + ", ".join(str(v) for v in unreachable)
                + more
            )

        self._ids = ids
        self._parent_ids = parent_ids
        self._types = types
        self._xyz = xyz
        self._radii = radii
        self._parents = parent_index
        self._child_counts = child_counts
        self._child_offsets = child_offsets
        self._child_indices = child_indices
        self._root_index = int(root_index)
        self._depth = depth
        self._edge_lengths = edge_lengths
        self._distance_to_root = distance_to_root
        self._id_to_index = id_to_index
        self._leaf_indices = np.flatnonzero(child_counts == 0)
        self._bifurcation_indices = np.flatnonzero(child_counts > 1)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_swc(
        cls,
        swc_file: str | Path,
        *,
        encoding: str = "utf-8-sig",
        source: str | None = None,
    ) -> "Tree":
        """Read and validate an SWC file.

        The file must contain exactly one root and no cycles.  Parent rows may
        appear after their children and identifiers need not be consecutive.
        """
        return read_swc(swc_file, encoding=encoding, source=source)

    # ------------------------------------------------------------------
    # Array accessors
    # ------------------------------------------------------------------
    @property
    def ids(self) -> np.ndarray:
        return self._ids

    @property
    def parent_ids(self) -> np.ndarray:
        return self._parent_ids

    @property
    def types(self) -> np.ndarray:
        return self._types

    @property
    def xyz(self) -> np.ndarray:
        return self._xyz

    @property
    def radii(self) -> np.ndarray:
        return self._radii

    @property
    def distance_to_root_array(self) -> np.ndarray:
        return self._distance_to_root

    @property
    def root(self) -> SWCNode:
        return SWCNode(self, self._root_index)

    @property
    def root_id(self) -> int:
        return int(self._ids[self._root_index])

    @property
    def n_nodes(self) -> int:
        return int(self._ids.shape[0])

    @property
    def leaf_ids(self) -> np.ndarray:
        """Identifiers of all tips, in file order."""
        return self._ids[self._leaf_indices]

    @property
    def bifurcation_ids(self) -> np.ndarray:
        """Identifiers of nodes with more than one child, in file order."""
        return self._ids[self._bifurcation_indices]

    @property
    def leaves(self) -> list[SWCNode]:
        return [SWCNode(self, int(i)) for i in self._leaf_indices]

    @property
    def bifurcations(self) -> list[SWCNode]:
        return [SWCNode(self, int(i)) for i in self._bifurcation_indices]

    @property
    def total_length(self) -> float:
        """Sum of all Euclidean edge lengths."""
        return float(self._edge_lengths.sum())

    # ------------------------------------------------------------------
    # Node lookup and topology
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.n_nodes

    def __iter__(self) -> Iterator[SWCNode]:
        return (SWCNode(self, i) for i in range(self.n_nodes))

    def _resolve_index(self, node: int | np.integer | SWCNode) -> int:
        if isinstance(node, SWCNode):
            if node._tree is not self:
                raise ValueError("node belongs to another tree")
            return node._index
        try:
            return self._id_to_index[int(node)]
        except (KeyError, TypeError, ValueError) as exc:
            raise KeyError(f"unknown SWC node id: {node!r}") from exc

    def node(self, node_id: int | np.integer) -> SWCNode:
        """Return the node with the given SWC identifier."""
        return SWCNode(self, self._resolve_index(node_id))

    def __getitem__(self, node_id: int | np.integer) -> SWCNode:
        return self.node(node_id)

    def _children_range(self, index: int) -> tuple[int, int]:
        return int(self._child_offsets[index]), int(self._child_offsets[index + 1])

    def parent(self, node: int | np.integer | SWCNode) -> SWCNode | None:
        index = self._resolve_index(node)
        parent_index = int(self._parents[index])
        return None if parent_index < 0 else SWCNode(self, parent_index)

    def children(self, node: int | np.integer | SWCNode) -> list[SWCNode]:
        index = self._resolve_index(node)
        start, stop = self._children_range(index)
        return [
            SWCNode(self, int(i)) for i in self._child_indices[start:stop]
        ]

    def get_leaves(self) -> list[SWCNode]:
        """Return all leaf/tip nodes (method-style alias of ``leaves``)."""
        return self.leaves

    def get_tips(self) -> list[SWCNode]:
        """Alias of :meth:`get_leaves` for swcgeom-style callers."""
        return self.leaves

    def get_bifurcations(self) -> list[SWCNode]:
        """Return all nodes with more than one child."""
        return self.bifurcations

    # ------------------------------------------------------------------
    # Path operations
    # ------------------------------------------------------------------
    def edge_length(self, node: int | np.integer | SWCNode) -> float:
        """Length of the edge from the parent to ``node`` (0 for the root)."""
        return float(self._edge_lengths[self._resolve_index(node)])

    def distance_to_root(self, node: int | np.integer | SWCNode) -> float:
        """Path distance from the root/soma to ``node``."""
        return float(self._distance_to_root[self._resolve_index(node)])

    # A descriptive alias that is convenient in metric code.
    path_length_to_root = distance_to_root

    def path_length(
        self, node: int | np.integer | SWCNode | None = None
    ) -> float:
        """Total tree length, or root-to-node path length when given a node."""
        if node is None:
            return self.total_length
        return self.distance_to_root(node)

    def length(self) -> float:
        """Total length of the tree (swcgeom-style method)."""
        return self.total_length

    def _lca_index(self, a_index: int, b_index: int) -> int:
        while self._depth[a_index] > self._depth[b_index]:
            a_index = int(self._parents[a_index])
        while self._depth[b_index] > self._depth[a_index]:
            b_index = int(self._parents[b_index])
        while a_index != b_index:
            a_index = int(self._parents[a_index])
            b_index = int(self._parents[b_index])
        return a_index

    def lca(self, a: int | np.integer | SWCNode, b: int | np.integer | SWCNode) -> SWCNode:
        """Lowest common ancestor of two nodes."""
        a_index = self._resolve_index(a)
        b_index = self._resolve_index(b)
        return SWCNode(self, self._lca_index(a_index, b_index))

    def path_distance(
        self, a: int | np.integer | SWCNode, b: int | np.integer | SWCNode
    ) -> float:
        """Path length between two nodes along the tree (not straight-line)."""
        a_index = self._resolve_index(a)
        b_index = self._resolve_index(b)
        if a_index == b_index:
            return 0.0
        ancestor_index = self._lca_index(a_index, b_index)
        return float(
            self._distance_to_root[a_index]
            + self._distance_to_root[b_index]
            - 2.0 * self._distance_to_root[ancestor_index]
        )

    # Overloaded-operator style is intentionally avoided; use the explicit
    # methods above.  The names below are common alternatives in ported code.
    get_path_distance = path_distance

    def path_to_root(self, node: int | np.integer | SWCNode) -> list[SWCNode]:
        """Return nodes from the root to ``node``, inclusive."""
        index = self._resolve_index(node)
        path: list[int] = []
        while index >= 0:
            path.append(index)
            index = int(self._parents[index])
        path.reverse()
        return [SWCNode(self, i) for i in path]

    def get_path_to_soma(self, node: int | np.integer | SWCNode) -> list[SWCNode]:
        """Alias of :meth:`path_to_root`."""
        return self.path_to_root(node)

    def subtree_ids(self, node: int | np.integer | SWCNode) -> np.ndarray:
        """Return identifiers of ``node`` and all its descendants.

        The result is in traversal order so that a parent appears before its
        children.  The operation is iterative and safe for very deep trees.
        """
        root_index = self._resolve_index(node)
        result: list[int] = []
        stack = [root_index]
        while stack:
            index = stack.pop()
            result.append(int(self._ids[index]))
            start, stop = self._children_range(index)
            stack.extend(int(i) for i in self._child_indices[start:stop])
        return np.asarray(result, dtype=np.int64)


# The class name used by callers that want to make the SWC origin explicit.
SWCTree = Tree


def cut_by_type(tree: Tree, type_code: int) -> Tree:
    """Return the subtree containing nodes of ``type_code`` and their ancestors.

    This mirrors ``swcgeom``'s ``CutByType`` used by the reference workflow:
    every node of the requested SWC type is retained, and all ancestor nodes
    needed to preserve a single connected, soma-rooted tree are kept as well.
    For example, cutting a whole-neuron SWC at type 2 keeps the type-1 soma and
    the type-2 axon while removing type-3/4 dendrite branches.

    A file with no nodes of the requested type raises ``ValueError`` rather
    than returning an empty tree.
    """
    if isinstance(type_code, bool) or not isinstance(type_code, Integral):
        raise ValueError("type_code must be an integer in [0, 255]")
    code = int(type_code)
    if not 0 <= code <= 255:
        raise ValueError("type_code must be an integer in [0, 255]")

    target_ids = [
        int(node_id)
        for node_id in tree.ids[tree.types == code].tolist()
    ]
    if not target_ids:
        raise ValueError(f"SWC tree has no nodes of type {code}")

    keep = set(target_ids)
    for target_id in target_ids:
        current = tree.parent(target_id)
        while current is not None and current.id not in keep:
            keep.add(current.id)
            current = current.parent()

    mask = np.fromiter(
        (int(node_id) in keep for node_id in tree.ids),
        dtype=bool,
        count=tree.n_nodes,
    )
    return Tree(
        ids=tree.ids[mask],
        parent_ids=tree.parent_ids[mask],
        types=tree.types[mask],
        xyz=tree.xyz[mask],
        radii=tree.radii[mask],
        source=tree.source,
        comments=[
            *tree.comments,
            f"cut by SWC type {code}; ancestor nodes preserved",
        ],
    )


def cut_axon_tree(tree: Tree) -> Tree:
    """Return the type-2 axon subtree, including its soma/root ancestors."""
    return cut_by_type(tree, 2)


def _parse_int(token: str, field: str, line_number: int) -> int:
    try:
        return int(token)
    except ValueError:
        try:
            value = float(token)
        except ValueError as exc:
            raise SWCFormatError(
                f"line {line_number}: invalid {field} value {token!r}"
            ) from exc
        if not math.isfinite(value) or not value.is_integer():
            raise SWCFormatError(
                f"line {line_number}: {field} must be an integer, got {token!r}"
            )
        return int(value)


def _parse_float(token: str, field: str, line_number: int) -> float:
    try:
        value = float(token)
    except ValueError as exc:
        raise SWCFormatError(
            f"line {line_number}: invalid {field} value {token!r}"
        ) from exc
    if not math.isfinite(value):
        raise SWCFormatError(
            f"line {line_number}: {field} must be finite, got {token!r}"
        )
    return value


def parse_swc(text: str, *, source: str = "<string>") -> Tree:
    """Parse SWC text into a validated :class:`Tree`."""
    ids: list[int] = []
    parent_ids: list[int] = []
    types: list[int] = []
    xyz: list[tuple[float, float, float]] = []
    radii: list[float] = []
    comments: list[str] = []

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            comments.append(line[1:].strip())
            continue

        # SWC is whitespace-delimited, but accepting commas as separators is
        # cheap and helps with files exported by spreadsheet tools.
        tokens = line.replace(",", " ").split()
        if len(tokens) < 7:
            raise SWCFormatError(
                f"line {line_number}: expected at least 7 columns, "
                f"found {len(tokens)}"
            )

        node_id = _parse_int(tokens[0], "id", line_number)
        node_type = _parse_int(tokens[1], "type", line_number)
        x = _parse_float(tokens[2], "x", line_number)
        y = _parse_float(tokens[3], "y", line_number)
        z = _parse_float(tokens[4], "z", line_number)
        radius = _parse_float(tokens[5], "radius", line_number)
        parent_id = _parse_int(tokens[6], "parent id", line_number)

        ids.append(node_id)
        types.append(node_type)
        xyz.append((x, y, z))
        radii.append(radius)
        parent_ids.append(parent_id)

    if not ids:
        raise SWCFormatError("SWC contains no data rows")

    return Tree(
        ids=np.asarray(ids, dtype=np.int64),
        parent_ids=np.asarray(parent_ids, dtype=np.int64),
        types=np.asarray(types, dtype=np.int64),
        xyz=np.asarray(xyz, dtype=np.float64),
        radii=np.asarray(radii, dtype=np.float64),
        source=source,
        comments=comments,
    )


def read_swc(
    swc_file: str | Path,
    *,
    encoding: str = "utf-8-sig",
    source: str | None = None,
) -> Tree:
    """Read an SWC file into a validated :class:`Tree`.

    UTF-8 (with optional BOM) is tried first; newer source releases sometimes
    contain legacy-encoded comments, so a latin-1 fallback is used only when
    decoding fails.
    """
    path = Path(swc_file)
    try:
        text = path.read_text(encoding=encoding)
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1")
    except OSError as exc:
        raise SWCFormatError(f"cannot read SWC file {path}: {exc}") from exc

    if source is None:
        source = str(path.resolve())
    return parse_swc(text, source=source)
