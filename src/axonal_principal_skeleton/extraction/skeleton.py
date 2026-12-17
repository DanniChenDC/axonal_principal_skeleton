"""Top-level principal-skeleton extraction and SWC output.

``extract_principal_skeleton`` connects the three stages of Algorithm 1:

1. the farthest soma-to-leaf path and its density truncation;
2. primary paths of off-path attached subtrees;
3. selection of subtree paths by the scale gate and relative-length threshold.

The returned :class:`SkeletonExtractionResult` retains every intermediate
decision, which is what the batch script writes for inspected examples.  The
same object can write the selected connected subtree as a normal SWC file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

from .config import ExtractionConfig, load_extraction_config
from .primary_path import PrimaryPathResult, extract_primary_path
from .subtree import SubtreeSelection, extract_subtree_selection
from .tree import Tree

__all__ = [
    "SkeletonExtractionResult",
    "extract_principal_skeleton",
    "order_skeleton_nodes",
    "skeleton_swc_text",
    "write_skeleton_swc",
    "write_swc_subset",
]


@dataclass(frozen=True)
class SkeletonExtractionResult:
    """A complete extraction record and the connected selected node set."""

    tree: Tree
    config: ExtractionConfig
    primary: PrimaryPathResult
    selection: SubtreeSelection
    skeleton_ids: tuple[int, ...]
    skeleton_length: float

    @property
    def skeleton_node_ids(self) -> tuple[int, ...]:
        return self.skeleton_ids

    @property
    def primary_path_ids(self) -> tuple[int, ...]:
        return self.primary.path_ids

    @property
    def n_nodes(self) -> int:
        return len(self.skeleton_ids)

    def to_dict(self) -> dict[str, Any]:
        """Return every step as a JSON-serializable dictionary."""
        return {
            "source": self.tree.source,
            "config": self.config.to_dict(),
            "input_summary": {
                "n_nodes": self.tree.n_nodes,
                "n_leaves": int(self.tree.leaf_ids.size),
                "n_bifurcations": int(self.tree.bifurcation_ids.size),
                "total_length_um": self.tree.total_length,
            },
            "primary_path": self.primary.to_dict(),
            "subtree_selection": self.selection.to_dict(),
            "skeleton": {
                "n_nodes": len(self.skeleton_ids),
                "length_um": self.skeleton_length,
                "swc_type": self.config.skeleton_type,
                "ids": list(self.skeleton_ids),
            },
        }

    def to_swc_text(self, *, precision: int | None = None) -> str:
        """Render the selected subtree as SWC text with step metadata."""
        return skeleton_swc_text(
            self.tree,
            self.skeleton_ids,
            skeleton_type=self.config.skeleton_type,
            precision=(
                self.config.coordinate_precision if precision is None else precision
            ),
            comments=_result_comments(self),
        )

    def write_swc(
        self,
        output_path: str | Path,
        *,
        precision: int | None = None,
    ) -> Path:
        """Write the selected subtree to ``output_path``."""
        return write_skeleton_swc(
            self,
            output_path,
            precision=(
                self.config.coordinate_precision if precision is None else precision
            ),
        )


def _coerce_config(
    config: ExtractionConfig | Mapping[str, Any] | str | Path | None,
) -> ExtractionConfig:
    if config is None:
        return ExtractionConfig()
    if isinstance(config, ExtractionConfig):
        return config
    if isinstance(config, Mapping):
        return ExtractionConfig.from_mapping(config)
    if isinstance(config, (str, Path)):
        return load_extraction_config(config)
    raise TypeError(
        "config must be an ExtractionConfig, a mapping, a YAML path, or None"
    )


def _ordered_closed_node_set(
    tree: Tree,
    node_ids: Sequence[int],
) -> tuple[int, ...]:
    """Validate a rooted parent-closed SWC subset and order it for output."""
    if isinstance(node_ids, (str, bytes)):
        raise TypeError("node_ids must be a sequence of integer identifiers")
    selected = {int(node_id) for node_id in node_ids}
    if not selected:
        raise ValueError("a principal skeleton must contain at least the root")
    for node_id in selected:
        tree.node(node_id)  # validate identifiers
    if tree.root_id not in selected:
        raise ValueError("the skeleton must retain the tree root (soma)")

    for node_id in selected:
        if node_id == tree.root_id:
            continue
        parent = tree.parent(node_id)
        if parent is None or parent.id not in selected:
            raise ValueError(
                "skeleton node set is not parent-closed: parent of node "
                f"{node_id} is missing"
            )

    order: list[int] = []
    stack = [tree.root_id]
    while stack:
        node_id = stack.pop()
        if node_id not in selected:
            continue
        order.append(node_id)
        children = [child.id for child in tree.children(node_id) if child.id in selected]
        stack.extend(reversed(children))

    if len(order) != len(selected):
        raise ValueError("skeleton node set is disconnected from the root")
    return tuple(order)


def order_skeleton_nodes(tree: Tree, node_ids: Sequence[int]) -> tuple[int, ...]:
    """Return a root-first, parent-before-child ordering of a valid subset."""
    return _ordered_closed_node_set(tree, node_ids)


def _result_comments(result: SkeletonExtractionResult) -> tuple[str, ...]:
    selection = result.selection
    primary = result.primary
    config = result.config
    return (
        "principal skeleton extracted by axonal_principal_skeleton",
        "algorithm: manuscript Algorithm 1",
        f"source: {result.tree.source}",
        f"tau_factor={config.tau_factor}",
        f"relative_length={config.relative_length}",
        f"subtree_fraction={config.subtree_fraction}",
        f"primary_fallback_fraction={config.primary_fallback_fraction}",
        f"terminal_density_guard={str(config.terminal_density_guard).lower()}",
        f"include_terminal_subtrees={str(config.include_terminal_subtrees).lower()}",
        f"primary_path_length_um={primary.path_length}",
        f"skeleton_length_um={result.skeleton_length}",
        f"primary_path_nodes={len(primary.path_ids)}",
        f"subtree_candidates={len(selection.candidates)}",
        f"selected_subtrees={selection.selected_count}",
        f"skeleton_nodes={len(result.skeleton_ids)}",
    )


def skeleton_swc_text(
    tree: Tree,
    node_ids: Sequence[int],
    *,
    skeleton_type: int = 6,
    precision: int = 6,
    comments: Sequence[str] = (),
) -> str:
    """Render a parent-closed node subset as SWC text.

    All written rows use ``skeleton_type`` (type 6 by default, the custom
    principal-skeleton type used by the reference workflow).  Original SWC
    identifiers, coordinates, radii, and parent links are preserved.
    """
    if isinstance(skeleton_type, bool) or not isinstance(skeleton_type, Integral):
        raise ValueError("skeleton_type must be an integer in [0, 255]")
    if not 0 <= skeleton_type <= 255:
        raise ValueError("skeleton_type must be an integer in [0, 255]")
    if isinstance(precision, bool) or not isinstance(precision, Integral):
        raise ValueError("precision must be an integer in [0, 12]")
    if not 0 <= precision <= 12:
        raise ValueError("precision must be an integer in [0, 12]")
    skeleton_type = int(skeleton_type)
    precision = int(precision)

    ordered = _ordered_closed_node_set(tree, node_ids)
    number_format = f"{{:.{precision}f}}"
    lines: list[str] = []
    for comment in comments:
        text = str(comment).replace("\r", " ").replace("\n", " ")
        lines.append(f"# {text}")
    for node_id in ordered:
        node = tree.node(node_id)
        parent_id = -1 if node_id == tree.root_id else int(node.parent_id)
        coords = " ".join(
            number_format.format(float(value))
            for value in (node.x, node.y, node.z, node.r)
        )
        lines.append(f"{node_id} {skeleton_type} {coords} {parent_id}")
    return "\n".join(lines) + "\n"


def write_swc_subset(
    tree: Tree,
    node_ids: Sequence[int],
    output_path: str | Path,
    *,
    skeleton_type: int = 6,
    precision: int = 6,
    comments: Sequence[str] = (),
) -> Path:
    """Write a validated connected subset to SWC using a replace-on-success file."""
    path = Path(output_path)
    text = skeleton_swc_text(
        tree,
        node_ids,
        skeleton_type=skeleton_type,
        precision=precision,
        comments=comments,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return path


def write_skeleton_swc(
    result: SkeletonExtractionResult,
    output_path: str | Path,
    *,
    precision: int | None = None,
) -> Path:
    """Write a :class:`SkeletonExtractionResult` as an SWC file."""
    coordinate_precision = (
        result.config.coordinate_precision if precision is None else precision
    )
    return write_swc_subset(
        result.tree,
        result.skeleton_ids,
        output_path,
        skeleton_type=result.config.skeleton_type,
        precision=coordinate_precision,
        comments=_result_comments(result),
    )


def extract_principal_skeleton(
    tree: Tree,
    config: ExtractionConfig | Mapping[str, Any] | str | Path | None = None,
    *,
    tau_factor: float | None = None,
    relative_length: float | None = None,
    subtree_fraction: float | None = None,
    primary_fallback_fraction: float | None = None,
    terminal_density_guard: bool | None = None,
    include_terminal_subtrees: bool | None = None,
) -> SkeletonExtractionResult:
    """Extract a principal skeleton from an axon tree.

    Parameters
    ----------
    tree:
        Validated project tree.  It is never mutated.
    config:
        :class:`ExtractionConfig`, mapping, YAML path, or ``None`` for defaults.
    tau_factor, relative_length, subtree_fraction, primary_fallback_fraction,
    terminal_density_guard, include_terminal_subtrees:
        Optional validated overrides, useful for sensitivity checks and tests.

    Returns
    -------
    SkeletonExtractionResult
        Contains the farthest-leaf path, KDE profile and cutoff, every subtree
        candidate with its length and selected flag, and the final SWC-ready
        node set.
    """
    resolved_config = _coerce_config(config)
    overrides = {
        "tau_factor": tau_factor,
        "relative_length": relative_length,
        "subtree_fraction": subtree_fraction,
        "primary_fallback_fraction": primary_fallback_fraction,
        "terminal_density_guard": terminal_density_guard,
        "include_terminal_subtrees": include_terminal_subtrees,
    }
    resolved_config = resolved_config.replace(
        **{key: value for key, value in overrides.items() if value is not None}
    )

    primary = extract_primary_path(
        tree,
        tau_factor=resolved_config.tau_factor,
        primary_fallback_fraction=resolved_config.primary_fallback_fraction,
        terminal_density_guard=resolved_config.terminal_density_guard,
    )
    selection = extract_subtree_selection(
        tree,
        primary.path_ids,
        primary.path_length,
        tau_factor=resolved_config.tau_factor,
        primary_fallback_fraction=resolved_config.primary_fallback_fraction,
        terminal_density_guard=resolved_config.terminal_density_guard,
        relative_length=resolved_config.relative_length,
        subtree_fraction=resolved_config.subtree_fraction,
        include_terminal=resolved_config.include_terminal_subtrees,
    )

    selected_ids: set[int] = set(primary.path_ids)
    for candidate in selection.selected_candidates:
        selected_ids.update(candidate.path_ids)
    skeleton_ids = _ordered_closed_node_set(tree, sorted(selected_ids))
    skeleton_length = float(sum(tree.edge_length(node_id) for node_id in skeleton_ids))

    return SkeletonExtractionResult(
        tree=tree,
        config=resolved_config,
        primary=primary,
        selection=selection,
        skeleton_ids=skeleton_ids,
        skeleton_length=skeleton_length,
    )
