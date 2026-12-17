"""Attached-subtree primary paths and relative-length selection.

After the primary path ``P`` is fixed, every off-path branch attached to an
internal node of ``P`` defines an attached subtree.  The same primary-path
procedure is applied inside that subtree to obtain candidate ``P_i`` and its
length ``L_i``.  Candidates are then filtered exactly as in Algorithm 1:

* scale gate: ``max_i(L_i) >= subtree_fraction * Length(P)``;
* relative-length filter: ``L_i >= relative_length * max_j(L_j)``.

By default, children of the terminal node of ``P`` are not treated as attached
subtrees.  That endpoint is where the KDE step intentionally stopped, so its
descendants are the dense terminal arbor rather than a side branch attached to
an internal route node.  This matches the reference extraction workflow and
prevents the density truncation from being immediately undone.  Passing
``include_terminal=True`` makes the alternative interpretation available.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from .primary_path import PrimaryPathResult, extract_primary_path
from .tree import Tree

__all__ = [
    "AttachedSubtree",
    "SubtreeCandidate",
    "SubtreeSelection",
    "build_subtree_candidates",
    "extract_subtree_selection",
    "find_attached_subtrees",
    "select_subtree_candidates",
]


@dataclass(frozen=True)
class AttachedSubtree:
    """One off-primary-path branch rooted at ``root_id``."""

    attachment_id: int
    root_id: int

    def to_dict(self) -> dict[str, int]:
        return {"attachment_id": self.attachment_id, "root_id": self.root_id}


@dataclass(frozen=True)
class SubtreeCandidate:
    """The primary path extracted inside an attached subtree.

    ``primary.path_ids`` starts at ``root_id`` (the first node after the
    attachment) and ends at the candidate cutoff.  Its length therefore
    excludes the single edge from ``attachment_id`` to ``root_id``; this is the
    same convention as the reference branch-length calculation.  Adding the
    path to the skeleton automatically adds that connecting edge because the
    skeleton retains the original parent links.
    """

    attachment_id: int
    root_id: int
    primary: PrimaryPathResult

    @property
    def path_ids(self) -> tuple[int, ...]:
        return self.primary.path_ids

    @property
    def length(self) -> float:
        return self.primary.path_length

    @property
    def cutoff_id(self) -> int:
        return self.primary.cutoff_id

    @property
    def truncated(self) -> bool:
        return self.primary.truncated

    def to_dict(self) -> dict[str, Any]:
        return {
            "attachment_id": self.attachment_id,
            "root_id": self.root_id,
            "primary": self.primary.to_dict(),
            "path_ids": list(self.path_ids),
            "length_um": self.length,
        }


@dataclass(frozen=True)
class SubtreeSelection:
    """Candidates plus the scale gate, relative-length filter, and decision."""

    candidates: tuple[SubtreeCandidate, ...]
    primary_path_length: float
    relative_length: float
    subtree_fraction: float
    selected_indices: tuple[int, ...]
    max_length: float
    min_total_length: float
    relative_length_threshold: float | None
    scale_passed: bool
    reason: str

    @property
    def selected_candidates(self) -> tuple[SubtreeCandidate, ...]:
        return tuple(self.candidates[index] for index in self.selected_indices)

    @property
    def selected_path_ids(self) -> tuple[tuple[int, ...], ...]:
        return tuple(candidate.path_ids for candidate in self.selected_candidates)

    @property
    def selected_count(self) -> int:
        return len(self.selected_indices)

    @property
    def selected_node_ids(self) -> tuple[int, ...]:
        return tuple(
            node_id
            for candidate in self.selected_candidates
            for node_id in candidate.path_ids
        )

    def to_dict(self) -> dict[str, Any]:
        selected = set(self.selected_indices)
        return {
            "primary_path_length_um": self.primary_path_length,
            "relative_length": self.relative_length,
            "subtree_fraction": self.subtree_fraction,
            "max_length_um": self.max_length,
            "min_total_length_um": self.min_total_length,
            "relative_length_threshold_um": self.relative_length_threshold,
            "scale_passed": self.scale_passed,
            "selected_indices": list(self.selected_indices),
            "selected_count": self.selected_count,
            "reason": self.reason,
            "candidates": [
                {
                    **candidate.to_dict(),
                    "selected": index in selected,
                }
                for index, candidate in enumerate(self.candidates)
            ],
        }


def _validate_fraction(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number in [0, 1]") from exc
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return number


def find_attached_subtrees(
    tree: Tree,
    primary_path_ids: Sequence[int],
    *,
    include_terminal: bool = False,
) -> tuple[AttachedSubtree, ...]:
    """Identify off-path children attached to internal primary-path nodes.

    The primary path must be ordered root/soma first.  Its children that are
    not on the path become roots of candidate subtrees.  The terminal node's
    children are omitted unless ``include_terminal`` is true.
    """
    path = tuple(int(node_id) for node_id in primary_path_ids)
    if not path:
        raise ValueError("primary_path_ids must not be empty")
    for node_id in path:
        tree.node(node_id)  # validate identifier
    path_set = set(path)
    attachment_nodes = path if include_terminal else path[:-1]

    attachments: list[AttachedSubtree] = []
    for node_id in attachment_nodes:
        for child in tree.children(node_id):
            if child.id not in path_set:
                attachments.append(
                    AttachedSubtree(
                        attachment_id=int(node_id),
                        root_id=int(child.id),
                    )
                )
    return tuple(attachments)


def build_subtree_candidates(
    tree: Tree,
    primary_path_ids: Sequence[int],
    *,
    tau_factor: float = 0.8,
    primary_fallback_fraction: float = 0.5,
    terminal_density_guard: bool = True,
    include_terminal: bool = False,
) -> tuple[SubtreeCandidate, ...]:
    """Extract each attached subtree's primary path with the same procedure."""
    attachments = find_attached_subtrees(
        tree,
        primary_path_ids,
        include_terminal=include_terminal,
    )
    return tuple(
        SubtreeCandidate(
            attachment_id=attachment.attachment_id,
            root_id=attachment.root_id,
            primary=extract_primary_path(
                tree,
                root_id=attachment.root_id,
                tau_factor=tau_factor,
                primary_fallback_fraction=primary_fallback_fraction,
                terminal_density_guard=terminal_density_guard,
            ),
        )
        for attachment in attachments
    )


def select_subtree_candidates(
    candidates: Sequence[SubtreeCandidate],
    primary_path_length: float,
    *,
    relative_length: float = 0.5,
    subtree_fraction: float = 0.1,
) -> SubtreeSelection:
    """Apply the scale gate and relative-length criterion.

    The comparisons are inclusive, following Algorithm 1:
    ``max_i(L_i) >= subtree_fraction * Length(P)`` and
    ``L_i >= relative_length * max_j(L_j)``.  A zero-length leaf branch is not
    selected, because adding it would not extend the skeleton.
    """
    try:
        primary_length = float(primary_path_length)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "primary_path_length must be a finite non-negative number"
        ) from exc
    if not math.isfinite(primary_length) or primary_length < 0.0:
        raise ValueError("primary_path_length must be a finite non-negative number")
    relative = _validate_fraction("relative_length", relative_length)
    fraction = _validate_fraction("subtree_fraction", subtree_fraction)

    candidate_tuple = tuple(candidates)
    min_total_length = fraction * primary_length
    if not candidate_tuple:
        return SubtreeSelection(
            candidates=(),
            primary_path_length=primary_length,
            relative_length=relative,
            subtree_fraction=fraction,
            selected_indices=(),
            max_length=0.0,
            min_total_length=float(min_total_length),
            relative_length_threshold=None,
            scale_passed=False,
            reason="no_attached_subtrees",
        )

    lengths = tuple(float(candidate.length) for candidate in candidate_tuple)
    max_length = max(lengths)
    relative_threshold = relative * max_length
    scale_passed = bool(max_length >= min_total_length)

    if max_length <= 0.0:
        reason = "no_positive_length_candidates"
        selected_indices: tuple[int, ...] = ()
    elif not scale_passed:
        reason = "below_subtree_fraction"
        selected_indices = ()
    else:
        selected_indices = tuple(
            index
            for index, length in enumerate(lengths)
            if length > 0.0 and length >= relative_threshold
        )
        reason = "selected" if selected_indices else "no_candidate_meets_relative_length"

    return SubtreeSelection(
        candidates=candidate_tuple,
        primary_path_length=primary_length,
        relative_length=relative,
        subtree_fraction=fraction,
        selected_indices=selected_indices,
        max_length=float(max_length),
        min_total_length=float(min_total_length),
        relative_length_threshold=float(relative_threshold),
        scale_passed=scale_passed,
        reason=reason,
    )


def extract_subtree_selection(
    tree: Tree,
    primary_path_ids: Sequence[int],
    primary_path_length: float,
    *,
    tau_factor: float = 0.8,
    primary_fallback_fraction: float = 0.5,
    terminal_density_guard: bool = True,
    relative_length: float = 0.5,
    subtree_fraction: float = 0.1,
    include_terminal: bool = False,
) -> SubtreeSelection:
    """Convenience wrapper: build candidates and apply both filters."""
    candidates = build_subtree_candidates(
        tree,
        primary_path_ids,
        tau_factor=tau_factor,
        primary_fallback_fraction=primary_fallback_fraction,
        terminal_density_guard=terminal_density_guard,
        include_terminal=include_terminal,
    )
    return select_subtree_candidates(
        candidates,
        primary_path_length,
        relative_length=relative_length,
        subtree_fraction=subtree_fraction,
    )
