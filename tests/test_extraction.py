"""Tests for SWC parsing, tree operations, and Algorithm 1 extraction."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from axonal_principal_skeleton.extraction import (
    ExtractionConfig,
    compute_density_profile,
    cut_by_type,
    cutoff_bifurcation,
    extract_principal_skeleton,
    find_farthest_leaf,
    gaussian_kde_density,
    load_extraction_config,
    scott_bandwidth,
)
from axonal_principal_skeleton.extraction.tree import (
    SWCCycleError,
    SWCFormatError,
    Tree,
    parse_swc,
    read_swc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_swc(path: Path, text: str) -> Path:
    path.write_text(text, encoding="ascii")
    return path


def test_parse_builds_parent_child_topology_and_branch_nodes() -> None:
    tree = parse_swc(
        """
        # id type x y z r pid
        1 1 0 0 0 5 -1
        2 3 10 0 0 1 1
        3 3 10 10 0 1 1
        4 3 20 0 0 1 2
        5 3 20 10 0 1 2
        """
    )

    assert tree.n_nodes == 5
    assert len(tree) == 5
    assert tree.root_id == 1
    assert tree.root.id == 1
    assert tree.root.type == 1
    assert tree.root.r == 5
    assert tree.root.parent() is None
    assert tree.root.parent_id == -1

    assert [child.id for child in tree.root.children()] == [2, 3]
    assert [child.id for child in tree.node(2).children()] == [4, 5]
    assert tree.node(3).children() == []
    assert tree.parent(4).id == 2

    assert tree.leaf_ids.tolist() == [3, 4, 5]
    assert [node.id for node in tree.leaves] == [3, 4, 5]
    assert tree.bifurcation_ids.tolist() == [1, 2]
    assert [node.id for node in tree.bifurcations] == [1, 2]

    assert tree.node(3).is_leaf()
    assert not tree.node(3).is_bifurcation()
    assert tree.node(2).is_bifurcation()
    assert not tree.node(2).is_leaf()
    assert not tree.root.is_leaf()

    assert tree.node(4).xyz().tolist() == [20.0, 0.0, 0.0]
    assert tree.node(4).parent_id == 2
    assert tree[4].id == 4


def test_path_distances_use_tree_edges_not_straight_lines() -> None:
    tree = parse_swc(
        """
        1 1 0 0 0 5 -1
        2 3 10 0 0 1 1
        3 3 10 10 0 1 2
        4 3 20 0 0 1 2
        """
    )

    assert tree.edge_length(1) == 0.0
    assert tree.distance_to_root(1) == 0.0
    assert tree.distance_to_root(2) == 10.0
    assert tree.distance_to_root(3) == 20.0
    assert tree.distance_to_root(4) == 20.0
    assert tree.total_length == pytest.approx(10.0 + 10.0 + 10.0)
    assert tree.length() == tree.total_length
    assert tree.path_length() == tree.total_length
    assert tree.path_length(4) == tree.distance_to_root(4)

    # The straight-line distance between 3 and 4 is sqrt(200); the tree path
    # goes through node 2 and is longer.
    straight = math.dist(tree.node(3).xyz(), tree.node(4).xyz())
    path = tree.path_distance(3, 4)
    assert straight == pytest.approx(math.sqrt(200.0))
    assert path == pytest.approx(20.0)
    assert path > straight

    assert tree.lca(3, 4).id == 2
    assert tree.lca(4, 2).id == 2
    assert tree.lca(4, 4).id == 4
    assert [node.id for node in tree.path_to_root(4)] == [1, 2, 4]
    assert [node.id for node in tree.get_path_to_soma(3)] == [1, 2, 3]


def test_sparse_ids_forward_parent_references_and_root_not_first(tmp_path: Path) -> None:
    path = _write_swc(
        tmp_path / "sparse.swc",
        """
        5 3 20 0 0 0.5 100
        100 1 0 0 0 5 -1
        200 3 10 0 0 0.5 100
        """,
    )
    tree = read_swc(path)

    assert tree.root_id == 100
    assert tree.root.id == 100
    assert tree.source == str(path.resolve())
    assert [node.id for node in tree.root.children()] == [5, 200]
    assert tree.leaf_ids.tolist() == [5, 200]
    assert tree.bifurcation_ids.tolist() == [100]
    assert tree.distance_to_root(5) == 20.0
    assert tree.distance_to_root(200) == 10.0
    assert tree.path_distance(5, 200) == 30.0
    assert tree.lca(5, 200).id == 100


def test_comments_commas_extra_columns_and_zero_root_marker() -> None:
    tree = parse_swc(
        """
        # generated example
        1,1,0,0,0,2,0
        2,3,10,0,0,1,1,extra,columns
        3,3,10,10,0,1,1
        """
    )

    assert tree.comments == ["generated example"]
    assert tree.root_id == 1
    assert tree.root.parent() is None
    assert tree.leaf_ids.tolist() == [2, 3]
    assert tree.bifurcation_ids.tolist() == [1]


def test_single_node_tree_is_a_leaf(tmp_path: Path) -> None:
    tree = Tree.from_swc(
        _write_swc(tmp_path / "single.swc", "1 1 0 0 0 2 -1\n")
    )

    assert tree.n_nodes == 1
    assert tree.root.is_leaf()
    assert tree.root.is_bifurcation() is False
    assert tree.leaf_ids.tolist() == [1]
    assert tree.bifurcation_ids.size == 0
    assert tree.total_length == 0.0


def test_subtree_and_method_style_aliases() -> None:
    tree = parse_swc(
        """
        1 1 0 0 0 1 -1
        2 3 1 0 0 1 1
        3 3 1 1 0 1 2
        4 3 2 0 0 1 1
        """
    )

    assert {node.id for node in tree.get_tips()} == {3, 4}
    assert [node.id for node in tree.get_leaves()] == [3, 4]
    assert [node.id for node in tree.get_bifurcations()] == [1]
    assert set(tree.subtree_ids(2).tolist()) == {2, 3}
    assert set(tree.subtree_ids(tree.node(1)).tolist()) == {1, 2, 3, 4}


def test_long_chain_is_processed_without_recursion() -> None:
    lines = ["1 1 0 0 0 1 -1"]
    for node_id in range(2, 3001):
        lines.append(f"{node_id} 3 {node_id - 1} 0 0 1 {node_id - 1}")
    tree = parse_swc("\n".join(lines))

    assert tree.n_nodes == 3000
    assert tree.leaf_ids.tolist() == [3000]
    assert tree.bifurcation_ids.size == 0
    assert tree.distance_to_root(3000) == pytest.approx(2999.0)
    assert tree.total_length == pytest.approx(2999.0)
    assert len(tree.path_to_root(3000)) == 3000


@pytest.mark.parametrize(
    ("text", "error_type", "message"),
    [
        (
            "1 1 0 0 0 1 -1\n2 3 1 0 0 1 3\n3 3 1 1 0 1 2\n",
            SWCCycleError,
            "connected acyclic",
        ),
        (
            "1 1 0 0 0 1 -1\n2 3 1 0 0 1 2\n3 3 1 1 0 1 3\n",
            SWCCycleError,
            "own parent",
        ),
        (
            "1 1 0 0 0 1 2\n2 3 1 0 0 1 1\n",
            SWCCycleError,
            "no root",
        ),
        (
            "1 1 0 0 0 1 -1\n2 3 1 0 0 1 -1\n",
            SWCFormatError,
            "multiple roots",
        ),
        (
            "1 1 0 0 0 1 -1\n2 3 1 0 0 1 99\n",
            SWCFormatError,
            "missing parent",
        ),
        (
            "1 1 0 0 0 1 -1\n1 3 1 0 0 1 1\n",
            SWCFormatError,
            "duplicate",
        ),
        (
            "1 1 0 0 0 1 -1\n2 3 1 0 0 1\n",
            SWCFormatError,
            "at least 7 columns",
        ),
        ("# only a comment\n", SWCFormatError, "no data rows"),
    ],
)
def test_malformed_or_non_tree_swc_is_rejected(
    text: str, error_type: type[Exception], message: str
) -> None:
    with pytest.raises(error_type, match=message):
        parse_swc(text)


def test_unknown_node_id_raises_key_error() -> None:
    tree = parse_swc("1 1 0 0 0 1 -1\n")

    with pytest.raises(KeyError, match="unknown SWC node id"):
        tree.node(999)


# ---------------------------------------------------------------------------
# Algorithm 1 extraction
# ---------------------------------------------------------------------------
def _synthetic_axon_text() -> str:
    """Build a deterministic axon with a dense terminal bifurcation cluster.

    Longest path: ids 1..101 at x=0..100 (length 100).
    Bifurcations along it (leaf -> soma): x=90, 80, 70, 60, 30, 10.
    The KDE peak selects x=60 (id 61) as the truncation node, leaving a
    primary path of length 60.  Two internal subtrees are attached at x=10
    (id 11, candidate length 35) and x=30 (id 31, candidate length 15).
    """

    lines = ["# synthetic Algorithm 1 axon"]
    for x in range(101):
        node_id = x + 1
        parent_id = -1 if x == 0 else x
        node_type = 1 if x == 0 else 2
        lines.append(f"{node_id} {node_type} {x} 0 0 0.5 {parent_id}")

    # Length-35 branch attached at x=10 (id 11).
    for node_id, y, parent_id in (
        (201, 10, 11),
        (202, 20, 201),
        (203, 30, 202),
        (204, 40, 203),
        (205, 45, 204),
    ):
        lines.append(f"{node_id} 2 10 {y} 0 0.5 {parent_id}")

    # Length-15 branch attached at x=30 (id 31).
    for node_id, y, parent_id in (
        (301, 5, 31),
        (302, 10, 301),
        (303, 15, 302),
        (304, 20, 303),
    ):
        lines.append(f"{node_id} 2 30 {y} 0 0.5 {parent_id}")

    # Short terminal twigs make x=60, 70, 80, 90 branching but do not beat
    # the farthest leaf at x=100.
    for node_id, x in ((401, 60), (402, 70), (403, 80), (404, 90)):
        lines.append(f"{node_id} 2 {x} 1 0 0.5 {x + 1}")

    return "\n".join(lines) + "\n"


def _synthetic_full_neuron_text() -> str:
    """Add a long type-3 dendrite that would win if the axon were not isolated."""
    return _synthetic_axon_text() + "501 3 0 200 0 0.5 1\n"


def _terminal_guard_axon_text() -> str:
    """Four path bifurcations at leaf-ward positions 10, 20, 30, and 32.

    The KDE peak includes the soma-most bifurcation, which triggers the
    reference workflow's terminal guard and retains the full initial path.
    """

    lines = ["# terminal-guard synthetic axon"]
    for x in range(101):
        node_id = x + 1
        parent_id = -1 if x == 0 else x
        node_type = 1 if x == 0 else 2
        lines.append(f"{node_id} {node_type} {x} 0 0 0.5 {parent_id}")
    for node_id, x in ((401, 90), (402, 80), (403, 70), (404, 68)):
        lines.append(f"{node_id} 2 {x} 1 0 0.5 {x + 1}")
    return "\n".join(lines) + "\n"


def test_cut_by_type_keeps_type_and_ancestors_for_axon_isolation() -> None:
    tree = parse_swc(_synthetic_full_neuron_text())

    axon = cut_by_type(tree, 2)
    assert axon.n_nodes == 114
    assert 501 not in set(axon.ids.tolist())
    assert axon.root_id == 1
    assert axon.root.type == 1
    assert set(axon.types.tolist()) == {1, 2}
    assert find_farthest_leaf(axon) == 101
    assert axon.total_length < tree.total_length


def test_extraction_config_matches_algorithm_defaults() -> None:
    config = load_extraction_config(REPO_ROOT / "configs" / "extraction.yaml")

    assert config.tau_factor == pytest.approx(0.8)
    assert config.relative_length == pytest.approx(0.5)
    assert config.subtree_fraction == pytest.approx(0.1)
    assert config.primary_fallback_fraction == pytest.approx(0.5)
    assert config.terminal_density_guard is True
    assert config.include_terminal_subtrees is False
    assert config.skeleton_type == 6


def test_extraction_config_rejects_unknown_or_invalid_values() -> None:
    with pytest.raises(ValueError, match="tau_factor"):
        ExtractionConfig(tau_factor=1.5)
    with pytest.raises(ValueError, match="subtree_fraction"):
        ExtractionConfig(subtree_fraction=-0.1)
    with pytest.raises(ValueError, match="unknown"):
        ExtractionConfig.from_mapping({"tau_factor": 0.8, "typo": 1})


def test_scott_kde_baseline_and_density_cutoff() -> None:
    positions = np.array([10.0, 20.0, 30.0, 40.0, 70.0, 90.0])
    profile = compute_density_profile(positions, tau_factor=0.8)

    expected_bandwidth = np.std(positions, ddof=1) * positions.size ** (-0.2)
    # Closed-form Eq. (path_kde), independent of the implementation under test.
    z = (positions[:, None] - positions[None, :]) / expected_bandwidth
    expected_density = (
        np.exp(-0.5 * z * z).sum(axis=1)
        / (positions.size * expected_bandwidth * np.sqrt(2.0 * np.pi))
    )

    assert scott_bandwidth(positions) == pytest.approx(expected_bandwidth)
    assert profile.bandwidth == pytest.approx(expected_bandwidth)
    np.testing.assert_allclose(
        gaussian_kde_density(positions), expected_density, rtol=1e-12, atol=1e-15
    )
    np.testing.assert_allclose(profile.density, expected_density, rtol=1e-12, atol=1e-15)

    expected_baseline = expected_density - expected_density.min()
    np.testing.assert_allclose(profile.baseline, expected_baseline, atol=1e-15)
    assert min(profile.baseline) == pytest.approx(0.0)
    assert profile.threshold == pytest.approx(0.8 * expected_baseline.max())
    assert profile.qualifying_indices == (1, 2, 3)

    # Positions are ordered leaf -> soma; the last qualifying node is selected.
    bifurcations_leaf_to_soma = (91, 81, 71, 61, 31, 11)
    assert cutoff_bifurcation(profile, bifurcations_leaf_to_soma) == 61


def test_density_truncation_requires_more_than_one_qualifying_bifurcation() -> None:
    profile = compute_density_profile([10.0, 20.0, 30.0])
    assert profile.qualifying_indices == (1,)

    assert cutoff_bifurcation(profile, (31, 21, 11)) is None

    degenerate = compute_density_profile([5.0, 5.0, 5.0])
    assert degenerate.is_degenerate
    assert degenerate.qualifying_indices == ()


def test_algorithm_one_on_synthetic_axon() -> None:
    tree = parse_swc(_synthetic_axon_text())
    result = extract_principal_skeleton(tree)
    primary = result.primary
    selection = result.selection

    assert primary.farthest_leaf_id == 101
    assert primary.initial_path_ids == tuple(range(1, 102))
    assert primary.initial_length == pytest.approx(100.0)
    assert primary.bifurcation_ids == (91, 81, 71, 61, 31, 11)

    assert primary.density_profile is not None
    assert primary.density_profile.positions == pytest.approx(
        (10.0, 20.0, 30.0, 40.0, 70.0, 90.0)
    )
    assert primary.qualifying_bifurcation_ids == (81, 71, 61)
    assert primary.cutoff_id == 61
    assert primary.truncated is True
    assert primary.fallback_reason == ""
    assert primary.path_ids == tuple(range(1, 62))
    assert primary.path_length == pytest.approx(60.0)

    assert [candidate.attachment_id for candidate in selection.candidates] == [11, 31]
    assert [candidate.root_id for candidate in selection.candidates] == [201, 301]
    assert [candidate.length for candidate in selection.candidates] == pytest.approx(
        [35.0, 15.0]
    )
    assert selection.candidates[0].path_ids == (201, 202, 203, 204, 205)
    assert selection.candidates[1].path_ids == (301, 302, 303, 304)

    # Children of the terminal primary-path node (x=60) are intentionally not
    # candidates; they are the dense terminal arbor the KDE step stopped at.
    assert 62 not in {candidate.root_id for candidate in selection.candidates}
    assert 401 not in {candidate.root_id for candidate in selection.candidates}

    assert selection.max_length == pytest.approx(35.0)
    assert selection.min_total_length == pytest.approx(6.0)
    assert selection.relative_length_threshold == pytest.approx(17.5)
    assert selection.scale_passed is True
    assert selection.selected_indices == (0,)
    assert selection.selected_count == 1
    assert selection.reason == "selected"

    assert result.skeleton_ids == tuple(range(1, 62)) + (201, 202, 203, 204, 205)
    assert result.n_nodes == 66
    assert result.skeleton_length == pytest.approx(105.0)

    # Extraction is read-only with respect to the input tree.
    assert all(tree.node(node_id).type == 2 for node_id in range(2, 101))

    # The complete intermediate record is JSON-serializable.
    json.dumps(result.to_dict())


def test_terminal_density_guard_and_primary_length_fallback() -> None:
    terminal_tree = parse_swc(_terminal_guard_axon_text())
    terminal_result = extract_principal_skeleton(terminal_tree)
    assert terminal_result.primary.density_profile is not None
    assert terminal_result.primary.density_profile.qualifying_indices == (2, 3)
    assert terminal_result.primary.fallback_reason == "terminal_bifurcation_qualifies"
    assert terminal_result.primary.cutoff_id == 101
    assert terminal_result.primary.truncated is False
    assert terminal_result.primary.path_length == pytest.approx(100.0)

    # Disabling both reference safeguards exposes the literal pseudocode result.
    literal = extract_principal_skeleton(
        terminal_tree,
        terminal_density_guard=False,
        primary_fallback_fraction=0.0,
    )
    assert literal.primary.fallback_reason == ""
    assert literal.primary.cutoff_id == 69
    assert literal.primary.truncated is True
    assert literal.primary.path_length == pytest.approx(68.0)

    # Forcing a high minimum-retention fraction must also keep the full path.
    fallback = extract_principal_skeleton(
        parse_swc(_synthetic_axon_text()),
        primary_fallback_fraction=0.9,
    )
    assert fallback.primary.fallback_reason == "below_primary_fallback_fraction"
    assert fallback.primary.cutoff_id == 101
    assert fallback.primary.truncated is False
    assert fallback.primary.path_length == pytest.approx(100.0)


def test_subtree_scale_gate_and_inclusive_relative_length() -> None:
    tree = parse_swc(_synthetic_axon_text())

    gated = extract_principal_skeleton(tree, subtree_fraction=0.6)
    assert gated.selection.max_length == pytest.approx(35.0)
    assert gated.selection.min_total_length == pytest.approx(36.0)
    assert gated.selection.scale_passed is False
    assert gated.selection.selected_count == 0
    assert gated.selection.reason == "below_subtree_fraction"
    assert gated.skeleton_ids == tuple(range(1, 62))

    # Equality at the scale gate is sufficient: max(L_i) == 35 and
    # 0.1 * 60 = 6 for the default; 35 / 60 makes this an equality test.
    at_scale_gate = extract_principal_skeleton(
        tree, subtree_fraction=35.0 / 60.0
    )
    assert at_scale_gate.selection.min_total_length == pytest.approx(35.0)
    assert at_scale_gate.selection.scale_passed is True
    assert at_scale_gate.selection.selected_count == 1

    # The shorter candidate has length exactly 0.5 * max; the criterion is
    # inclusive, so both candidates are retained at this threshold.
    inclusive = extract_principal_skeleton(tree, relative_length=15.0 / 35.0)
    assert inclusive.selection.relative_length_threshold == pytest.approx(15.0)
    assert inclusive.selection.selected_indices == (0, 1)


def test_skeleton_swc_output_is_connected_and_typed(tmp_path: Path) -> None:
    result = extract_principal_skeleton(parse_swc(_synthetic_axon_text()))
    output = result.write_swc(tmp_path / "skeleton.swc")
    skeleton = read_swc(output)

    assert skeleton.root_id == 1
    assert skeleton.n_nodes == result.n_nodes == 66
    assert set(skeleton.ids.tolist()) == set(result.skeleton_ids)
    assert np.all(skeleton.types == 6)
    assert skeleton.total_length == pytest.approx(result.skeleton_length)
    assert skeleton.total_length == pytest.approx(105.0)
    selected = set(result.skeleton_ids)
    for node in skeleton:
        if node.id != skeleton.root_id:
            assert node.parent_id in selected

    text = output.read_text(encoding="utf-8")
    assert "# tau_factor=0.8" in text
    assert "# selected_subtrees=1" in text


def test_single_node_tree_is_a_valid_principal_skeleton() -> None:
    tree = parse_swc("1 1 0 0 0 1 -1\n")
    result = extract_principal_skeleton(tree)

    assert result.primary.farthest_leaf_id == 1
    assert result.primary.bifurcation_ids == ()
    assert result.primary.density_profile is None
    assert result.primary.fallback_reason == "no_bifurcations_on_initial_path"
    assert result.selection.candidates == ()
    assert result.selection.reason == "no_attached_subtrees"
    assert result.skeleton_ids == (1,)
    assert result.skeleton_length == pytest.approx(0.0)


def test_requested_short_import_path_exposes_the_algorithm() -> None:
    from extraction import extract_principal_skeleton as short_extract
    from extraction.skeleton import extract_principal_skeleton as short_module_extract

    assert short_extract is extract_principal_skeleton
    assert short_module_extract is extract_principal_skeleton


def _load_extraction_script():
    script_path = REPO_ROOT / "scripts" / "02_extract_skeletons.py"
    spec = importlib.util.spec_from_file_location(
        "extraction_batch_script_under_test", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_batch_script_writes_swc_and_step_diagnostics(tmp_path: Path) -> None:
    input_file = _write_swc(tmp_path / "axon.swc", _synthetic_axon_text())
    output_dir = tmp_path / "skeletons"
    script = _load_extraction_script()

    exit_code = script.main(
        [
            "--input",
            str(input_file),
            "--output",
            str(output_dir),
            "--config",
            str(REPO_ROOT / "configs" / "extraction.yaml"),
            "--inspect",
            "1",
            "--no-preview",
        ]
    )
    assert exit_code == 0

    skeleton_path = output_dir / "axon_principal.swc"
    assert skeleton_path.is_file()
    skeleton = read_swc(skeleton_path)
    assert skeleton.n_nodes == 66
    assert np.all(skeleton.types == 6)

    summary_json = json.loads(
        (output_dir / "extraction_summary.json").read_text(encoding="utf-8")
    )
    assert summary_json["counts"] == {
        "discovered": 1,
        "total": 1,
        "extracted": 1,
        "skipped": 0,
        "failed": 0,
    }
    assert summary_json["inspected"] == 1

    with (output_dir / "extraction_summary.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert rows[0]["skeleton_nodes"] == "66"
    assert rows[0]["primary_cutoff_id"] == "61"

    report = json.loads(
        (output_dir / "intermediates" / "axon_principal.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["primary_path"]["cutoff_id"] == 61
    assert report["primary_path"]["truncated"] is True
    assert report["subtree_selection"]["selected_count"] == 1
    assert report["skeleton"]["n_nodes"] == 66
    assert report["input_file"].endswith("axon.swc")

    with (
        output_dir / "intermediates" / "axon_principal_density.csv"
    ).open(encoding="utf-8", newline="") as handle:
        density_rows = list(csv.DictReader(handle))
    assert len(density_rows) == 6
    assert [row["node_id"] for row in density_rows] == [
        "91",
        "81",
        "71",
        "61",
        "31",
        "11",
    ]
    assert [row["is_qualifying"] for row in density_rows] == [
        "false",
        "true",
        "true",
        "true",
        "false",
        "false",
    ]
    assert not (output_dir / "intermediates" / "axon_principal.png").exists()


def test_batch_script_isolates_axon_by_default(tmp_path: Path) -> None:
    input_file = _write_swc(
        tmp_path / "whole_neuron.swc", _synthetic_full_neuron_text()
    )
    output_dir = tmp_path / "axon_filtered"
    script = _load_extraction_script()

    exit_code = script.main(
        [
            "--input",
            str(input_file),
            "--output",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    skeleton = read_swc(output_dir / "whole_neuron_principal.swc")
    assert 501 not in set(skeleton.ids.tolist())
    assert skeleton.n_nodes == 66
    assert skeleton.root_id == 1

    summary = json.loads(
        (output_dir / "extraction_summary.json").read_text(encoding="utf-8")
    )
    assert summary["axon_type"] == 2
    with (output_dir / "extraction_summary.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["n_nodes_input"] == "114"
    assert rows[0]["warning"] == ""


def test_batch_script_manifest_mode_filters_non_valid_rows(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_swc(raw_dir / "axon.swc", _synthetic_axon_text())
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["dataset_id", "swc_file", "status"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "dataset_id": "peng2021",
                "swc_file": "raw/axon.swc",
                "status": "valid",
            }
        )
        writer.writerow(
            {
                "dataset_id": "peng2021",
                "swc_file": "raw/ignored.swc",
                "status": "special_structure",
            }
        )

    output_dir = tmp_path / "manifest_skeletons"
    script = _load_extraction_script()
    exit_code = script.main(
        [
            "--manifest",
            str(manifest),
            "--data-dir",
            str(tmp_path),
            "--output",
            str(output_dir),
            "--datasets",
            "peng2021",
        ]
    )

    assert exit_code == 0
    assert (output_dir / "peng2021" / "axon_principal.swc").is_file()
    with (output_dir / "extraction_summary.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["dataset_id"] == "peng2021"
    assert rows[0]["status"] == "ok"
