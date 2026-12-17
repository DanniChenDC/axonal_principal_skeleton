"""Tests for the Gao, Liu, and Petkantchin baseline decompositions."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from axonal_principal_skeleton.baselines import (
    GaoConfig,
    LiuConfig,
    PetkantchinConfig,
    extract_gao_skeleton,
    extract_liu_skeleton,
    extract_petkantchin_skeleton,
    load_gao_config,
    load_liu_config,
    load_petkantchin_config,
)
from axonal_principal_skeleton.extraction.tree import (
    cut_by_type,
    parse_swc,
    read_swc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_swc(path: Path, text: str) -> Path:
    path.write_text(text.strip() + "\n", encoding="ascii")
    return path


# A primary axon 1-2-3-4 with a shorter side branch 1-2-5-(6,7).  The side
# branch's two children violate the Gao angle rule, so 5 is the longest
# first-order collateral.  Node 8 is a long dendrite and must be isolated.
GAO_AXON_TEXT = """
1 1 0 0 0 1 -1
2 2 10 0 0 1 1
3 2 20 0 0 1 2
4 2 30 0 0 1 3
5 2 10 5 0 1 2
6 2 15 5 0 1 5
7 2 15 10 0 1 5
8 3 0 200 0 1 1
"""

# Two nearby tips (4 and 7) whose LCA is 2.  Their reference path-distance is
# 20 um, so they cluster at the default thresholds and only node 2 is shared.
PETKANTCHIN_AXON_TEXT = """
1 1 0 0 0 1 -1
2 2 10 0 0 1 1
3 2 20 0 0 1 2
4 2 30 0 0 1 3
6 2 10 10 0 1 2
7 2 20 10 0 1 6
"""

# A five-node tree used by the Liu fallback/shared-path tests.
LIU_SMALL_TEXT = """
1 1 0 0 0 1 -1
2 2 10 0 0 1 1
3 2 0 10 0 1 1
4 2 20 0 0 1 2
5 2 20 10 0 1 2
"""


def _load_baseline_script():
    script_path = REPO_ROOT / "scripts" / "03_run_baselines.py"
    spec = importlib.util.spec_from_file_location(
        "baseline_batch_script_under_test", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_gao_uses_farthest_primary_path_and_longest_collateral(tmp_path: Path) -> None:
    tree = parse_swc(GAO_AXON_TEXT)
    result = extract_gao_skeleton(tree)

    # The type-3 dendrite is excluded; the farthest axon tip is 4.
    assert 8 not in set(result.tree.ids.tolist())
    assert result.metadata["farthest_leaf_id"] == 4
    assert result.metadata["primary_path_source"] == "farthest_leaf"
    assert result.primary_path_ids == (1, 2, 3, 4)
    assert result.selected_branch_ids == (5,)
    assert set(result.skeleton_ids) == {2, 3, 4, 5}
    # Both children of the rejected bifurcation were marked discard.
    assert result.types[result.tree.ids.tolist().index(6)] == 0
    assert result.types[result.tree.ids.tolist().index(7)] == 0
    assert result.types[result.tree.ids.tolist().index(1)] == 5

    output = result.write_swc(tmp_path / "gao.swc")
    written = read_swc(output)
    assert written.n_nodes == result.tree.n_nodes
    assert written.root_id == 1
    assert written.root.type == 5
    assert written.node(2).type == 6
    assert written.node(5).type == 6
    assert written.node(6).type == 0
    marked = {node.id for node in written if node.type == 6}
    assert marked == set(result.skeleton_ids)
    # The marked SWC is the complete isolated axon, including unselected tips.
    assert 8 not in set(written.ids.tolist())
    assert cut_by_type(written, 6).root_id == written.root_id


def test_liu_simplification_matches_reference_drop_and_shared_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from axonal_principal_skeleton.baselines import liu as liu_module

    tree = parse_swc(LIU_SMALL_TEXT)
    simplified = liu_module.build_simplified_nodes(tree, drop_last=True)
    simplified_ids = [int(tree.ids[index]) for index in simplified]
    # Addition order is root, 3, 4, 2, 5; the reference drops the last added
    # node (5), leaving root plus 2, 3, and 4 in storage order.
    assert simplified_ids == [1, 2, 3, 4]
    assert liu_module.build_simplified_nodes(tree, drop_last=False) == tuple(
        sorted(liu_module.build_simplified_nodes(tree, drop_last=False))
    )
    assert 5 in [
        int(tree.ids[index])
        for index in liu_module.build_simplified_nodes(tree, drop_last=False)
    ]

    labels = np.asarray([0, 1, 2, 1], dtype=np.int64)
    monkeypatch.setattr(
        liu_module,
        "adaptive_spectral_clustering",
        lambda *args, **kwargs: (labels, 3, 0.0),
    )
    result = extract_liu_skeleton(
        tree,
        {"drop_last_simplified_node": True, "sort_nodes": False},
    )
    # Cluster {2, 4} shares root->2; singleton {3} shares root->3.  The root
    # stays soma type 5.
    assert set(result.skeleton_ids) == {2, 3}
    assert result.metadata["spectral_failed"] is False
    assert result.metadata["n_clusters"] == 3
    assert result.types[result.tree.ids.tolist().index(1)] == 5


def test_swcgeom_style_node_sorting_matches_reference_dfs_order() -> None:
    from axonal_principal_skeleton.baselines.common import sort_nodes_like_swcgeom

    tree = parse_swc(LIU_SMALL_TEXT)
    sorted_tree = sort_nodes_like_swcgeom(tree)
    # The reference traverses children through a stack, so the last child is
    # visited first: root, node 3, node 2, node 5, node 4.
    assert sorted_tree.ids.tolist() == [0, 1, 2, 3, 4]
    assert sorted_tree.parent_ids.tolist() == [-1, 0, 0, 2, 2]
    assert sorted_tree.xyz[:, 0].tolist() == [0.0, 0.0, 10.0, 20.0, 20.0]


def test_liu_falls_back_to_first_ten_nodes_when_clustering_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from axonal_principal_skeleton.baselines import liu as liu_module

    tree = parse_swc(LIU_SMALL_TEXT)
    monkeypatch.setattr(
        liu_module,
        "adaptive_spectral_clustering",
        lambda *args, **kwargs: None,
    )
    result = extract_liu_skeleton(tree, {"sort_nodes": False})
    assert result.metadata["spectral_failed"] is True
    assert set(result.skeleton_ids) == {2, 3, 4, 5}
    assert result.types[result.tree.ids.tolist().index(1)] == 5


def test_liu_actual_spectral_path_runs_on_a_balanced_axon() -> None:
    # Importing scikit-learn under this older pytest's assertion-rewrite hook
    # can deadlock on Windows.  Exercise the real sklearn path in a clean
    # subprocess so the test still covers it without depending on the hook.
    code = r"""
import json
import sys
sys.path.insert(0, sys.argv[1])
from axonal_principal_skeleton.baselines import extract_liu_skeleton
from axonal_principal_skeleton.extraction.tree import parse_swc
lines = ["1 1 0 0 0 1 -1"]
for node_id in range(2, 16):
    parent = node_id // 2
    x = (node_id % 16) * 10.0
    y = (node_id // 16) * 10.0
    z = (node_id % 5) * 5.0
    lines.append(f"{node_id} 2 {x} {y} {z} 1 {parent}")
tree = parse_swc("\n".join(lines))
result = extract_liu_skeleton(tree)
print(json.dumps({
    "n_nodes": result.tree.n_nodes,
    "n_simplified_nodes": result.metadata["n_simplified_nodes"],
    "spectral_failed": result.metadata["spectral_failed"],
    "n_clusters": result.metadata["n_clusters"],
    "n_skeleton_nodes": result.n_skeleton_nodes,
    "root_type": result.types[0],
}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", code, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["n_nodes"] == 15
    assert payload["n_simplified_nodes"] == 14
    assert payload["spectral_failed"] is False
    assert 2 <= payload["n_clusters"] <= 10
    assert payload["n_skeleton_nodes"] > 0
    assert payload["root_type"] == 5


def test_petkantchin_clusters_nearby_tips_and_keeps_their_shared_path() -> None:
    tree = parse_swc(PETKANTCHIN_AXON_TEXT)
    result = extract_petkantchin_skeleton(tree)
    assert result.metadata["n_leaves_used"] == 2
    assert result.metadata["n_clusters"] == 1
    assert result.metadata["n_leaf_pairs_within_sphere"] == 1
    assert result.metadata["n_leaf_pairs_within_path_distance"] == 1
    # Shared root->LCA path is node 2 only; the tips stay type 2.
    assert set(result.skeleton_ids) == {2}
    assert result.types[result.tree.ids.tolist().index(1)] == 5

    separated = extract_petkantchin_skeleton(
        tree,
        PetkantchinConfig(sphere_radius=10.0),
    )
    # With no qualifying pair, each tip is a singleton cluster and its full
    # root-to-tip path is retained.
    assert separated.metadata["n_clusters"] == 2
    assert set(separated.skeleton_ids) == {2, 3, 4, 6, 7}

    short_path = extract_petkantchin_skeleton(
        tree,
        PetkantchinConfig(max_path_distance=10.0),
    )
    assert short_path.metadata["n_leaf_pairs_within_path_distance"] == 0
    assert set(short_path.skeleton_ids) == {2, 3, 4, 6, 7}


def test_petkantchin_subsamples_many_tips_like_the_reference() -> None:
    tree = parse_swc(PETKANTCHIN_AXON_TEXT)
    # Three tips: threshold 2 triggers the every-other-tip subsetting path.
    config = PetkantchinConfig(
        leaf_subsample_threshold=1,
        leaf_subsample_stride=8,
    )
    result = extract_petkantchin_skeleton(tree, config)
    assert result.metadata["n_leaves_total"] == 2
    assert result.metadata["n_leaves_used"] == 1
    assert result.metadata["leaf_subsampled"] is True


def test_baseline_configs_load_and_validate() -> None:
    gao = load_gao_config(REPO_ROOT / "configs" / "baselines" / "gao.yaml")
    liu = load_liu_config(REPO_ROOT / "configs" / "baselines" / "liu.yaml")
    petkantchin = load_petkantchin_config(
        REPO_ROOT / "configs" / "baselines" / "petkantchin.yaml"
    )

    assert gao.method == "Gao2_method"
    assert gao.primary_path_mode == "farthest"
    assert liu.method == "Liu_method"
    assert liu.drop_last_simplified_node is True
    assert liu.spectral_embedding_mode == "reference"
    assert liu.kmeans_n_init == 10
    assert liu.sort_nodes is True
    assert petkantchin.method == "Markram_method"
    assert petkantchin.sphere_radius == pytest.approx(300.0)
    assert petkantchin.max_path_distance == pytest.approx(1000.0)
    assert petkantchin.leaf_subsample_stride == 8
    assert petkantchin.sort_nodes is False
    assert petkantchin.include_singleton_clusters is True

    with pytest.raises(ValueError):
        GaoConfig.from_mapping({"unknown": 1})
    with pytest.raises(ValueError):
        LiuConfig.from_mapping({"min_clusters": 1})
    with pytest.raises(ValueError):
        PetkantchinConfig.from_mapping({"sphere_radius": 0})
    with pytest.raises(ValueError):
        LiuConfig.from_mapping({"spectral_embedding_mode": "fast"})
    with pytest.raises(ValueError):
        PetkantchinConfig.from_mapping({"sort_nodes": "yes"})


def test_short_baseline_import_path_exposes_the_methods() -> None:
    from baselines import extract_gao_skeleton as short_gao
    from baselines.gao import extract_gao_skeleton as short_gao_module
    from axonal_principal_skeleton.baselines import (
        extract_gao_skeleton as package_gao,
    )

    assert short_gao is package_gao
    assert short_gao_module is package_gao


def test_batch_script_writes_marked_outputs_summary_and_pairs(
    tmp_path: Path,
) -> None:
    input_file = _write_swc(tmp_path / "axon.swc", GAO_AXON_TEXT)
    output_dir = tmp_path / "baselines"
    # Run as a process: importing scikit-learn under this older pytest's
    # assertion-rewrite hook can deadlock on Windows.
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "03_run_baselines.py"),
            "--input",
            str(input_file),
            "--output",
            str(output_dir),
            "--methods",
            "gao,liu,petkantchin",
            "--overwrite",
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr + completed.stdout
    for method_dir in ("Gao2_method", "Liu_method", "Markram_method"):
        artifact = output_dir / method_dir / "axon.swc"
        assert artifact.is_file()
        # The output is a marked complete axon, not a standalone type-6 file.
        written = read_swc(artifact)
        assert written.root.type == 5
        assert np.any(written.types == 6)
        # The marked complete axon keeps the isolated nodes, including the
        # branches that the method did not select; the type-3 dendrite is gone.
        assert written.n_nodes == 7
        assert 8 not in set(written.ids.tolist())

    summary = json.loads(
        (output_dir / "baseline_summary.json").read_text(encoding="utf-8")
    )
    assert summary["counts"] == {
        "discovered": 3,
        "total": 3,
        "ok": 3,
        "skipped": 0,
        "failed": 0,
    }
    with (output_dir / "baseline_summary.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert {row["method"] for row in rows} == {
        "Gao2_method",
        "Liu_method",
        "Markram_method",
    }
    assert all(row["status"] == "ok" for row in rows)

    with (output_dir / "baseline_pairs.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        pairs = list(csv.DictReader(handle))
    assert len(pairs) == 3
    assert all(pair["skeleton_format"] == "marked" for pair in pairs)
    assert all(pair["skeleton_type"] == "6" for pair in pairs)
    assert all(Path(pair["skeleton_file"]).is_file() for pair in pairs)


def test_batch_script_manifest_mode_carries_region_into_pairs(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_swc(raw_dir / "axon.swc", GAO_AXON_TEXT)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["dataset_id", "swc_file", "status", "soma_major_region"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "dataset_id": "peng2021",
                "swc_file": "raw/axon.swc",
                "status": "valid",
                "soma_major_region": "HY",
            }
        )
        writer.writerow(
            {
                "dataset_id": "peng2021",
                "swc_file": "raw/skipped.swc",
                "status": "special_structure",
                "soma_major_region": "HY",
            }
        )

    output_dir = tmp_path / "manifest_baselines"
    script = _load_baseline_script()
    exit_code = script.main(
        [
            "--manifest",
            str(manifest),
            "--data-dir",
            str(tmp_path),
            "--output",
            str(output_dir),
            "--methods",
            "gao",
            "--datasets",
            "peng2021",
        ]
    )

    assert exit_code == 0
    assert (output_dir / "Gao2_method" / "peng2021" / "axon.swc").is_file()
    with (output_dir / "baseline_pairs.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        pairs = list(csv.DictReader(handle))
    assert len(pairs) == 1
    assert pairs[0]["method"] == "Gao2_method"
    assert pairs[0]["dataset_id"] == "peng2021"
    assert pairs[0]["region"] == "HY"
    assert pairs[0]["nrn_file_name"] == "axon.swc"
