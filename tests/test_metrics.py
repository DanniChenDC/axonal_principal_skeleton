"""Hand-computable tests for PSValidity and retained-property metrics."""

from __future__ import annotations

import csv
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from axonal_principal_skeleton.extraction.tree import parse_swc
from axonal_principal_skeleton.metrics import (
    EvaluationPair,
    MetricsConfig,
    aggregate_by_region,
    build_pairs_from_extraction,
    evaluate_validity,
    format_validity_table,
    hausdorff_distance,
    load_metrics_config,
    load_pair_trees,
    ps_simplicity,
    ps_validity,
    retained_ratios,
    tree_length,
    tree_hausdorff_distance,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Full axon: length 5, bounding box 3 x 1 x 1 = 3, one bifurcation.
FULL_AXON_TEXT = """
1 1 0 0 0 0.5 -1
2 2 1 0 0 0.5 1
3 2 2 0 0 0.5 2
4 2 2 1 0 0.5 3
5 2 2 0 1 0.5 3
6 2 3 0 1 0.5 5
"""

# Skeleton: length 4, bounding box 2 x 1 x 1 = 2, one bifurcation.
SKELETON_TEXT = """
1 6 0 0 0 0.5 -1
2 6 1 0 0 0.5 1
3 6 2 0 0 0.5 2
4 6 2 1 0 0.5 3
5 6 2 0 1 0.5 3
"""

# Same geometry in reference "marked" layout: type-6 nodes retained and one
# type-2 terminal that must be discarded when selecting the skeleton.
MARKED_TEXT = """
1 6 0 0 0 0.5 -1
2 6 1 0 0 0.5 1
3 6 2 0 0 0.5 2
4 6 2 1 0 0.5 3
5 6 2 0 1 0.5 3
6 2 3 0 1 0.5 5
"""


def _write_swc(path: Path, text: str) -> Path:
    path.write_text(text, encoding="ascii")
    return path


def _load_script(name: str, filename: str):
    path = REPO_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_simplicity_hand_computed() -> None:
    skeleton = parse_swc(SKELETON_TEXT)

    assert tree_length(skeleton) == pytest.approx(4.0)
    assert ps_simplicity(skeleton) == pytest.approx(2.0)

    points = np.asarray([[0.0, 0.0, 0.0], [2.0, 1.0, 1.0]])
    assert ps_simplicity(skeleton) == pytest.approx(
        tree_length(skeleton) / (2.0 * 1.0 * 1.0)
    )
    assert np.prod(points.max(axis=0) - points.min(axis=0)) == pytest.approx(2.0)


def test_hausdorff_hand_computed() -> None:
    skeleton = parse_swc(SKELETON_TEXT)
    axon = parse_swc(FULL_AXON_TEXT)

    assert tree_hausdorff_distance(skeleton, axon) == pytest.approx(1.0)

    # Symmetric, not merely skeleton -> axon: the farthest point in each set
    # contributes.  Here H = max(3, 2) = 3.
    a = np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    b = np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    assert hausdorff_distance(a, b) == pytest.approx(3.0)


def test_validity_hand_computed() -> None:
    skeleton = parse_swc(SKELETON_TEXT)
    axon = parse_swc(FULL_AXON_TEXT)

    result = evaluate_validity(skeleton, axon)
    assert result.skeleton_length == pytest.approx(4.0)
    assert result.skeleton_volume == pytest.approx(2.0)
    assert result.ps_simplicity == pytest.approx(2.0)
    assert result.hausdorff == pytest.approx(1.0)
    assert result.ps_validity == pytest.approx(2.0)
    assert result.is_defined is True
    assert ps_validity(skeleton, axon) == pytest.approx(2.0)
    assert result.to_dict()["ps_validity"] == pytest.approx(2.0)


def test_retained_ratios_hand_computed() -> None:
    skeleton = parse_swc(SKELETON_TEXT)
    axon = parse_swc(FULL_AXON_TEXT)

    ratios = retained_ratios(skeleton, axon)
    assert ratios.skeleton_length == pytest.approx(4.0)
    assert ratios.axon_length == pytest.approx(5.0)
    assert ratios.skeleton_volume == pytest.approx(2.0)
    assert ratios.axon_volume == pytest.approx(3.0)
    assert ratios.skeleton_bifurcations == 1
    assert ratios.axon_bifurcations == 1
    assert ratios.path_length == pytest.approx(0.8)
    assert ratios.bifurcations == pytest.approx(1.0)
    assert ratios.volume == pytest.approx(2.0 / 3.0)
    assert ratios.path_length_ratio == pytest.approx(0.8)
    assert ratios.is_defined is True


def test_undefined_zero_volume_and_zero_bifurcation_cases() -> None:
    line = parse_swc("1 1 0 0 0 1 -1\n2 2 1 0 0 1 1\n")
    assert ps_simplicity(line) != ps_simplicity(line)
    assert math.isnan(ps_simplicity(line))
    assert math.isnan(ps_validity(line, line))

    # A chain with non-zero 3-D extent but no bifurcations.
    chain = parse_swc(
        """
        1 1 0 0 0 1 -1
        2 2 1 0 0 1 1
        3 2 1 1 0 1 2
        4 2 1 1 1 1 3
        """
    )
    ratios = retained_ratios(chain, chain)
    assert ratios.path_length == pytest.approx(1.0)
    assert ratios.volume == pytest.approx(1.0)
    assert math.isnan(ratios.bifurcations)
    assert ratios.is_defined is False


def test_metrics_config_contains_table_conventions() -> None:
    config = load_metrics_config(REPO_ROOT / "configs" / "metrics.yaml")

    assert config.skeleton_type == 6
    assert config.axon_type == 2
    assert config.default_method == "OUR2_method"
    assert config.std_ddof == 1
    assert config.regions == (
        "Isocortex",
        "OLF",
        "HPF",
        "CTXsp",
        "CNU",
        "HY",
        "HB",
        "TH",
    )
    assert config.method_label("OUR2_method") == "Our method"
    assert config.method_label("Gao2_method") == "Gao's method"
    assert config.method_label("Markram_method") == "Petkantchin's method"


def test_requested_short_import_path_exposes_metrics() -> None:
    from metrics import ps_validity as short_validity
    from metrics.simplicity import ps_simplicity as short_simplicity

    assert short_validity is ps_validity
    assert short_simplicity is ps_simplicity


def test_regional_aggregation_and_sample_standard_deviation() -> None:
    config = MetricsConfig()
    frame = pd.DataFrame(
        [
            {
                "method": "OUR2_method",
                "region": "HY",
                "ps_simplicity": 2.0,
                "hausdorff": 1.0,
                "ps_validity": 2.0,
            },
            {
                "method": "OUR2_method",
                "region": "HY",
                "ps_simplicity": 3.0,
                "hausdorff": 2.0,
                "ps_validity": 4.0,
            },
        ]
    )
    summary = aggregate_by_region(
        frame,
        ["ps_simplicity", "hausdorff", "ps_validity"],
        config=config,
        methods=("OUR2_method",),
        include_all_regions=True,
    )
    hy = summary[summary["region"] == "HY"].iloc[0]
    assert hy["n_records"] == 2
    assert hy["n_ps_validity"] == 2
    assert hy["mean_ps_validity"] == pytest.approx(3.0)
    assert hy["std_ps_validity"] == pytest.approx(np.sqrt(2.0))

    table = format_validity_table(
        summary,
        config=config,
        methods=("OUR2_method",),
        include_all_regions=True,
    )
    by_region = table.set_index("Region")
    assert by_region.loc["HY", "Our method"] == "3.0000 ± 1.4142"


def test_metrics_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="unknown metrics"):
        MetricsConfig.from_mapping({"not_a_key": 1})
    with pytest.raises(ValueError, match="std_ddof"):
        MetricsConfig(std_ddof=2)
    with pytest.raises(ValueError, match="regions"):
        MetricsConfig(regions=("HY", "HY"))


def test_marked_and_standalone_pair_loading(tmp_path: Path) -> None:
    full_path = _write_swc(tmp_path / "axon.swc", FULL_AXON_TEXT)
    skeleton_path = _write_swc(tmp_path / "skeleton.swc", SKELETON_TEXT)
    marked_path = _write_swc(tmp_path / "marked.swc", MARKED_TEXT)

    marked = EvaluationPair(
        method="reference",
        axon_file=marked_path,
        skeleton_file=marked_path,
        skeleton_format="marked",
        skeleton_type=6,
    )
    skeleton, axon = load_pair_trees(marked)
    assert skeleton.n_nodes == 5
    assert axon.n_nodes == 6
    assert evaluate_validity(skeleton, axon).ps_validity == pytest.approx(2.0)

    standalone = EvaluationPair(
        method="ours",
        axon_file=full_path,
        skeleton_file=skeleton_path,
        skeleton_format="standalone",
    )
    skeleton, axon = load_pair_trees(standalone)
    assert skeleton.n_nodes == 5
    assert axon.n_nodes == 6
    assert retained_ratios(skeleton, axon).volume == pytest.approx(2.0 / 3.0)


def test_build_pairs_from_extraction_joins_region(tmp_path: Path) -> None:
    full_path = _write_swc(tmp_path / "axon.swc", FULL_AXON_TEXT)
    skeleton_path = _write_swc(tmp_path / "skeleton.swc", SKELETON_TEXT)

    prepared = tmp_path / "prepared.csv"
    with prepared.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset_id",
                "swc_file",
                "status",
                "soma_major_region",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "dataset_id": "demo",
                "swc_file": "raw/axon.swc",
                "status": "valid",
                "soma_major_region": "HY",
            }
        )

    extraction = tmp_path / "extraction_summary.csv"
    with extraction.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["status", "dataset_id", "input_file", "output_file"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "status": "ok",
                "dataset_id": "demo",
                "input_file": str(full_path),
                "output_file": str(skeleton_path),
            }
        )

    pairs = build_pairs_from_extraction(
        prepared,
        extraction,
        method="OUR2_method",
        skeleton_type=6,
        axon_type=2,
    )
    assert len(pairs) == 1
    assert pairs[0].region == "HY"
    assert pairs[0].dataset_id == "demo"
    assert pairs[0].skeleton_format == "standalone"
    assert pairs[0].axon_type == 2


def test_metric_scripts_produce_hand_computed_tables(tmp_path: Path) -> None:
    marked_path = _write_swc(tmp_path / "marked.swc", MARKED_TEXT)
    pairs = tmp_path / "pairs.csv"
    with pairs.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "method",
                "axon_file",
                "skeleton_file",
                "skeleton_format",
                "skeleton_type",
                "dataset_id",
                "nrn_file_name",
                "region",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "method": "OUR2_method",
                "axon_file": str(marked_path),
                "skeleton_file": str(marked_path),
                "skeleton_format": "marked",
                "skeleton_type": 6,
                "dataset_id": "demo",
                "nrn_file_name": "axon.swc",
                "region": "HY",
            }
        )

    output_dir = tmp_path / "tables"
    validity_script = _load_script("metrics_script_04_test", "04_evaluate_validity.py")
    assert (
        validity_script.main(
            [
                "--pairs",
                str(pairs),
                "--output",
                str(output_dir),
                "--workers",
                "2",
            ]
        )
        == 0
    )

    with (output_dir / "table2_ps_validity.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        validity_rows = list(csv.DictReader(handle))
    assert validity_rows[0]["Region"] == "Isocortex"
    hy = next(row for row in validity_rows if row["Region"] == "HY")
    assert hy["Our method"] == "2.0000"

    retained_script = _load_script(
        "metrics_script_05_test", "05_retained_properties.py"
    )
    assert (
        retained_script.main(
            [
                "--pairs",
                str(pairs),
                "--output",
                str(output_dir),
                "--method",
                "OUR2_method",
                "--workers",
                "2",
            ]
        )
        == 0
    )

    with (output_dir / "table3_retained_properties.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        retained_rows = list(csv.DictReader(handle))
    retained_hy = next(row for row in retained_rows if row["Region"] == "HY")
    assert retained_hy["R(Path length)"] == "80.00%"
    assert retained_hy["R(Bifurcations)"] == "100.00%"
    assert retained_hy["R(Volume)"] == "66.67%"

    validity_csv = output_dir / "ps_validity_per_axon.csv"
    with validity_csv.open(encoding="utf-8", newline="") as handle:
        validity_per_axon = list(csv.DictReader(handle))
    assert float(validity_per_axon[0]["ps_validity"]) == pytest.approx(2.0)
