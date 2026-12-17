"""Tests for step-5 visualization: config, common path, KDE, and CLI scripts."""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from axonal_principal_skeleton.extraction import parse_swc
from axonal_principal_skeleton.visualization import (
    analyse_bifurcation_points,
    build_common_pathway,
    collect_bifurcation_points,
    high_density_points,
    kde_density,
    load_visualization_config,
    morphology_metrics,
    plot_bifurcation_density,
    plot_common_pathway,
    render_comparison_panel,
    render_three_view,
    select_high_density_pixels,
    select_top_density,
    voxelize_xz_density,
    write_bifurcation_data,
    write_common_pathway_data,
)
from axonal_principal_skeleton.visualization.config import VisualizationConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _axon_text(*, base_z: float = 500.0, types: tuple[int, int, int] = (1, 2, 2)) -> str:
    lines = [f"0 {types[0]} 0 0 {base_z} 1 -1"]
    node_id = 1
    previous = 0
    for level in range(1, 12):
        z = base_z + 70.0 * level
        x = 25.0 * math.sin(level * 0.7)
        y = 20.0 * math.cos(level * 0.5)
        spine = node_id
        lines.append(f"{node_id} {types[1]} {x:.2f} {y:.2f} {z:.2f} 1 {previous}")
        node_id += 1
        side = node_id
        lines.append(
            f"{node_id} {types[1]} {x + 40:.2f} {y + 15:.2f} "
            f"{z + 10:.2f} 1 {previous}"
        )
        node_id += 1
        lines.append(
            f"{node_id} {types[2]} {x + 75:.2f} {y + 25:.2f} "
            f"{z + 25:.2f} 1 {side}"
        )
        node_id += 1
        previous = spine
    return "\n".join(lines) + "\n"


def _write_synthetic_results(tmp_path: Path) -> tuple[Path, Path]:
    raw_dir = tmp_path / "raw"
    skeleton_dir = tmp_path / "skeletons"
    raw_dir.mkdir()
    skeleton_dir.mkdir()
    rows = []
    for index in range(2):
        base_z = 6000.0 if index == 1 else 500.0
        source = raw_dir / f"axon_{index}.swc"
        skeleton = skeleton_dir / f"axon_{index}_principal.swc"
        source.write_text(_axon_text(base_z=base_z), encoding="utf-8")
        skeleton.write_text(_axon_text(base_z=base_z, types=(6, 6, 6)), encoding="utf-8")
        rows.append(
            {
                "status": "ok",
                "dataset_id": "smoke",
                "region": "PL5",
                "input_file": str(source),
                "output_file": str(skeleton),
            }
        )
    with (skeleton_dir / "extraction_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return raw_dir, skeleton_dir


def _write_fast_config(tmp_path: Path) -> Path:
    config = load_visualization_config()
    payload = config.to_dict()
    payload["dpi"] = 90
    payload["transparent"] = False
    config_path = tmp_path / "visualization_fast.yaml"
    config_path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return config_path


def test_config_defaults_and_validation() -> None:
    config = VisualizationConfig.from_mapping({})
    assert config.skeleton_type == 6
    assert config.common_pathway.voxel_size_um == 30.0
    assert config.common_pathway.density_fraction == 0.15
    assert config.bifurcation.top_fraction == 0.10

    with pytest.raises(Exception):
        VisualizationConfig.from_mapping({"unknown": 1})
    with pytest.raises(Exception):
        VisualizationConfig.from_mapping(
            {"common_pathway": {"density_fraction": 0.0}}
        )
    with pytest.raises(Exception):
        VisualizationConfig.from_mapping({"three_view": {"planes": ["xy", "xy"]}})


def test_voxel_density_selects_relative_top_band_and_restores_mean_y() -> None:
    points = np.array(
        [
            [5.0, 1.0, 5.0],
            [5.0, 9.0, 5.0],
            [25.0, 2.0, 15.0],
            [25.0, 8.0, 15.0],
            [35.0, 4.0, 25.0],
        ]
    )
    table = voxelize_xz_density(points, voxel_size_um=10.0)
    assert len(table) == 3
    assert table["point_count"].tolist() == [2, 2, 1]

    selected = select_high_density_pixels(table, density_fraction=1.0)
    assert len(selected) == 2
    assert selected["point_count"].tolist() == [2, 2]

    dense, counts = high_density_points(
        points, selected, voxel_size_um=10.0
    )
    assert counts.tolist() == [2, 2]
    assert np.allclose(np.sort(dense[:, 1]), [5.0, 5.0])
    assert np.allclose(dense[:, 0], [5.0, 25.0])


def test_pc_skeletor_path_normalizes_call_and_restores_coordinates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from axonal_principal_skeleton.visualization.common_pathway import (
        pc_skeletor_path,
    )

    points = np.array(
        [
            [100.0, 200.0, 300.0],
            [140.0, 260.0, 380.0],
            [180.0, 220.0, 420.0],
            [220.0, 300.0, 500.0],
        ]
    )
    captured: dict[str, object] = {}

    class FakePointCloud:
        def __init__(self) -> None:
            self.points = None

    class FakeLBC:
        def __init__(self, point_cloud, down_sample) -> None:
            captured["down_sample"] = down_sample
            captured["normalized"] = np.asarray(point_cloud.points).copy()
            self.contracted_point_cloud = FakePointCloud()
            self._contracted = np.asarray(point_cloud.points)[:3].copy()

        def extract_skeleton(self) -> None:
            self.contracted_point_cloud.points = self._contracted

    fake_open3d = types.SimpleNamespace(
        geometry=types.SimpleNamespace(PointCloud=FakePointCloud),
        utility=types.SimpleNamespace(
            Vector3dVector=lambda values: np.asarray(values).copy()
        ),
    )
    fake_pc_skeletor = types.SimpleNamespace(LBC=FakeLBC)
    monkeypatch.setitem(sys.modules, "open3d", fake_open3d)
    monkeypatch.setitem(sys.modules, "pc_skeletor", fake_pc_skeletor)

    restored = pc_skeletor_path(points, down_sample=0.008)
    normalized = captured["normalized"]
    assert normalized.min(axis=0).tolist() == [0.0, 0.0, 0.0]
    assert normalized.max(axis=0).tolist() == [1.0, 1.0, 1.0]
    assert captured["down_sample"] == 0.008
    span = points.max(axis=0) - points.min(axis=0)
    expected = np.asarray(normalized)[:3] * span + points.min(axis=0)
    assert np.allclose(restored, expected)


def test_common_pathway_builds_fallback_path_and_writes_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from axonal_principal_skeleton.visualization import common_pathway

    def unavailable(*args, **kwargs):
        raise ImportError("PC-Skeletor unavailable in this test")

    monkeypatch.setattr(common_pathway, "pc_skeletor_path", unavailable)
    rng = np.random.default_rng(4)
    points = rng.normal(size=(300, 3)) * 300.0 + np.array([2000.0, 3000.0, 4000.0])
    config = replace(load_visualization_config(), dpi=90, transparent=False)
    result = build_common_pathway(points, config.common_pathway, n_skeletons=2)
    assert result.representative.method == "fallback_mst"
    assert result.representative.path_points.shape[0] >= 2
    assert result.voxel.n_high_density_pixels > 0

    config_dir = tmp_path / "common"
    data_paths = write_common_pathway_data(result, config_dir)
    figure_path = plot_common_pathway(result, config_dir, config=config)
    assert figure_path.is_file() and figure_path.stat().st_size > 1000
    assert data_paths["representative_path"].is_file()
    assert json.loads(data_paths["summary"].read_text(encoding="utf-8"))[
        "representative"
    ]["method"] == "fallback_mst"


def test_kde_matches_scipy_and_selects_top_fraction(tmp_path: Path) -> None:
    from scipy.stats import gaussian_kde

    rng = np.random.default_rng(2)
    points = rng.normal(size=(120, 3))
    expected = gaussian_kde(points.T)(points.T)
    actual = kde_density(points, chunk_size=31)
    assert np.allclose(actual, expected, rtol=1e-10, atol=1e-12)

    mask = select_top_density(actual, fraction=0.10)
    assert mask.dtype == bool
    assert int(mask.sum()) == int(points.shape[0] * 0.10)

    config = replace(load_visualization_config(), dpi=90, transparent=False)
    analysis = analyse_bifurcation_points(points, config.bifurcation, n_skeletons=3)
    assert analysis.n_top == int(points.shape[0] * 0.10)
    output_dir = tmp_path / "bifurcation"
    paths = write_bifurcation_data(analysis, output_dir)
    figure = plot_bifurcation_density(analysis, output_dir, config=config)
    assert figure.is_file() and figure.stat().st_size > 1000
    assert paths["density"].is_file()
    frame = pd.read_csv(paths["density"])
    assert len(frame) == points.shape[0]


def test_three_view_and_comparison_render(tmp_path: Path) -> None:
    skeleton = parse_swc(_axon_text(types=(6, 6, 6)))
    metrics = morphology_metrics(skeleton)
    assert metrics.bifurcations == 11
    assert metrics.path_length_um > 0
    assert metrics.volume_um3 > 0

    config = replace(load_visualization_config(), dpi=90, transparent=False)
    outputs = render_three_view(
        skeleton, skeleton, tmp_path, config=config, stem="smoke"
    )
    assert set(outputs) == {"xy", "xz", "yz", "combined"}
    for path in outputs.values():
        assert path.is_file() and path.stat().st_size > 1000

    panel = render_comparison_panel(
        skeleton, skeleton, tmp_path / "compare.png", config=config, title="smoke"
    )
    assert panel.is_file() and panel.stat().st_size > 1000


def test_public_modules_use_short_compatibility_import_path() -> None:
    import visualization.common_pathway as common
    import visualization.critical_bifurcation as critical
    import visualization.three_view as three


    assert callable(common.build_common_pathway)
    assert callable(critical.analyse_bifurcation_points)
    assert callable(three.render_three_view)


def test_four_scripts_generate_figures_from_synthetic_skeleton_results(
    tmp_path: Path,
) -> None:
    _, skeleton_dir = _write_synthetic_results(tmp_path)
    config_path = _write_fast_config(tmp_path)
    env = dict(os.environ, MPLBACKEND="Agg")
    script_names = [
        "06_figure_compare.py",
        "07_figure_threeview.py",
        "08_figure_commonpath.py",
        "09_figure_bifurcation.py",
    ]
    for index, script_name in enumerate(script_names, start=1):
        output_dir = tmp_path / f"figures_{index}"
        completed = subprocess.run(
            [
                sys.executable,
                "-B",
                str(REPO_ROOT / "scripts" / script_name),
                "--input",
                str(skeleton_dir),
                "--config",
                str(config_path),
                "--output",
                str(output_dir),
                "--limit",
                "2",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        assert completed.returncode == 0, (
            f"{script_name} failed\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )
        assert output_dir.is_dir()

    compare_dir = tmp_path / "figures_1"
    assert (compare_dir / "compare_gallery.png").stat().st_size > 1000
    assert (compare_dir / "compare_metrics.csv").is_file()

    three_dir = tmp_path / "figures_2"
    assert len(list(three_dir.glob("*_three_view.png"))) == 2
    assert (three_dir / "three_view_metrics.csv").is_file()

    common_dir = tmp_path / "figures_3"
    assert (common_dir / "common_pathway.png").stat().st_size > 1000
    summary = json.loads(
        (common_dir / "common_pathway_summary.json").read_text(encoding="utf-8")
    )
    assert summary["representative"]["method"] in {"pc_skeletor", "fallback_mst"}

    bifurcation_dir = tmp_path / "figures_4"
    assert (bifurcation_dir / "critical_bifurcation.png").stat().st_size > 1000
    assert (bifurcation_dir / "critical_bifurcation_top10.csv").is_file()
