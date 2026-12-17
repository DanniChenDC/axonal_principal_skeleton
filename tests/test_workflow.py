"""Workflow entry-point and prepare-stage integration checks."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _example_swc_text() -> str:
    return (
        "1 1 0 0 0 1 -1\n"
        "2 2 10 0 0 1 1\n"
        "3 3 0 10 0 1 1\n"
    )


def test_demo_input_kind_distinguishes_examples_from_synthetic(tmp_path: Path) -> None:
    module = _load_script("run_all_workflow_test", "scripts/run_all.py")
    data_dir = tmp_path / "results" / "demo" / "data"
    raw_dir = data_dir / "raw" / "demo"
    raw_dir.mkdir(parents=True)

    assert module._demo_input_kind(data_dir) == module.DEMO_KIND_SYNTHETIC

    synthetic = raw_dir / "demo_neuron_01.swc"
    synthetic.write_text(
        module.SYNTHETIC_DEMO_SWC_HEADER + "\n" + _example_swc_text(),
        encoding="ascii",
    )
    assert module._demo_input_kind(data_dir) == module.DEMO_KIND_SYNTHETIC

    user_example = raw_dir / "example_neuron.swc"
    user_example.write_text("# user supplied example\n" + _example_swc_text(), encoding="ascii")
    assert module._demo_input_kind(data_dir) == module.DEMO_KIND_EXAMPLES


def test_run_all_demo_plans_preserved_examples_without_regeneration(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    module = _load_script("run_all_preserve_test", "scripts/run_all.py")
    results_root = tmp_path / "results"
    demo_data = results_root / "demo" / "data"
    raw_dir = demo_data / "raw" / "demo"
    raw_dir.mkdir(parents=True)
    example = raw_dir / "example_neuron.swc"
    original = "# user supplied example\n" + _example_swc_text()
    example.write_text(original, encoding="ascii")
    (demo_data / "dataset_index.csv").write_text(
        "dataset_id,local_directory\n"
        "demo,raw/demo\n",
        encoding="utf-8",
    )
    (demo_data / "region_map.csv").write_text(
        "swc_file,soma_region_id,soma_region_acronym,soma_region_name,soma_major_region\n"
        "raw/demo/example_neuron.swc,583,CLA,CLA,CTXsp\n",
        encoding="utf-8",
    )

    def fail_generator(*_args, **_kwargs):
        raise AssertionError("synthetic demo generation must not run for examples")

    monkeypatch.setattr(module, "RESULTS_ROOT", results_root)
    monkeypatch.setattr(module, "_preflight", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "_example_atlas_paths", lambda: None)
    monkeypatch.setattr(module, "_generate_demo_dataset", fail_generator)

    exit_code = module.main(
        ["--demo", "--steps", "1", "--retrieval-mode", "skip", "--dry-run"]
    )
    assert exit_code == 0
    assert example.read_text(encoding="ascii") == original
    assert not list(raw_dir.glob("demo_neuron_*.swc"))

    manifest_path = (
        results_root / "demo" / "run_all" / "run_all_manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["mode"] == "demo"
    assert manifest["demo_kind"] == "examples"
    step = manifest["steps"][0]
    assert step["note"].startswith("example data")
    command = step["invocations"][0]["command"]
    assert "--region-map" in command
    assert command[command.index("--region-map") + 1] == str(
        demo_data / "region_map.csv"
    )
    assert "--skip-atlas" in command
    assert "preserving the example SWCs" in capsys.readouterr().out


def test_prepare_data_applies_region_map_without_atlas(tmp_path: Path) -> None:
    module = _load_script("prepare_region_map_test", "scripts/01_prepare_data.py")
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw" / "demo"
    raw_dir.mkdir(parents=True)
    (raw_dir / "neuron.swc").write_text(_example_swc_text(), encoding="ascii")
    (data_dir / "dataset_index.csv").write_text(
        "dataset_id,local_directory\n"
        "demo,raw/demo\n",
        encoding="utf-8",
    )
    region_map = data_dir / "region_map.csv"
    region_map.write_text(
        "swc_file,soma_region_id,soma_region_acronym,soma_region_name,soma_major_region\n"
        "raw/demo/neuron.swc,733,VPM,VPM,TH\n",
        encoding="utf-8",
    )

    class DummySwcGeomTree:
        @staticmethod
        def from_swc(*_args, **_kwargs):
            return SimpleNamespace()

    manifest, summary = module.prepare_data(
        data_dir=data_dir,
        skip_atlas=True,
        region_map_path=region_map,
        swcgeom_tree=DummySwcGeomTree,
    )
    row = manifest.iloc[0]
    assert row["status"] == "valid"
    assert row["soma_region_id"] == 733
    assert row["soma_region_acronym"] == "VPM"
    assert row["soma_major_region"] == "TH"
    assert summary["region_overrides_applied"] == 1
    assert summary["region_map"] == str(region_map)
