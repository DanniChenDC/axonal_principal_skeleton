from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from axonal_principal_skeleton.retrieval import (  # noqa: E402
    BlastNeuronConfig,
    DatabaseConfig,
    FeatureArtifactError,
    PairRecord,
    ProcessResult,
    QueryTask,
    build_feature_database,
    build_retrieval_report,
    check_acceptance,
    discover_pairs,
    evaluate_accuracy,
    evaluate_timing,
    load_retrieval_config,
    parse_ano_candidates,
    plot_retrieval_figure,
    read_feature_record,
    read_featurebase,
    resolve_target,
    run_query_pipeline,
    validate_swc_file,
    write_featurebase,
)
from axonal_principal_skeleton.retrieval.config import (  # noqa: E402
    AcceptanceConfig,
    EvaluationConfig,
    FigureConfig,
    RepresentationEvaluationConfig,
)


def _swc_text() -> str:
    return "1 1 0 0 0 1 -1\n2 2 1 0 0 1 1\n3 2 2 0 0 1 2\n"


def _write_swc(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_swc_text(), encoding="utf-8")
    return path


def _nfb_text(source: Path) -> str:
    morph = "\t".join(f"{i}.0000" for i in range(21))
    gmi = "\t".join(f"{i}.0000" for i in range(14))
    return f"SWCFILE={source}\n{morph}\t\n{gmi}\t\n"


def _result(
    command: list[str],
    log: str = "log",
    *,
    status: str = "ok",
    wall_s: float = 0.01,
    returncode: int = 0,
) -> ProcessResult:
    return ProcessResult(
        command=[str(item) for item in command],
        log_path=log,
        started_utc="start",
        ended_utc="end",
        wall_s=wall_s,
        timeout_s=300,
        timed_out=status == "timeout",
        returncode=returncode,
        status=status,
    )


class FakeFeatureRunner:
    def __init__(self) -> None:
        self.calls = 0

    def compute_features(self, input_swc, output_nfb, *, log_path=None):
        self.calls += 1
        output = Path(output_nfb)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(_nfb_text(Path(input_swc).resolve()), encoding="utf-8")
        return _result(["features"], wall_s=0.125)


class FakeQueryRunner:
    def __init__(self, target: Path) -> None:
        self.target = target
        self.config = BlastNeuronConfig()

    def retrieve(self, featurebase, query_swc, output_ano, **kwargs):
        Path(output_ano).write_text(
            f"#database: {featurebase}\n"
            f"#query: {query_swc}\n"
            f"#num: 2\n"
            f"SWCFILE={Path(query_swc)}\n"
            f"SWCFILE={self.target}\n",
            encoding="utf-8",
        )
        return _result(["retrieve"], wall_s=0.05)

    def prune(self, input_swc, output_swc, **kwargs):
        _write_swc(Path(output_swc))
        return _result(["prune"], wall_s=0.02)

    def pointcloud(self, query_pruned, target_pruned, output_swc, **kwargs):
        _write_swc(Path(output_swc))
        return _result(["pointcloud"], wall_s=0.03)

    def tree_match(self, query_pruned, target_pruned, output_swc, inverted_swc, **kwargs):
        _write_swc(Path(output_swc))
        return _result(["tree"], wall_s=0.04)


def test_config_loads_and_can_serialize() -> None:
    config = load_retrieval_config()
    assert config.evaluation.classes == ("CP_GPe", "CP_SNr", "CTX_ET", "CTX_IT", "TH_core")
    assert config.blastneuron.candidates == 2
    assert config.blastneuron.retrieval_methods == "1,2,4"
    assert config.acceptance.raw_mean_s == 357.12
    payload = config.to_dict()
    assert payload["database"]["skeleton_suffix"] == "_principal"
    assert payload["evaluation"]["classes"][0] == "CP_GPe"


def test_config_rejects_unknown_section(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("unknown: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown top-level"):
        load_retrieval_config(bad, base_dir=tmp_path)


def test_feature_record_validation_and_featurebase(tmp_path: Path) -> None:
    source = _write_swc(tmp_path / "a.swc")
    record_path = tmp_path / "features.nfb"
    record_path.write_text(_nfb_text(source.resolve()), encoding="utf-8")
    record = read_feature_record(record_path, expected_path=source)
    assert len(record.morph) == 21 and len(record.gmi) == 14
    base = write_featurebase(tmp_path / "base.nfb", [record])
    assert read_featurebase(base)[0].source_path == str(source.resolve())

    bad = tmp_path / "bad.nfb"
    bad.write_text(f"SWCFILE={source}\n1\t2\n3\n", encoding="utf-8")
    with pytest.raises(FeatureArtifactError, match="dimension"):
        read_feature_record(bad)

    with pytest.raises(FeatureArtifactError):
        validate_swc_file(tmp_path / "missing.swc")


def test_ano_parsing_accepts_both_reference_layouts(tmp_path: Path) -> None:
    path = tmp_path / "retrieved.ano"
    path.write_text(
        "# header\nSWCFILE=C:/a.swc\nC:/b.swc\n",
        encoding="utf-8",
    )
    assert parse_ano_candidates(path) == ["C:/a.swc", "C:/b.swc"]


def test_resolve_target_is_strict_nonself(tmp_path: Path) -> None:
    query = _write_swc(tmp_path / "q.swc")
    target = _write_swc(tmp_path / "t.swc")
    expected = {"q.swc": query, "t.swc": target}
    result = resolve_target(
        [str(query), str(target)],
        query=query,
        expected_paths=expected,
        expected_count=2,
    )
    assert result == str(target)
    with pytest.raises(Exception, match="duplicate candidate"):
        resolve_target([str(query), str(query)], query=query, expected_count=2)
    duplicate = _write_swc(tmp_path / "other" / "q.swc")
    with pytest.raises(Exception, match="no non-self"):
        resolve_target(
            [str(query), str(duplicate)],
            query=query,
            expected_count=2,
        )
    with pytest.raises(Exception, match="frozen database"):
        resolve_target(
            [str(query), str(tmp_path / "other.swc")],
            query=query,
            expected_paths=expected,
        )


def test_pair_discovery_from_summary(tmp_path: Path) -> None:
    raw = _write_swc(tmp_path / "raw" / "peng" / "a.swc")
    skeleton = _write_swc(tmp_path / "skeletons" / "peng" / "a_principal.swc")
    summary = tmp_path / "extraction_summary.csv"
    pd.DataFrame(
        [
            {
                "status": "ok",
                "dataset_id": "peng",
                "input_file": str(raw),
                "output_file": str(skeleton),
            }
        ]
    ).to_csv(summary, index=False)
    config = DatabaseConfig(
        raw_root=tmp_path / "raw",
        skeleton_root=tmp_path / "skeletons",
        extraction_summary=summary,
        preparation_manifest=None,
        labels=None,
        skeleton_suffix="_principal",
        sampled_prefix=None,
        work_dir=tmp_path / "work",
        hash_files=False,
    )
    pairs = discover_pairs(config, base_dir=tmp_path)
    assert len(pairs) == 1
    assert pairs[0].dataset_id == "peng"
    assert pairs[0].raw_file == raw
    assert pairs[0].skeleton_file == skeleton
    assert pairs[0].match_file_for("raw") == raw


def test_pair_discovery_fallback_and_missing_skeleton(tmp_path: Path) -> None:
    raw = _write_swc(tmp_path / "raw" / "peng" / "a.swc")
    skeleton = _write_swc(tmp_path / "skeletons" / "peng" / "a_principal.swc")
    config = DatabaseConfig(
        raw_root=tmp_path / "raw",
        skeleton_root=tmp_path / "skeletons",
        extraction_summary=None,
        preparation_manifest=None,
        labels=None,
        skeleton_suffix="_principal",
        sampled_prefix=None,
        work_dir=tmp_path / "work",
        hash_files=False,
    )
    pairs = discover_pairs(config, base_dir=tmp_path)
    assert [(pair.raw_file, pair.skeleton_file) for pair in pairs] == [(raw, skeleton)]

    _write_swc(tmp_path / "raw" / "peng" / "b.swc")
    with pytest.raises(Exception, match="no paired skeleton"):
        discover_pairs(config, base_dir=tmp_path)


def test_build_feature_database_is_valid_and_can_reuse(tmp_path: Path) -> None:
    raw = _write_swc(tmp_path / "a.swc")
    pair = PairRecord(
        index=0,
        neuron_id="a",
        dataset_id="",
        label="",
        region="",
        raw_file=raw,
        skeleton_file=raw,
    )
    runner = FakeFeatureRunner()
    stage = build_feature_database([pair], "raw", runner, tmp_path / "work", overwrite=True)
    assert runner.calls == 1
    assert stage.info["records"] == 1
    assert stage.timings[0]["feature_s"] == 0.125
    assert read_featurebase(stage.featurebase)[0].source_path == str(raw.resolve())

    reused = build_feature_database(
        [pair], "raw", runner, tmp_path / "work", overwrite=False
    )
    assert runner.calls == 1
    assert reused.timings[0]["feature_s"] == 0.125


def test_query_pipeline_success_and_failure(tmp_path: Path) -> None:
    query = _write_swc(tmp_path / "q.swc")
    target = _write_swc(tmp_path / "t.swc")
    runner = FakeQueryRunner(target)
    task = QueryTask(
        index=0,
        name=query.name,
        query_file=str(query),
        match_file=str(query),
        output_dir=str(tmp_path / "out"),
        feature_s=0.1,
        feature_total_s=0.2,
    )
    row = run_query_pipeline(
        runner,
        task=task,
        featurebase=tmp_path / "base.nfb",
        database_paths={query.name: query, target.name: target},
        match_paths={query.name: query, target.name: target},
    )
    assert row["overall_status"] == "success"
    assert row["target"] == target.name
    assert row["retrieval_status"] == "ok"
    assert row["pointcloud_status"] == "ok"
    assert row["active_total_s"] == pytest.approx(row["feature_total_s"] + row["pipeline_wall_s"])
    assert (tmp_path / "out" / "match.ano").is_file()

    class FailingRunner(FakeQueryRunner):
        def pointcloud(self, query_pruned, target_pruned, output_swc, **kwargs):
            return _result(["pointcloud"], status="process_failed", returncode=1)

    failed = run_query_pipeline(
        FailingRunner(target),
        task=QueryTask(
            index=1,
            name=query.name,
            query_file=str(query),
            match_file=str(query),
            output_dir=str(tmp_path / "out2"),
        ),
        featurebase=tmp_path / "base.nfb",
        database_paths={query.name: query, target.name: target},
        match_paths={query.name: query, target.name: target},
    )
    assert failed["overall_status"] == "pipeline_failed"
    assert failed["target"] == target.name
    assert failed["pointcloud_status"] == "process_failed"
    assert "pointcloud" in failed["error"]


def _label_table(path: Path, mapping: dict[str, str]) -> Path:
    pd.DataFrame(
        [{"swc__fname": name, "Subclass_or_type": label} for name, label in mapping.items()]
    ).to_csv(path, index=False)
    return path


def test_accuracy_with_prefix_and_class_override(tmp_path: Path) -> None:
    labels = _label_table(
        tmp_path / "labels.csv",
        {
            "q1.swc": "A",
            "q2.swc": "A",
            "q3.swc": "B",
            "t1.swc": "A",
            "t2.swc": "B",
        },
    )
    results = tmp_path / "results.csv"
    pd.DataFrame(
        [
            {"query": "OUR2_method_q1.swc", "target": "OUR2_method_t2.swc"},
            {"query": "OUR2_method_q2.swc", "target": "OUR2_method_t1.swc"},
            {"query": "OUR2_method_q3.swc", "target": "OUR2_method_t1.swc"},
        ]
    ).to_csv(results, index=False)
    base = evaluate_accuracy(
        results,
        labels={row.swc__fname: row.Subclass_or_type for row in pd.read_csv(labels).itertuples()},
        classes=["A", "B"],
        strip_prefix="OUR2_method_",
    )
    assert base.overall.total == 3 and base.overall.correct == 1
    assert base.classes[0].accuracy == pytest.approx(0.5)

    override = tmp_path / "override.csv"
    pd.DataFrame(
        [
            {"qid": "q1.swc", "rid": "t1.swc"},
            {"qid": "q2.swc", "rid": "t1.swc"},
            {"qid": "q3.swc", "rid": "t1.swc"},
        ]
    ).to_csv(override, index=False)
    mixed = evaluate_accuracy(
        results,
        labels={row.swc__fname: row.Subclass_or_type for row in pd.read_csv(labels).itertuples()},
        classes=["A", "B"],
        strip_prefix="OUR2_method_",
        class_overrides={"A": override},
    )
    assert mixed.overall.correct == 2
    assert mixed.classes[0].accuracy == 1.0
    assert mixed.classes[1].accuracy == 0.0


def test_timing_filters_success_statuses_and_falls_back(tmp_path: Path) -> None:
    labels = _label_table(
        tmp_path / "labels.csv",
        {
            "q1.swc": "A",
            "q2.swc": "A",
            "q3.swc": "A",
            "q4.swc": "B",
            "q5.swc": "B",
            "q6.swc": "C",
        },
    )
    steps = {
        "feature_status": "ok",
        "retrieval_status": "ok",
        "query_prune_status": "ok",
        "target_prune_status": "ok",
        "pointcloud_status": "ok",
        "tree_match_status": "ok",
    }
    rows = [
        {"query": "q1.swc", "overall_status": "success", **steps, "active_total_s": 10.0},
        {
            "query": "q2.swc",
            "overall_status": "success",
            **steps,
            "feature_total_s": 1.5,
            "pipeline_wall_s": 2.5,
        },
        {"query": "q3.swc", "overall_status": "success", **steps, "active_total_s": 30.0},
        {"query": "q4.swc", "overall_status": "pipeline_failed", **steps, "active_total_s": 99.0},
        {"query": "q5.swc", "overall_status": "success", **steps, "active_total_s": 20.0},
        {"query": "q6.swc", "overall_status": "success", **steps, "active_total_s": 50.0},
    ]
    rows[2]["pointcloud_status"] = "timeout"
    path = tmp_path / "timings.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    label_map = {row.swc__fname: row.Subclass_or_type for row in pd.read_csv(labels).itertuples()}
    report = evaluate_timing(path, labels=label_map, classes=["A", "B"])
    assert report.overall.total == 3
    assert report.overall.mean_s == pytest.approx((10.0 + 4.0 + 20.0) / 3)
    assert report.classes[0].total == 2
    assert report.classes[0].mean_s == pytest.approx(7.0)
    assert report.classes[1].mean_s == pytest.approx(20.0)


def test_build_report_and_acceptance_check_with_synthetic_values() -> None:
    # Directly construct reports through public evaluation functions would
    # require full files; this test only checks the acceptance comparison on a
    # report shaped exactly like the real result.
    from axonal_principal_skeleton.retrieval.evaluate import (
        AccuracyReport,
        AccuracyClassStat,
        RetrievalReport,
        TimingClassStat,
        TimingReport,
    )

    accuracy = AccuracyReport(
        classes=[AccuracyClassStat("CP_GPe", 10, 7, 0.7)],
        overall=AccuracyClassStat("Overall", 10, 7, 0.7),
    )
    timing = TimingReport(
        classes=[TimingClassStat("CP_GPe", 10, 357.12, 1.0, 0.1, 2.0, 0.1)],
        overall=TimingClassStat("Overall", 10, 357.12, 1.0, 0.1, 2.0, 0.1),
    )
    report = RetrievalReport(
        raw_accuracy=accuracy,
        skeleton_accuracy=AccuracyReport(
            classes=[AccuracyClassStat("CP_GPe", 10, 8, 0.8)],
            overall=AccuracyClassStat("Overall", 10, 8, 0.8),
        ),
        raw_timing=timing,
        skeleton_timing=TimingReport(
            classes=[TimingClassStat("CP_GPe", 10, 11.77, 1.0, 0.1, 2.0, 0.1)],
            overall=TimingClassStat("Overall", 10, 11.77, 1.0, 0.1, 2.0, 0.1),
        ),
    )
    result = check_acceptance(
        report,
        AcceptanceConfig(
            raw_mean_s=357.12,
            skeleton_mean_s=11.77,
            raw_accuracy=0.7,
            skeleton_accuracy=0.8,
        ),
    )
    assert result["passed"]


def test_script_evaluate_mode_end_to_end(tmp_path: Path) -> None:
    # import via importlib because the module name starts with a digit
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "figure_retrieval_script", REPO_ROOT / "scripts" / "10_figure_retrieval.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    labels = _label_table(
        tmp_path / "labels.csv",
        {
            "q1.swc": "CP_GPe",
            "q2.swc": "CP_GPe",
            "q3.swc": "CTX_IT",
            "t1.swc": "CP_GPe",
            "t2.swc": "CTX_IT",
        },
    )
    raw_results = tmp_path / "raw_results.csv"
    skl_results = tmp_path / "skl_results.csv"
    pd.DataFrame(
        [
            {"query": "q1.swc", "target": "t1.swc"},
            {"query": "q2.swc", "target": "t2.swc"},
            {"query": "q3.swc", "target": "t2.swc"},
        ]
    ).to_csv(raw_results, index=False)
    pd.DataFrame(
        [
            {"query": "OUR2_method_q1.swc", "target": "OUR2_method_t1.swc"},
            {"query": "OUR2_method_q2.swc", "target": "OUR2_method_t1.swc"},
            {"query": "OUR2_method_q3.swc", "target": "OUR2_method_t2.swc"},
        ]
    ).to_csv(skl_results, index=False)
    steps = {
        "feature_status": "ok",
        "retrieval_status": "ok",
        "query_prune_status": "ok",
        "target_prune_status": "ok",
        "pointcloud_status": "ok",
        "tree_match_status": "ok",
    }
    raw_timings = tmp_path / "raw_timings.csv"
    pd.DataFrame(
        [
            {"query": "q1.swc", "overall_status": "success", **steps, "active_total_s": 10.0},
            {"query": "q2.swc", "overall_status": "success", **steps, "active_total_s": 20.0},
            {"query": "q3.swc", "overall_status": "success", **steps, "active_total_s": 30.0},
        ]
    ).to_csv(raw_timings, index=False)
    skl_timings = tmp_path / "skl_timings.csv"
    pd.DataFrame(
        [
            {
                "query": "OUR2_method_q1.swc",
                "overall_status": "success",
                **steps,
                "active_total_s": 2.0,
            },
            {
                "query": "OUR2_method_q2.swc",
                "overall_status": "success",
                **steps,
                "active_total_s": 4.0,
            },
            {
                "query": "OUR2_method_q3.swc",
                "overall_status": "success",
                **steps,
                "active_total_s": 6.0,
            },
        ]
    ).to_csv(skl_timings, index=False)
    output_dir = tmp_path / "evaluation"
    figure = tmp_path / "retrieval.png"
    exit_code = module.main(
        [
            "--mode",
            "evaluate",
            "--raw-results",
            str(raw_results),
            "--skeleton-results",
            str(skl_results),
            "--raw-timings",
            str(raw_timings),
            "--skeleton-timings",
            str(skl_timings),
            "--labels",
            str(labels),
            "--skeleton-strip-prefix",
            "OUR2_method_",
            "--skeleton-strip-suffix",
            "",
            "--output-dir",
            str(output_dir),
            "--figure",
            str(figure),
            "--synthetic-fixture",
        ]
    )
    assert exit_code == 0
    assert (output_dir / "retrieval_summary.json").is_file()
    assert figure.is_file()
    summary = json.loads((output_dir / "retrieval_summary.json").read_text(encoding="utf-8"))
    assert summary["raw"]["mean_total_s"] == pytest.approx(20.0)
    assert summary["skeleton"]["mean_total_s"] == pytest.approx(4.0)
    assert summary["provenance"]["status"] == "synthetic_archived_smoke_test"
    assert summary["provenance"]["corresponds_to_example_swcs"] is False
    assert summary["provenance"]["blastneuron_executed"] is False
