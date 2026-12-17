"""Configuration for the step-6 BlastNeuron morphology-retrieval workflow.

The retrieval step is a thin Python layer around the original BlastNeuron
executables.  This module centralizes the executable locations, database
pairing rules, BlastNeuron parameters, evaluation inputs, figure settings, and
the manuscript acceptance targets in one validated YAML file.  Relative paths
in the YAML file are resolved against the repository root by default.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

__all__ = [
    "AcceptanceConfig",
    "BlastNeuronConfig",
    "DatabaseConfig",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_CLASSES",
    "DEFAULT_EXECUTABLES",
    "EvaluationConfig",
    "FigureConfig",
    "ParallelConfig",
    "ProcessTimeouts",
    "RepresentationEvaluationConfig",
    "RETRIEVAL_CONFIG_KEYS",
    "RetrievalConfig",
    "RetrievalConfigError",
    "load_retrieval_config",
]

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "retrieval.yaml"

RETRIEVAL_CONFIG_KEYS = frozenset(
    {"blastneuron", "database", "evaluation", "figure", "acceptance"}
)

DEFAULT_CLASSES = ("CP_GPe", "CP_SNr", "CTX_ET", "CTX_IT", "TH_core")
DEFAULT_EXECUTABLES = {
    "features": "external/blastneuron/bin/batch_compute",
    "retrieve": "external/blastneuron/bin/neuron_retrieve",
    "prune": "external/blastneuron/bin/prune_short_branch",
    "pointcloud": "external/blastneuron/bin/main_pointcloud_match",
    "tree": "external/blastneuron/bin/tree_matching",
}
EXECUTABLE_KEYS = tuple(DEFAULT_EXECUTABLES)
TIMEOUT_KEYS = ("feature", "retrieval", "prune", "pointcloud", "tree")


class RetrievalConfigError(ValueError):
    """Raised for a missing, malformed, or inconsistent retrieval config."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _mapping(name: str, value: Any) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise RetrievalConfigError(
            f"{name} must be a mapping, got {type(value).__name__}"
        )
    return value


def _check_keys(name: str, values: Mapping[str, Any], allowed: Sequence[str]) -> None:
    unknown = sorted(set(values).difference(allowed))
    if unknown:
        raise RetrievalConfigError(
            f"unknown {name} configuration key(s): " + ", ".join(unknown)
        )


def _bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise RetrievalConfigError(f"{name} must be true or false, got {value!r}")
    return value


def _int(
    name: str,
    value: Any,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or value is None:
        raise RetrievalConfigError(f"{name} must be an integer, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise RetrievalConfigError(f"{name} must be an integer, got {value!r}") from exc
    if not math.isfinite(number) or not number.is_integer():
        raise RetrievalConfigError(f"{name} must be an integer, got {value!r}")
    integer = int(number)
    if minimum is not None and integer < minimum:
        raise RetrievalConfigError(f"{name} must be >= {minimum}, got {value!r}")
    if maximum is not None and integer > maximum:
        raise RetrievalConfigError(f"{name} must be <= {maximum}, got {value!r}")
    return integer


def _float(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_minimum: bool = False,
) -> float:
    if isinstance(value, bool) or value is None:
        raise RetrievalConfigError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise RetrievalConfigError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise RetrievalConfigError(f"{name} must be finite, got {value!r}")
    if minimum is not None:
        if number < minimum or (exclusive_minimum and number == minimum):
            comparison = ">" if exclusive_minimum else ">="
            raise RetrievalConfigError(
                f"{name} must be {comparison} {minimum:g}, got {value!r}"
            )
    if maximum is not None and number > maximum:
        raise RetrievalConfigError(f"{name} must be <= {maximum:g}, got {value!r}")
    return number


def _string(name: str, value: Any, *, allow_empty: bool = True) -> str:
    if value is None:
        if allow_empty:
            return ""
        raise RetrievalConfigError(f"{name} must not be empty")
    if not isinstance(value, str):
        raise RetrievalConfigError(f"{name} must be a string, got {value!r}")
    text = value.strip()
    if not allow_empty and not text:
        raise RetrievalConfigError(f"{name} must not be empty")
    return text


def _path(
    name: str,
    value: Any,
    *,
    base_dir: Path,
    allow_none: bool = True,
) -> Path | None:
    if value is None:
        if allow_none:
            return None
        raise RetrievalConfigError(f"{name} must not be null")
    if isinstance(value, Path):
        path = value
    elif isinstance(value, str) and value.strip():
        path = Path(value.strip())
    else:
        raise RetrievalConfigError(f"{name} must be a non-empty path")
    path = path.expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path


def _string_mapping(name: str, value: Any) -> dict[str, str]:
    mapping = _mapping(name, value)
    result: dict[str, str] = {}
    for key, item in mapping.items():
        result[str(key)] = _string(f"{name}.{key}", item)
    return result


def _float_pair(name: str, value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise RetrievalConfigError(f"{name} must be a two-element list, got {value!r}")
    if len(value) != 2:
        raise RetrievalConfigError(f"{name} must contain exactly two numbers")
    low = _float(f"{name}[0]", value[0])
    high = _float(f"{name}[1]", value[1])
    if low >= high:
        raise RetrievalConfigError(f"{name} must be increasing, got {value!r}")
    return low, high


@dataclass(frozen=True)
class ProcessTimeouts:
    """Per-executable wall-clock limits in seconds."""

    feature: float = 300.0
    retrieval: float = 300.0
    prune: float = 300.0
    pointcloud: float = 1800.0
    tree: float = 300.0

    def for_step(self, name: str) -> float:
        if name not in TIMEOUT_KEYS:
            raise KeyError(name)
        return float(getattr(self, name))


@dataclass(frozen=True)
class ParallelConfig:
    """Bounded parallelism and matching-memory admission policy."""

    enabled: bool = True
    max_workers: int = 12
    cpu_fraction: float = 0.75
    memory_budget_gib: float = 9.0
    memory_reserve_gib: float = 4.0
    min_memory_mib: int = 512


@dataclass(frozen=True)
class BlastNeuronConfig:
    """Locations and parameters of the external BlastNeuron programs."""

    executables: dict[str, Path] = field(default_factory=dict)
    retrieval_methods: str = "1,2,4"
    candidates: int = 2
    timeouts: ProcessTimeouts = field(default_factory=ProcessTimeouts)
    environment: dict[str, str] = field(default_factory=dict)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)

    def executable(self, name: str) -> Path:
        try:
            return self.executables[name]
        except KeyError as exc:
            raise RetrievalConfigError(f"missing executable {name!r}") from exc


@dataclass(frozen=True)
class DatabaseConfig:
    """Pairing and feature-database settings used by ``database.py``."""

    raw_root: Path | None = None
    skeleton_root: Path | None = None
    extraction_summary: Path | None = None
    preparation_manifest: Path | None = None
    labels: Path | None = None
    label_filename_column: str = "swc__fname"
    label_column: str = "Subclass_or_type"
    raw_prefix: str = ""
    raw_suffix: str = ""
    skeleton_prefix: str = ""
    skeleton_suffix: str = "_principal"
    sampled_prefix: str | None = "sampled_swc_"
    work_dir: Path = REPO_ROOT / "results" / "retrieval"
    hash_files: bool = True
    labeled_only: bool = False
    query_limit: int | None = None


@dataclass(frozen=True)
class RepresentationEvaluationConfig:
    """Inputs and naming normalization for one retrieval representation."""

    results: Path | None = None
    timings: Path | None = None
    strip_prefix: str = ""
    strip_suffix: str = ""
    class_overrides: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationConfig:
    """Top-1 accuracy and timing aggregation settings."""

    classes: tuple[str, ...] = DEFAULT_CLASSES
    labels: Path | None = None
    label_filename_column: str = "swc__fname"
    label_column: str = "Subclass_or_type"
    success_only: bool = True
    require_all_step_statuses: bool = True
    raw: RepresentationEvaluationConfig = field(
        default_factory=RepresentationEvaluationConfig
    )
    skeleton: RepresentationEvaluationConfig = field(
        default_factory=RepresentationEvaluationConfig
    )


@dataclass(frozen=True)
class FigureConfig:
    """Reference-style two-panel time/accuracy figure settings."""

    output: Path | None = None
    dpi: int = 300
    transparent: bool = True
    width: float = 14.0
    height: float = 4.2
    raw_label: str = "Complete axons"
    skeleton_label: str = "Principal skeletons"
    raw_color: str = "#7DAEE0"
    skeleton_color: str = "#EF767A"
    time_ylabel: str = "Time (seconds, log scale)"
    accuracy_ylabel: str = "Accuracy"
    time_ylim: tuple[float, float] = (1.0, 10000.0)
    accuracy_ylim: tuple[float, float] = (0.0, 1.2)
    overall_label: str = "Overall"


@dataclass(frozen=True)
class AcceptanceConfig:
    """Expected manuscript values for an explicit acceptance check."""

    raw_mean_s: float | None = 357.12
    skeleton_mean_s: float | None = 11.77
    raw_accuracy: float | None = 0.69
    skeleton_accuracy: float | None = 0.78
    tolerance_s: float = 0.01
    tolerance_accuracy: float = 0.005


@dataclass(frozen=True)
class RetrievalConfig:
    """Validated retrieval configuration."""

    blastneuron: BlastNeuronConfig
    database: DatabaseConfig
    evaluation: EvaluationConfig
    figure: FigureConfig
    acceptance: AcceptanceConfig
    base_dir: Path = REPO_ROOT

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_dir": str(self.base_dir),
            "blastneuron": {
                "executables": {
                    key: str(value) for key, value in self.blastneuron.executables.items()
                },
                "retrieval_methods": self.blastneuron.retrieval_methods,
                "candidates": self.blastneuron.candidates,
                "timeouts_s": {
                    key: getattr(self.blastneuron.timeouts, key)
                    for key in TIMEOUT_KEYS
                },
                "environment": dict(self.blastneuron.environment),
                "parallel": _jsonable(self.blastneuron.parallel),
            },
            "database": _jsonable(self.database),
            "evaluation": _jsonable(self.evaluation),
            "figure": _jsonable(self.figure),
            "acceptance": _jsonable(self.acceptance),
        }


def _build_timeouts(mapping: Mapping[str, Any]) -> ProcessTimeouts:
    _check_keys("blastneuron.timeouts_s", mapping, TIMEOUT_KEYS)
    values = {key: 1000.0 for key in TIMEOUT_KEYS}
    for key in TIMEOUT_KEYS:
        if key in mapping:
            values[key] = _float(
                f"blastneuron.timeouts_s.{key}",
                mapping[key],
                minimum=0.0,
                exclusive_minimum=True,
            )
    return ProcessTimeouts(**values)


def _build_parallel(mapping: Mapping[str, Any]) -> ParallelConfig:
    _check_keys(
        "blastneuron.parallel",
        mapping,
        (
            "enabled",
            "max_workers",
            "cpu_fraction",
            "memory_budget_gib",
            "memory_reserve_gib",
            "min_memory_mib",
        ),
    )
    return ParallelConfig(
        enabled=_bool("blastneuron.parallel.enabled", mapping.get("enabled", True)),
        max_workers=_int(
            "blastneuron.parallel.max_workers",
            mapping.get("max_workers", 12),
            minimum=1,
            maximum=256,
        ),
        cpu_fraction=_float(
            "blastneuron.parallel.cpu_fraction",
            mapping.get("cpu_fraction", 0.75),
            minimum=0.0,
            maximum=1.0,
            exclusive_minimum=True,
        ),
        memory_budget_gib=_float(
            "blastneuron.parallel.memory_budget_gib",
            mapping.get("memory_budget_gib", 9.0),
            minimum=0.0,
        ),
        memory_reserve_gib=_float(
            "blastneuron.parallel.memory_reserve_gib",
            mapping.get("memory_reserve_gib", 4.0),
            minimum=0.0,
        ),
        min_memory_mib=_int(
            "blastneuron.parallel.min_memory_mib",
            mapping.get("min_memory_mib", 512),
            minimum=1,
        ),
    )


def _build_blastneuron(mapping: Mapping[str, Any], base_dir: Path) -> BlastNeuronConfig:
    _check_keys(
        "blastneuron",
        mapping,
        (
            "executables",
            "retrieval_methods",
            "candidates",
            "timeouts_s",
            "environment",
            "parallel",
        ),
    )
    executable_mapping = _mapping("blastneuron.executables", mapping.get("executables"))
    unknown = sorted(set(executable_mapping).difference(EXECUTABLE_KEYS))
    if unknown:
        raise RetrievalConfigError(
            "unknown blastneuron executable key(s): " + ", ".join(unknown)
        )
    executables: dict[str, Path] = {}
    for key in EXECUTABLE_KEYS:
        raw = executable_mapping.get(key, DEFAULT_EXECUTABLES[key])
        path = _path(
            f"blastneuron.executables.{key}", raw, base_dir=base_dir, allow_none=False
        )
        assert path is not None
        executables[key] = path
    methods = _string(
        "blastneuron.retrieval_methods",
        mapping.get("retrieval_methods", "1,2,4"),
        allow_empty=False,
    )
    if any(part.strip() not in {"1", "2", "3", "4"} for part in methods.split(",")):
        raise RetrievalConfigError(
            "blastneuron.retrieval_methods must be a comma-separated subset of 1,2,3,4"
        )
    environment = _string_mapping(
        "blastneuron.environment", mapping.get("environment")
    )
    return BlastNeuronConfig(
        executables=executables,
        retrieval_methods=methods,
        candidates=_int(
            "blastneuron.candidates",
            mapping.get("candidates", 2),
            minimum=2,
            maximum=1000,
        ),
        timeouts=_build_timeouts(_mapping("blastneuron.timeouts_s", mapping.get("timeouts_s"))),
        environment=environment,
        parallel=_build_parallel(_mapping("blastneuron.parallel", mapping.get("parallel"))),
    )


def _build_database(mapping: Mapping[str, Any], base_dir: Path) -> DatabaseConfig:
    _check_keys(
        "database",
        mapping,
        (
            "raw_root",
            "skeleton_root",
            "extraction_summary",
            "preparation_manifest",
            "labels",
            "label_filename_column",
            "label_column",
            "raw_prefix",
            "raw_suffix",
            "skeleton_prefix",
            "skeleton_suffix",
            "sampled_prefix",
            "work_dir",
            "hash_files",
            "labeled_only",
            "query_limit",
        ),
    )
    raw_root = _path(
        "database.raw_root", mapping.get("raw_root", "data/raw"), base_dir=base_dir
    )
    skeleton_root = _path(
        "database.skeleton_root",
        mapping.get("skeleton_root", "results/skeletons"),
        base_dir=base_dir,
    )
    extraction_summary = _path(
        "database.extraction_summary",
        mapping.get("extraction_summary", "results/skeletons/extraction_summary.csv"),
        base_dir=base_dir,
    )
    preparation_manifest = _path(
        "database.preparation_manifest",
        mapping.get("preparation_manifest", "data/processed/swc_manifest.csv"),
        base_dir=base_dir,
    )
    labels = _path(
        "database.labels",
        mapping.get("labels", "data/metadata/BIL_info_swc.csv"),
        base_dir=base_dir,
    )
    work_dir = _path(
        "database.work_dir",
        mapping.get("work_dir", "results/retrieval"),
        base_dir=base_dir,
        allow_none=False,
    )
    assert work_dir is not None
    sampled = mapping.get("sampled_prefix", "sampled_swc_")
    sampled_prefix = None if sampled is None else _string("database.sampled_prefix", sampled)
    query_limit = mapping.get("query_limit")
    query_limit_value = None if query_limit is None else _int(
        "database.query_limit", query_limit, minimum=1
    )
    return DatabaseConfig(
        raw_root=raw_root,
        skeleton_root=skeleton_root,
        extraction_summary=extraction_summary,
        preparation_manifest=preparation_manifest,
        labels=labels,
        label_filename_column=_string(
            "database.label_filename_column",
            mapping.get("label_filename_column", "swc__fname"),
            allow_empty=False,
        ),
        label_column=_string(
            "database.label_column",
            mapping.get("label_column", "Subclass_or_type"),
            allow_empty=False,
        ),
        raw_prefix=_string("database.raw_prefix", mapping.get("raw_prefix", "")),
        raw_suffix=_string("database.raw_suffix", mapping.get("raw_suffix", "")),
        skeleton_prefix=_string(
            "database.skeleton_prefix", mapping.get("skeleton_prefix", "")
        ),
        skeleton_suffix=_string(
            "database.skeleton_suffix",
            mapping.get("skeleton_suffix", "_principal"),
        ),
        sampled_prefix=sampled_prefix,
        work_dir=work_dir,
        hash_files=_bool("database.hash_files", mapping.get("hash_files", True)),
        labeled_only=_bool("database.labeled_only", mapping.get("labeled_only", False)),
        query_limit=query_limit_value,
    )


def _classes(name: str, value: Any) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise RetrievalConfigError(f"{name} must be a list of class names")
    classes = tuple(str(item).strip() for item in value)
    if not classes or any(not item for item in classes):
        raise RetrievalConfigError(f"{name} must contain non-empty class names")
    if len(set(classes)) != len(classes):
        raise RetrievalConfigError(f"{name} must not contain duplicates")
    return classes


def _build_representation(name: str, mapping: Mapping[str, Any], base_dir: Path) -> RepresentationEvaluationConfig:
    _check_keys(
        name,
        mapping,
        ("results", "timings", "strip_prefix", "strip_suffix", "class_overrides"),
    )
    overrides = _mapping(f"{name}.class_overrides", mapping.get("class_overrides"))
    override_paths: dict[str, Path] = {}
    for class_name, value in overrides.items():
        path = _path(
            f"{name}.class_overrides.{class_name}",
            value,
            base_dir=base_dir,
            allow_none=False,
        )
        assert path is not None
        override_paths[str(class_name)] = path
    return RepresentationEvaluationConfig(
        results=_path(f"{name}.results", mapping.get("results"), base_dir=base_dir),
        timings=_path(f"{name}.timings", mapping.get("timings"), base_dir=base_dir),
        strip_prefix=_string(f"{name}.strip_prefix", mapping.get("strip_prefix", "")),
        strip_suffix=_string(f"{name}.strip_suffix", mapping.get("strip_suffix", "")),
        class_overrides=override_paths,
    )


def _build_evaluation(mapping: Mapping[str, Any], base_dir: Path) -> EvaluationConfig:
    _check_keys(
        "evaluation",
        mapping,
        (
            "classes",
            "labels",
            "label_filename_column",
            "label_column",
            "success_only",
            "require_all_step_statuses",
            "raw",
            "skeleton",
        ),
    )
    return EvaluationConfig(
        classes=_classes("evaluation.classes", mapping.get("classes", list(DEFAULT_CLASSES))),
        labels=_path(
            "evaluation.labels",
            mapping.get("labels", "data/metadata/BIL_info_swc.csv"),
            base_dir=base_dir,
        ),
        label_filename_column=_string(
            "evaluation.label_filename_column",
            mapping.get("label_filename_column", "swc__fname"),
            allow_empty=False,
        ),
        label_column=_string(
            "evaluation.label_column",
            mapping.get("label_column", "Subclass_or_type"),
            allow_empty=False,
        ),
        success_only=_bool(
            "evaluation.success_only", mapping.get("success_only", True)
        ),
        require_all_step_statuses=_bool(
            "evaluation.require_all_step_statuses",
            mapping.get("require_all_step_statuses", True),
        ),
        raw=_build_representation(
            "evaluation.raw", _mapping("evaluation.raw", mapping.get("raw")), base_dir
        ),
        skeleton=_build_representation(
            "evaluation.skeleton",
            _mapping("evaluation.skeleton", mapping.get("skeleton")),
            base_dir,
        ),
    )


def _build_figure(mapping: Mapping[str, Any], base_dir: Path) -> FigureConfig:
    _check_keys(
        "figure",
        mapping,
        (
            "output",
            "dpi",
            "transparent",
            "width",
            "height",
            "raw_label",
            "skeleton_label",
            "raw_color",
            "skeleton_color",
            "time_ylabel",
            "accuracy_ylabel",
            "time_ylim",
            "accuracy_ylim",
            "overall_label",
        ),
    )
    time_ylim = _float_pair("figure.time_ylim", mapping.get("time_ylim", [1.0, 10000.0]))
    accuracy_ylim = _float_pair(
        "figure.accuracy_ylim", mapping.get("accuracy_ylim", [0.0, 1.2])
    )
    assert time_ylim is not None and accuracy_ylim is not None
    return FigureConfig(
        output=_path(
            "figure.output",
            mapping.get("output", "results/figures/retrieval/fig_retrieval.png"),
            base_dir=base_dir,
        ),
        dpi=_int("figure.dpi", mapping.get("dpi", 300), minimum=1, maximum=2400),
        transparent=_bool("figure.transparent", mapping.get("transparent", True)),
        width=_float("figure.width", mapping.get("width", 14.0), minimum=1.0),
        height=_float("figure.height", mapping.get("height", 4.2), minimum=1.0),
        raw_label=_string(
            "figure.raw_label", mapping.get("raw_label", "Complete axons")
        ),
        skeleton_label=_string(
            "figure.skeleton_label",
            mapping.get("skeleton_label", "Principal skeletons"),
        ),
        raw_color=_string("figure.raw_color", mapping.get("raw_color", "#7DAEE0")),
        skeleton_color=_string(
            "figure.skeleton_color", mapping.get("skeleton_color", "#EF767A")
        ),
        time_ylabel=_string(
            "figure.time_ylabel",
            mapping.get("time_ylabel", "Time (seconds, log scale)"),
        ),
        accuracy_ylabel=_string(
            "figure.accuracy_ylabel", mapping.get("accuracy_ylabel", "Accuracy")
        ),
        time_ylim=time_ylim,
        accuracy_ylim=accuracy_ylim,
        overall_label=_string(
            "figure.overall_label", mapping.get("overall_label", "Overall")
        ),
    )


def _build_acceptance(mapping: Mapping[str, Any]) -> AcceptanceConfig:
    _check_keys(
        "acceptance",
        mapping,
        (
            "raw_mean_s",
            "skeleton_mean_s",
            "raw_accuracy",
            "skeleton_accuracy",
            "tolerance_s",
            "tolerance_accuracy",
        ),
    )
    defaults = AcceptanceConfig()

    def optional_float(name: str, key: str) -> float | None:
        value = mapping.get(key, getattr(defaults, key))
        return None if value is None else _float(f"acceptance.{key}", value)

    return AcceptanceConfig(
        raw_mean_s=optional_float("acceptance", "raw_mean_s"),
        skeleton_mean_s=optional_float("acceptance", "skeleton_mean_s"),
        raw_accuracy=optional_float("acceptance", "raw_accuracy"),
        skeleton_accuracy=optional_float("acceptance", "skeleton_accuracy"),
        tolerance_s=_float(
            "acceptance.tolerance_s",
            mapping.get("tolerance_s", defaults.tolerance_s),
            minimum=0.0,
        ),
        tolerance_accuracy=_float(
            "acceptance.tolerance_accuracy",
            mapping.get("tolerance_accuracy", defaults.tolerance_accuracy),
            minimum=0.0,
        ),
    )


def load_retrieval_config(
    path: str | Path | None = None,
    *,
    base_dir: str | Path | None = None,
) -> RetrievalConfig:
    """Load and validate ``configs/retrieval.yaml``.

    ``base_dir`` is the root against which relative paths are resolved.  It
    defaults to the repository root, matching the other project configuration
    loaders.  An empty YAML file is equivalent to defaults.
    """

    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    base = Path(base_dir).resolve() if base_dir is not None else REPO_ROOT
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        with config_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    else:
        with config_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise RetrievalConfigError(
            f"retrieval config must be a mapping, got {type(data).__name__}"
        )
    _check_keys("top-level", data, RETRIEVAL_CONFIG_KEYS)
    return RetrievalConfig(
        blastneuron=_build_blastneuron(
            _mapping("blastneuron", data.get("blastneuron")), base
        ),
        database=_build_database(_mapping("database", data.get("database")), base),
        evaluation=_build_evaluation(
            _mapping("evaluation", data.get("evaluation")), base
        ),
        figure=_build_figure(_mapping("figure", data.get("figure")), base),
        acceptance=_build_acceptance(
            _mapping("acceptance", data.get("acceptance"))
        ),
        base_dir=base,
    )
