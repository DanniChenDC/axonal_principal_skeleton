"""Thin, timed wrapper around the external BlastNeuron executables.

The original BlastNeuron C++ programs stay untouched.  This module only
constructs their command lines, records wall-clock timings, enforces the
self-exclusion policy, and validates the produced artifacts (NFB feature
records, AO linker files, and SWC trees).  Query pipelines keep the original
stage order: retrieve -> prune(query/target) -> pointcloud -> tree match.

The wrapper deliberately has no dependency on the project's extraction code:
the retrieval step receives already prepared SWC files and can therefore be run
on a machine that only contains the BlastNeuron binaries and data.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import datetime as _dt
import json
import math
import os
import signal
import subprocess
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .config import BlastNeuronConfig, RetrievalConfigError

__all__ = [
    "BlastNeuronError",
    "BlastNeuronRunner",
    "FEATURE_LINE_COUNTS",
    "FeatureArtifactError",
    "FeatureRecord",
    "GMI_FEATURES",
    "MemoryGuard",
    "MemoryReservation",
    "MORPH_FEATURES",
    "ProcessResult",
    "QueryTask",
    "STEP_STATUS_COLUMNS",
    "SwcSummary",
    "TIMING_COLUMNS",
    "apply_cpu_affinity",
    "effective_worker_count",
    "estimate_pointcloud_bytes",
    "normalise_platform_path",
    "parse_ano_candidates",
    "read_feature_record",
    "read_featurebase",
    "resolve_target",
    "run_query_pipeline",
    "run_query_stage",
    "utcnow",
    "validate_featurebase",
    "validate_swc_file",
    "write_featurebase",
]

MORPH_FEATURES = 21
GMI_FEATURES = 14
FEATURE_LINE_COUNTS = (MORPH_FEATURES, GMI_FEATURES)

STEP_STATUS_COLUMNS = (
    "feature_status",
    "retrieval_status",
    "query_prune_status",
    "target_prune_status",
    "pointcloud_status",
    "tree_match_status",
)

TIMING_COLUMNS = [
    "index",
    "query",
    "target",
    "overall_status",
    "feature_s",
    "feature_total_s",
    "retrieval_s",
    "target_selection_s",
    "query_prune_s",
    "target_prune_s",
    "pointcloud_s",
    "tree_match_s",
    "matching_wall_s",
    "pipeline_wall_s",
    "active_total_s",
    *STEP_STATUS_COLUMNS,
    "error",
    "query_nodes",
    "target_nodes",
    "match_nodes",
    "output_dir",
    "feature_execution_mode",
    "execution_mode",
    "max_workers",
    "cpu_affinity",
    "row_started_utc",
    "row_ended_utc",
    "pointcloud_timeout_s",
    "pointcloud_resource_wait_s",
    "pointcloud_estimated_memory_bytes",
    "pointcloud_memory_reservation_bytes",
]


class BlastNeuronError(RuntimeError):
    """An executable could not be run or an artifact was invalid."""


class FeatureArtifactError(ValueError):
    """An NFB feature record or SWC artifact violated its contract."""


def utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def estimate_pointcloud_bytes(query_nodes: int, target_nodes: int) -> int:
    """Estimate the dense-matrix payload of one point-cloud match.

    The formula follows the reference pointcloud source accounting:
    ``2 * (20*(A^2+B^2) + 68*A*B)`` bytes, with at least 512 MiB reserved and
    conservative workspace headroom.  It is an admission estimate, not a hard
    measurement of resident memory.
    """

    a = max(1, int(query_nodes))
    b = max(1, int(target_nodes))
    estimate = 2 * (20 * (a * a + b * b) + 68 * a * b) + 256 * 1024**2
    return int(max(512 * 1024**2, estimate))


@dataclass(frozen=True)
class MemoryReservation:
    """The admitted bytes and time spent waiting for matching memory."""

    limit_bytes: int
    wait_s: float


class MemoryGuard:
    """Thread-safe admission control for concurrent point-cloud matching."""

    def __init__(self, budget_bytes: int, *, min_bytes: int = 512 * 1024**2) -> None:
        self.budget_bytes = max(0, int(budget_bytes))
        self.min_bytes = max(0, int(min_bytes))
        self._used = 0
        self._condition = threading.Condition()

    def reserve(self, estimate_bytes: int):
        guard = self

        class _Reservation:
            def __init__(self) -> None:
                self._reserved = 0

            def __enter__(self) -> MemoryReservation:
                if guard.budget_bytes < guard.min_bytes:
                    raise BlastNeuronError(
                        "insufficient matching memory admission budget: "
                        f"{guard.budget_bytes} < {guard.min_bytes} bytes"
                    )
                need = max(guard.min_bytes, int(estimate_bytes))
                need = min(need, guard.budget_bytes)
                started = time.monotonic()
                with guard._condition:
                    while guard._used + need > guard.budget_bytes:
                        guard._condition.wait(timeout=5)
                    guard._used += need
                self._reserved = need
                return MemoryReservation(
                    limit_bytes=need, wait_s=time.monotonic() - started
                )

            def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
                with guard._condition:
                    guard._used -= self._reserved
                    self._reserved = 0
                    guard._condition.notify_all()
                return False

        return _Reservation()



def normalise_platform_path(value: str | Path) -> str:
    """Return the native absolute path string used in linker files."""

    return str(Path(value).expanduser().resolve())


@dataclass
class ProcessResult:
    """Result and wall-clock measurement of one external program invocation."""

    command: list[str]
    log_path: str
    started_utc: str
    ended_utc: str
    wall_s: float
    timeout_s: float
    timed_out: bool
    returncode: int | None
    status: str
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": list(self.command),
            "log": self.log_path,
            "started_utc": self.started_utc,
            "ended_utc": self.ended_utc,
            "wall_s": self.wall_s,
            "timeout_s": self.timeout_s,
            "timed_out": self.timed_out,
            "returncode": self.returncode,
            "status": self.status,
            "error": self.error,
        }


@dataclass
class SwcSummary:
    """Minimal artifact validation result for a SWC file."""

    nodes: int
    bytes: int
    roots: int


@dataclass
class FeatureRecord:
    """One validated 3-line NFB record."""

    source_path: str
    morph: tuple[float, ...]
    gmi: tuple[float, ...]
    morph_line: str
    gmi_line: str

    def lines(self) -> tuple[str, str, str]:
        return (f"SWCFILE={self.source_path}", self.morph_line, self.gmi_line)


@dataclass(frozen=True)
class QueryTask:
    """One query's input paths and feature-stage measurements."""

    index: int
    name: str
    query_file: str
    match_file: str | None
    output_dir: str
    feature_s: float | None = None
    feature_total_s: float | None = None
    feature_status: str = "ok"
    execution_mode: str = "sequential"
    max_workers: int = 1
    cpu_affinity: str = "unrestricted"


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def validate_swc_file(path: str | Path) -> SwcSummary:
    """Validate the structural contract used by the reference pipeline.

    The check mirrors the reference runner: seven finite numeric columns, an
    integer node id and parent id, unique ids, non-empty content, and parents
    that exist in the same file.  It intentionally does not re-run tree
    algorithms or repair inputs.
    """

    source = Path(path)
    if not source.is_file():
        raise FeatureArtifactError(f"SWC artifact does not exist: {source}")
    count = 0
    ids: set[int] = set()
    parents: list[int] = []
    with source.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            text = raw.strip()
            if not text or text.startswith("#"):
                continue
            columns = text.split()
            if len(columns) < 7:
                raise FeatureArtifactError("SWC fewer than seven columns")
            try:
                values = [float(value) for value in columns[:7]]
            except ValueError as exc:
                raise FeatureArtifactError("non-numeric SWC column") from exc
            if not all(math.isfinite(value) for value in values):
                raise FeatureArtifactError("non-finite SWC value")
            if values[0] != int(values[0]) or values[6] != int(values[6]):
                raise FeatureArtifactError("non-integer SWC id/parent")
            node_id = int(values[0])
            parent_id = int(values[6])
            if node_id in ids:
                raise FeatureArtifactError("duplicate SWC node id")
            ids.add(node_id)
            parents.append(parent_id)
            count += 1
    if not count:
        raise FeatureArtifactError("empty SWC")
    if any(parent != -1 and parent not in ids for parent in parents):
        raise FeatureArtifactError("missing SWC parent")
    return SwcSummary(
        nodes=count,
        bytes=source.stat().st_size,
        roots=sum(parent == -1 for parent in parents),
    )


def read_feature_record(
    path: str | Path, *, expected_path: str | Path | None = None
) -> FeatureRecord:
    """Read a single-record NFB file and validate both feature groups."""

    source = Path(path)
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise FeatureArtifactError(f"cannot read NFB file {source}: {exc}") from exc
    if len(lines) != 3:
        raise FeatureArtifactError(
            f"single-record NFB requires exactly 3 physical lines, got {len(lines)}"
        )
    if not lines[0].startswith("SWCFILE="):
        raise FeatureArtifactError("NFB path marker missing")
    stored_path = lines[0][len("SWCFILE=") :].strip()
    if not stored_path:
        raise FeatureArtifactError("NFB path is empty")
    if expected_path is not None:
        if Path(stored_path).expanduser().resolve() != Path(expected_path).expanduser().resolve():
            raise FeatureArtifactError("NFB path mismatch")
    features: list[tuple[float, ...]] = []
    for line, dimension in zip(lines[1:], FEATURE_LINE_COUNTS):
        fields = line.split("\t")
        if fields and fields[-1] == "":
            fields.pop()
        if len(fields) != dimension or any(not item.strip() for item in fields):
            raise FeatureArtifactError(
                f"invalid TAB feature dimension: expected {dimension}, got {len(fields)}"
            )
        try:
            values = tuple(float(item) for item in fields)
        except ValueError as exc:
            raise FeatureArtifactError("non-numeric feature value") from exc
        if not all(math.isfinite(value) for value in values):
            raise FeatureArtifactError("non-finite feature value")
        features.append(values)
    return FeatureRecord(
        source_path=stored_path,
        morph=features[0],
        gmi=features[1],
        morph_line=lines[1],
        gmi_line=lines[2],
    )


def read_featurebase(path: str | Path) -> list[FeatureRecord]:
    """Read and validate every record in a multi-record NFB featurebase."""

    source = Path(path)
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise FeatureArtifactError(f"cannot read featurebase {source}: {exc}") from exc
    if not lines:
        raise FeatureArtifactError("empty NFB featurebase")
    if len(lines) % 3:
        raise FeatureArtifactError(
            "NFB featurebase must contain exactly 3 physical lines per record"
        )
    records: list[FeatureRecord] = []
    for offset in range(0, len(lines), 3):
        chunk = lines[offset : offset + 3]
        if not chunk[0].startswith("SWCFILE="):
            raise FeatureArtifactError("NFB path marker missing")
        stored_path = chunk[0][len("SWCFILE=") :].strip()
        if not stored_path:
            raise FeatureArtifactError("NFB path is empty")
        features: list[tuple[float, ...]] = []
        for line, dimension in zip(chunk[1:], FEATURE_LINE_COUNTS):
            fields = line.split("\t")
            if fields and fields[-1] == "":
                fields.pop()
            if len(fields) != dimension or any(not item.strip() for item in fields):
                raise FeatureArtifactError(
                    f"invalid TAB feature dimension: expected {dimension}, got {len(fields)}"
                )
            try:
                values = tuple(float(item) for item in fields)
            except ValueError as exc:
                raise FeatureArtifactError("non-numeric feature value") from exc
            if not all(math.isfinite(value) for value in values):
                raise FeatureArtifactError("non-finite feature value")
            features.append(values)
        records.append(
            FeatureRecord(
                source_path=stored_path,
                morph=features[0],
                gmi=features[1],
                morph_line=chunk[1],
                gmi_line=chunk[2],
            )
        )
    return records


def validate_featurebase(
    path: str | Path, *, expected_paths: Sequence[str | Path] | None = None
) -> dict[str, Any]:
    """Validate a featurebase and optionally compare its ordered file list."""

    records = read_featurebase(path)
    if expected_paths is not None:
        expected = [normalise_platform_path(item) for item in expected_paths]
        actual = [normalise_platform_path(record.source_path) for record in records]
        if actual != expected:
            raise FeatureArtifactError(
                "featurebase record paths do not match the expected manifest"
            )
    return {
        "records": len(records),
        "bytes": Path(path).stat().st_size,
        "paths": [record.source_path for record in records],
        "source_paths": sorted({record.source_path for record in records}),
    }


def write_featurebase(path: str | Path, records: Iterable[FeatureRecord]) -> Path:
    """Write a validated NFB featurebase atomically."""

    records = list(records)
    if not records:
        raise FeatureArtifactError("cannot write an empty featurebase")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write("\n".join(record.lines()) + "\n")
    temporary.replace(destination)
    return destination


def parse_ano_candidates(path: str | Path) -> list[str]:
    """Return candidate SWC paths from an AO linker file.

    The original ``print_result`` writes the NFB path list directly, whose
    entries already start with ``SWCFILE=``.  A fixed build may keep that
    format; some tools write bare SWC paths.  Both layouts are accepted and
    comment lines are ignored.
    """

    source = Path(path)
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise BlastNeuronError(f"cannot read AO file {source}: {exc}") from exc
    candidates: list[str] = []
    for raw in lines:
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        if text.startswith("SWCFILE="):
            text = text[len("SWCFILE=") :].strip()
        if text:
            candidates.append(text)
    return candidates


def resolve_target(
    candidates: Sequence[str],
    *,
    query: str | Path,
    expected_paths: Mapping[str, str | Path] | None = None,
    expected_count: int | None = None,
) -> str:
    """Apply the strict non-self Top-1 policy.

    Rank candidates against the complete database, then select the first
    candidate whose file identity differs from the query.  No fallback to a
    later matching method or alternate target is attempted.
    """

    if len(candidates) < 2:
        raise BlastNeuronError("expected at least two retrieval candidates")
    if expected_count is not None and len(candidates) != expected_count:
        raise BlastNeuronError(
            f"expected {expected_count} unique candidate paths, got {len(candidates)}"
        )
    unique: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = normalise_platform_path(candidate)
        if key in seen:
            raise BlastNeuronError("retrieval returned duplicate candidate paths")
        seen.add(key)
        unique.append(candidate)

    if expected_paths is not None:
        by_name = {Path(item).name: Path(item) for item in expected_paths.values()}
        for candidate in unique:
            name = Path(candidate).name
            if name not in by_name:
                raise BlastNeuronError(
                    f"candidate {name!r} is not in the frozen database manifest"
                )
            if not Path(candidate).is_file():
                raise BlastNeuronError(f"candidate does not exist: {candidate}")
            if normalise_platform_path(candidate) != normalise_platform_path(by_name[name]):
                raise BlastNeuronError(
                    f"candidate {name!r} does not match the database manifest path"
                )

    query_name = Path(query).name
    for candidate in unique:
        if Path(candidate).name != query_name:
            return candidate
    raise BlastNeuronError("no non-self retrieval candidate")


class BlastNeuronRunner:
    """Timed command wrapper.  The instance is safe to share between threads."""

    def __init__(self, config: BlastNeuronConfig, *, work_dir: str | Path) -> None:
        self.config = config
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Low-level process execution
    # ------------------------------------------------------------------
    def _program(self, name: str) -> Path:
        try:
            program = self.config.executable(name)
        except RetrievalConfigError as exc:
            raise BlastNeuronError(str(exc)) from exc
        if not program.is_file():
            raise BlastNeuronError(
                f"BlastNeuron executable {name!r} not found: {program}"
            )
        if os.name != "nt" and not os.access(program, os.X_OK):
            raise BlastNeuronError(
                f"BlastNeuron executable {name!r} is not executable: {program}"
            )
        return program

    def _environment(self) -> dict[str, str]:
        environment = os.environ.copy()
        environment.update({str(k): str(v) for k, v in self.config.environment.items()})
        return environment

    def run(
        self,
        args: Sequence[str | Path],
        *,
        log_path: str | Path,
        timeout_s: float,
        cwd: str | Path | None = None,
        address_space_limit_bytes: int | None = None,
    ) -> ProcessResult:
        command = [str(item) for item in args]
        launch_command = list(command)
        if address_space_limit_bytes is not None and os.name != "nt":
            limit_kb = max(1, int(address_space_limit_bytes) // 1024)
            launch_command = [
                "/bin/sh",
                "-c",
                f'ulimit -v {limit_kb}; exec "$@"',
                "sh",
                *command,
            ]
        log = Path(log_path)
        log.parent.mkdir(parents=True, exist_ok=True)
        started_utc = utcnow()
        start = time.monotonic()
        timed_out = False
        error = ""
        returncode: int | None = None
        status = "launch_failed"
        popen_kwargs: dict[str, Any] = {
            "cwd": str(cwd) if cwd is not None else str(self.work_dir),
            "stdin": subprocess.DEVNULL,
            "stdout": None,
            "stderr": subprocess.STDOUT,
            "env": self._environment(),
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
        else:
            popen_kwargs["start_new_session"] = True
        try:
            with log.open("wb") as handle:
                popen_kwargs["stdout"] = handle
                process = subprocess.Popen(launch_command, **popen_kwargs)  # noqa: S603
                try:
                    returncode = process.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    self._terminate(process)
                    try:
                        returncode = process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._kill(process)
                        returncode = process.wait()
        except Exception as exc:  # launch failure or process-control error
            error = f"{type(exc).__name__}: {exc}"
            with log.open("a", encoding="utf-8") as handle:
                handle.write("\n" + traceback.format_exc())
        end = time.monotonic()
        if timed_out:
            status = "timeout"
        elif error:
            status = "launch_failed"
        elif returncode == 0:
            status = "ok"
        else:
            status = "process_failed"
        return ProcessResult(
            command=command,
            log_path=str(log),
            started_utc=started_utc,
            ended_utc=utcnow(),
            wall_s=end - start,
            timeout_s=timeout_s,
            timed_out=timed_out,
            returncode=returncode,
            status=status,
            error=error,
        )

    @staticmethod
    def _terminate(process: subprocess.Popen[Any]) -> None:
        try:
            if os.name == "nt":
                process.terminate()
            else:
                os.killpg(process.pid, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass

    @staticmethod
    def _kill(process: subprocess.Popen[Any]) -> None:
        try:
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass

    # ------------------------------------------------------------------
    # Original BlastNeuron command lines
    # ------------------------------------------------------------------
    def compute_features(
        self,
        input_swc: str | Path,
        output_nfb: str | Path,
        *,
        log_path: str | Path | None = None,
    ) -> ProcessResult:
        program = self._program("features")
        log = Path(log_path) if log_path else Path(f"{output_nfb}.log")
        return self.run(
            [program, "-i", input_swc, "-o", output_nfb],
            log_path=log,
            timeout_s=self.config.timeouts.feature,
        )

    def retrieve(
        self,
        featurebase: str | Path,
        query_swc: str | Path,
        output_ano: str | Path,
        *,
        log_path: str | Path | None = None,
        candidates: int | None = None,
        methods: str | None = None,
    ) -> ProcessResult:
        program = self._program("retrieve")
        log = Path(log_path) if log_path else Path(f"{output_ano}.log")
        return self.run(
            [
                program,
                "-d",
                featurebase,
                "-q",
                query_swc,
                "-o",
                output_ano,
                "-n",
                str(candidates if candidates is not None else self.config.candidates),
                "-m",
                methods if methods is not None else self.config.retrieval_methods,
            ],
            log_path=log,
            timeout_s=self.config.timeouts.retrieval,
        )

    def prune(
        self,
        input_swc: str | Path,
        output_swc: str | Path,
        *,
        log_path: str | Path | None = None,
    ) -> ProcessResult:
        program = self._program("prune")
        log = Path(log_path) if log_path else Path(f"{output_swc}.log")
        return self.run(
            [program, "-i", input_swc, "-o", output_swc],
            log_path=log,
            timeout_s=self.config.timeouts.prune,
        )

    def pointcloud(
        self,
        query_pruned: str | Path,
        target_pruned: str | Path,
        output_swc: str | Path,
        *,
        log_path: str | Path | None = None,
        address_space_limit_bytes: int | None = None,
    ) -> ProcessResult:
        program = self._program("pointcloud")
        log = Path(log_path) if log_path else Path(f"{output_swc}.log")
        return self.run(
            [
                program,
                "-t",
                query_pruned,
                "-s",
                target_pruned,
                "-o",
                output_swc,
            ],
            log_path=log,
            timeout_s=self.config.timeouts.pointcloud,
            address_space_limit_bytes=address_space_limit_bytes,
        )

    def tree_match(
        self,
        query_pruned: str | Path,
        target_pruned: str | Path,
        output_swc: str | Path,
        inverted_swc: str | Path,
        *,
        log_path: str | Path | None = None,
        address_space_limit_bytes: int | None = None,
    ) -> ProcessResult:
        program = self._program("tree")
        log = Path(log_path) if log_path else Path(f"{output_swc}.log")
        return self.run(
            [
                program,
                "-t",
                query_pruned,
                "-s",
                target_pruned,
                "-o",
                output_swc,
                "-r",
                inverted_swc,
            ],
            log_path=log,
            timeout_s=self.config.timeouts.tree,
            address_space_limit_bytes=address_space_limit_bytes,
        )


# ----------------------------------------------------------------------
# Query-pipeline orchestration
# ----------------------------------------------------------------------
def _artifact_status(
    row: dict[str, Any], label: str, callback: Callable[[], Any]
) -> Any:
    try:
        return callback()
    except Exception:
        row[f"{label}_status"] = "invalid_artifact"
        raise


def run_query_pipeline(
    runner: BlastNeuronRunner,
    *,
    task: QueryTask,
    featurebase: str | Path,
    database_paths: Mapping[str, str | Path],
    match_paths: Mapping[str, str | Path],
    memory_guard: MemoryGuard | None = None,
) -> dict[str, Any]:
    """Run ``retrieve -> prune(query/target) -> pointcloud -> tree`` for one query.

    ``database_paths`` and ``match_paths`` map the database file names (the
    frozen manifest identity) to the ordinary feature SWC and to the SWC used
    for matching.  The matching representation may be a low-sampled variant;
    when absent the database SWC itself is used.
    """

    output_dir = Path(task.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    row: dict[str, Any] = {
        "index": task.index,
        "query": task.name,
        "target": "",
        "overall_status": "pipeline_failed",
        "feature_s": task.feature_s,
        "feature_total_s": task.feature_total_s,
        "feature_status": task.feature_status,
        "retrieval_status": "not_run",
        "query_prune_status": "not_run",
        "target_prune_status": "not_run",
        "pointcloud_status": "not_run",
        "tree_match_status": "not_run",
        "error": "",
        "output_dir": str(output_dir),
        "feature_execution_mode": "sequential",
        "execution_mode": task.execution_mode,
        "max_workers": task.max_workers,
        "cpu_affinity": task.cpu_affinity,
        "row_started_utc": utcnow(),
        "pointcloud_timeout_s": runner.config.timeouts.pointcloud,
    }
    query_swc = Path(task.query_file)
    query_match = Path(task.match_file) if task.match_file else query_swc
    pipeline_started = time.monotonic()
    matching_started: float | None = None
    try:
        if task.feature_status != "ok":
            raise BlastNeuronError("query feature stage failed; retrieval was not run")
        retrieval = runner.retrieve(
            featurebase,
            query_swc,
            output_dir / "retrieved.ano",
            log_path=output_dir / "retrieval.log",
        )
        row["retrieval_s"] = retrieval.wall_s
        row["retrieval_status"] = retrieval.status
        if not retrieval.ok:
            raise BlastNeuronError(
                "retrieval: "
                + retrieval.status
                + ", returncode="
                + str(retrieval.returncode)
            )

        selection_started = time.monotonic()
        candidates = _artifact_status(
            row,
            "retrieval",
            lambda: parse_ano_candidates(output_dir / "retrieved.ano"),
        )
        target = _artifact_status(
            row,
            "retrieval",
            lambda: resolve_target(
                candidates,
                query=query_swc,
                expected_paths=database_paths,
                expected_count=runner.config.candidates,
            ),
        )
        row["target"] = Path(target).name
        row["target_selection_s"] = time.monotonic() - selection_started
        _write_json(
            output_dir / "selection.json",
            {
                "query": task.name,
                "query_file": str(query_swc),
                "target": row["target"],
                "top_candidates": [str(item) for item in candidates],
                "strict_nonself": True,
                "fallback": False,
            },
        )
        target_name = row["target"]
        if target_name not in match_paths:
            raise BlastNeuronError(
                f"target {target_name!r} has no matching SWC in the manifest"
            )
        target_match = Path(match_paths[target_name])
        matching_started = time.monotonic()

        query_prune = runner.prune(
            query_match,
            output_dir / "query_pruned.swc",
            log_path=output_dir / "query_prune.log",
        )
        row["query_prune_s"] = query_prune.wall_s
        row["query_prune_status"] = query_prune.status
        if not query_prune.ok:
            raise BlastNeuronError(
                "query_prune: "
                + query_prune.status
                + ", returncode="
                + str(query_prune.returncode)
            )
        row["query_nodes"] = _artifact_status(
            row,
            "query_prune",
            lambda: validate_swc_file(output_dir / "query_pruned.swc").nodes,
        )

        target_prune = runner.prune(
            target_match,
            output_dir / "target_pruned.swc",
            log_path=output_dir / "target_prune.log",
        )
        row["target_prune_s"] = target_prune.wall_s
        row["target_prune_status"] = target_prune.status
        if not target_prune.ok:
            raise BlastNeuronError(
                "target_prune: "
                + target_prune.status
                + ", returncode="
                + str(target_prune.returncode)
            )
        row["target_nodes"] = _artifact_status(
            row,
            "target_prune",
            lambda: validate_swc_file(output_dir / "target_pruned.swc").nodes,
        )

        memory_context: Any = contextlib.nullcontext(None)
        if memory_guard is not None:
            estimate = estimate_pointcloud_bytes(
                int(row.get("query_nodes") or 1), int(row.get("target_nodes") or 1)
            )
            row["pointcloud_estimated_memory_bytes"] = estimate
            memory_context = memory_guard.reserve(estimate)
        with memory_context as reservation:
            limit = None
            if reservation is not None:
                row["pointcloud_resource_wait_s"] = reservation.wait_s
                row["pointcloud_memory_reservation_bytes"] = reservation.limit_bytes
                limit = reservation.limit_bytes
            memory_kwargs = (
                {"address_space_limit_bytes": limit} if limit is not None else {}
            )
            pointcloud = runner.pointcloud(
                output_dir / "query_pruned.swc",
                output_dir / "target_pruned.swc",
                output_dir / "target_invp.swc",
                log_path=output_dir / "pointcloud.log",
                **memory_kwargs,
            )
            row["pointcloud_s"] = pointcloud.wall_s
            row["pointcloud_status"] = pointcloud.status
            if not pointcloud.ok:
                raise BlastNeuronError(
                    "pointcloud: "
                    + pointcloud.status
                    + ", returncode="
                    + str(pointcloud.returncode)
                )
            _artifact_status(
                row,
                "pointcloud",
                lambda: validate_swc_file(output_dir / "target_invp.swc"),
            )

            tree = runner.tree_match(
                output_dir / "query_pruned.swc",
                output_dir / "target_pruned.swc",
                output_dir / "match.swc",
                output_dir / "target_invp.swc",
                log_path=output_dir / "tree_match.log",
                **memory_kwargs,
            )
            row["tree_match_s"] = tree.wall_s
            row["tree_match_status"] = tree.status
            if not tree.ok:
                raise BlastNeuronError(
                    "tree_match: "
                    + tree.status
                    + ", returncode="
                    + str(tree.returncode)
                )
            row["match_nodes"] = _artifact_status(
                row,
                "tree_match",
                lambda: validate_swc_file(output_dir / "match.swc").nodes,
            )

        (output_dir / "match.ano").write_text(
            "".join(
                "SWCFILE=" + str(Path(item).resolve()) + "\n"
                for item in (
                    query_match,
                    target_match,
                    output_dir / "match.swc",
                )
            ),
            encoding="utf-8",
        )
        row["overall_status"] = "success"
    except Exception as exc:  # pipeline failures are data, not fatal batch errors
        row["error"] = str(exc)
        row["overall_status"] = "pipeline_failed"
    finally:
        if matching_started is not None:
            row["matching_wall_s"] = time.monotonic() - matching_started
        row["pipeline_wall_s"] = time.monotonic() - pipeline_started
        if task.feature_total_s is not None and math.isfinite(task.feature_total_s):
            row["active_total_s"] = task.feature_total_s + row["pipeline_wall_s"]
        elif task.feature_s is not None and math.isfinite(task.feature_s):
            row["active_total_s"] = task.feature_s + row["pipeline_wall_s"]
        row["row_ended_utc"] = utcnow()
        _write_json(output_dir / "timing.json", row)
    return row


def effective_worker_count(
    config: BlastNeuronConfig, requested: int | None = None
) -> int:
    """Choose a bounded worker count from the configured CPU policy."""

    if not config.parallel.enabled:
        return 1
    maximum = config.parallel.max_workers
    if requested is not None:
        maximum = min(maximum, max(1, int(requested)))
    cpu_count = os.cpu_count() or 1
    fraction_count = max(1, int(cpu_count * config.parallel.cpu_fraction))
    maximum = min(maximum, fraction_count)
    if hasattr(os, "sched_getaffinity"):
        try:
            permitted = sorted(os.sched_getaffinity(0))
        except OSError:
            permitted = []
        if permitted:
            maximum = min(maximum, len(permitted))
    return max(1, maximum)


def apply_cpu_affinity(workers: int) -> tuple[list[int] | None, list[int] | None]:
    """Restrict the current process to the first ``workers`` permitted CPUs.

    Returns ``(previous, selected)`` so the caller can restore the affinity.
    Platforms without ``sched_setaffinity`` return ``(None, None)``.
    """

    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        return None, None
    try:
        previous = sorted(os.sched_getaffinity(0))
        selected = previous[: max(1, int(workers))]
        if selected != previous:
            os.sched_setaffinity(0, set(selected))
        return previous, selected
    except OSError:
        return None, None


def restore_cpu_affinity(previous: list[int] | None) -> None:
    if previous and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, set(previous))
        except OSError:
            pass


def run_query_stage(
    runner: BlastNeuronRunner,
    tasks: Sequence[QueryTask],
    *,
    featurebase: str | Path,
    database_paths: Mapping[str, str | Path],
    match_paths: Mapping[str, str | Path],
    workers: int = 1,
    memory_guard: MemoryGuard | None = None,
) -> list[dict[str, Any]]:
    """Execute independent query pipelines with bounded concurrency."""

    def execute(task: QueryTask) -> dict[str, Any]:
        return run_query_pipeline(
            runner,
            task=task,
            featurebase=featurebase,
            database_paths=database_paths,
            match_paths=match_paths,
            memory_guard=memory_guard,
        )

    if workers <= 1 or len(tasks) <= 1:
        results = [execute(task) for task in tasks]
    else:
        results = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(workers, len(tasks)),
            thread_name_prefix="blastneuron-query",
        ) as pool:
            futures = {pool.submit(execute, task): task for task in tasks}
            for future in concurrent.futures.as_completed(futures):
                task = futures[future]
                try:
                    results.append(future.result())
                except Exception as exc:  # defensive: worker thread crashed
                    result = {
                        "index": task.index,
                        "query": task.name,
                        "target": "",
                        "overall_status": "pipeline_failed",
                        "feature_status": task.feature_status,
                        "feature_s": task.feature_s,
                        "feature_total_s": task.feature_total_s,
                        "retrieval_status": "not_run",
                        "query_prune_status": "not_run",
                        "target_prune_status": "not_run",
                        "pointcloud_status": "not_run",
                        "tree_match_status": "not_run",
                        "error": "worker exception: " + str(exc),
                        "output_dir": task.output_dir,
                        "execution_mode": task.execution_mode,
                        "max_workers": task.max_workers,
                        "cpu_affinity": task.cpu_affinity,
                        "row_ended_utc": utcnow(),
                    }
                    output_dir = Path(task.output_dir)
                    output_dir.mkdir(parents=True, exist_ok=True)
                    _write_json(output_dir / "timing.json", result)
                    results.append(result)
    results.sort(key=lambda row: int(row.get("index", 0)))
    return results
