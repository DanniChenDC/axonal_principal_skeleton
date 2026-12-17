# Morphology retrieval (step 6, Fig. retrieval)

This step evaluates whether the principal skeleton preserves enough morphology
for BlastNeuron retrieval.  It compares two representations of the same frozen
set of neurons:

- **raw**: the complete source axon SWC;
- **skeleton**: the principal-skeleton SWC produced by `02_extract_skeletons.py`.

The Python code schedules the original BlastNeuron executables and validates
their products; it does not reimplement their feature or matching algorithms.

## Platform requirement (U18 / Linux)

The BlastNeuron programs are Linux ELF executables.  `--mode all` and
`--mode run` must therefore run inside the U18 Ubuntu virtual machine, or
another Linux environment with the repaired binaries present.  The Windows
host is used for development, unit tests with fakes, and `--mode evaluate` on
existing result/timing tables.  `scripts/10_figure_retrieval.py` refuses to
launch `all`/`run` on a non-Linux platform instead of trying to execute the
binaries on the host.

The executables are configured in `configs/retrieval.yaml`:

```yaml
blastneuron:
  executables:
    features: external/blastneuron/bin/batch_compute
    retrieve: external/blastneuron/bin/neuron_retrieve
    prune: external/blastneuron/bin/prune_short_branch
    pointcloud: external/blastneuron/bin/main_pointcloud_match
    tree: external/blastneuron/bin/tree_matching
  retrieval_methods: "1,2,4"
  candidates: 2
```

`-m 1,2,4` uses the 21 morphology features, the 14 GMI features, and whitening
normalization.  The query is ranked against the complete database (including
itself) and only then excluded by file identity; the first non-self candidate
is used as the strict Top-1 target.  There is no fallback to another candidate.

## Modules

- `src/axonal_principal_skeleton/retrieval/blastneuron.py` — timed subprocess
  wrapper, product checks (NFB, AO, SWC), query pipeline, strict non-self
  selection, bounded workers, and matching-memory admission.
- `src/axonal_principal_skeleton/retrieval/database.py` — pairs complete axons
  with skeletons, computes one NFB record per input with `batch_compute`, and
  assembles the complete NFB featurebase.
- `src/axonal_principal_skeleton/retrieval/evaluate.py` — Top-1 accuracy,
  timing aggregation, class-specific result overrides, reports, and the
  two-panel figure.
- `src/axonal_principal_skeleton/retrieval/config.py` — validated YAML
  configuration and path resolution.

### Pairing and feature databases

The extraction summary from step 2 is authoritative when present.  Without it,
the raw and skeleton directory trees are paired by normalized stem; configure
`database.raw_prefix`, `database.skeleton_prefix`, and `database.skeleton_suffix`
for the naming convention in use.  Every raw SWC must have a skeleton unless
the authoritative summary explicitly excludes it (for example because
extraction failed).

`build_feature_database` calls `batch_compute` once per input, validates the
3-line NFB record (21 TAB-separated morphology values and 14 GMI values, all
finite), and writes the full featurebase atomically.  Any failed feature blocks
the query stage so the database is not silently reduced.  A valid per-record
NFB can be reused; its recorded feature timing is kept in a sidecar JSON.

If files named `sampled_swc_<original name>` exist beside the input, they are
used only for the prune/pointcloud/tree matching chain; the feature database
and retrieval always use the ordinary SWC.

### Timing definition

`time.monotonic()` measures each subprocess.  The reported per-neuron total is

```text
active_total_s = feature_total_s + pipeline_wall_s
```

where `pipeline_wall_s` covers retrieval, target selection, query/target
pruning, pointcloud matching, tree matching, and their product checks.  The
feature stage runs sequentially; independent query pipelines may run in
parallel with at most 12 workers and the configured CPU fraction.  Only rows
with `overall_status == "success"` and all six stage statuses equal to `"ok"`
enter the timing averages.  Unrun stages are empty, not zero.

Point-cloud matching uses the reference dense-matrix admission estimate:

```text
max(512 MiB, 2 * (20*(A^2+B^2) + 68*A*B) + 256 MiB)
```

where `A` and `B` are the pruned node counts.  Concurrent reservations are
bounded by `blastneuron.parallel.memory_budget_gib`, additionally capped by
available system memory minus the configured reserve.  On Linux the admitted
amount is also applied as the child address-space limit (`ulimit -v`).

### Top-1 accuracy

Top-1 accuracy is the fraction of query rows whose query type equals the
predicted target type, restricted to `evaluation.classes`.  A filename-to-type
table supplies labels by filename; result columns such as `query_ctype` and
`rslt1_ctype` are used only as a fallback when no label table is available.

## Configuration

`configs/retrieval.yaml` centralizes executable paths, pairing prefixes and
suffixes, label columns, evaluation classes, parallel/memory policy, figure
styling, and the acceptance targets.  Relative paths resolve against the
repository root.  Key sections:

- `blastneuron`: executables, retrieval method string, candidate count,
  per-step timeouts, environment, and worker/memory settings.
- `database`: raw/skeleton roots, optional extraction summary and preparation
  manifest, labels, naming transforms, sampled-file prefix, and work directory.
- `evaluation`: classes, labels, result/timing tables, naming transforms, and
  per-class overrides.
- `figure`: output path, labels, colors, DPI, log-time limit, and accuracy
  limit.
- `acceptance`: manuscript targets used by `--check-acceptance`.

## Running

Inside U18/Linux, build both databases, run all query pipelines, evaluate, and
draw the figure:

```bash
python scripts/10_figure_retrieval.py --mode all --workers 12
```

Only run the databases and query pipelines:

```bash
python scripts/10_figure_retrieval.py --mode run
```

Evaluate archived tables and redraw the figure on any platform:

```bash
python scripts/10_figure_retrieval.py --mode evaluate \
  --raw-results results/retrieval/raw/top1_results.csv \
  --skeleton-results results/retrieval/skeleton/top1_results.csv \
  --raw-timings results/retrieval/raw/timings.csv \
  --skeleton-timings results/retrieval/skeleton/timings.csv \
  --labels data/metadata/BIL_info_swc.csv \
  --check-acceptance
```

Useful options include `--limit` (limit query pipelines, not the database),
`--workers`, `--work-dir`, `--output-dir`, `--figure`, `--no-figure`,
`--overwrite-features`, `--raw-class-override`, and
`--skeleton-class-override`.

Outputs under the work directory:

- `<work>/pairs.csv`: frozen raw/skeleton pairing with paths and hashes;
- `<work>/<representation>/featurebase.nfb`: complete NFB database;
- `<work>/<representation>/feature_timings.csv`: per-input feature stage;
- `<work>/<representation>/timings.csv`: per-query statuses and all stage times;
- `<work>/<representation>/top1_results.csv`: query/target Top-1 rows;
- `<work>/evaluation/retrieval_summary.json`,
  `retrieval_accuracy_by_class.csv`, and `retrieval_timing_by_class.csv`;
- the figure from `figure.output`, by default
  `results/figures/retrieval/fig_retrieval.png`.

## Acceptance reproduction in U18

The U18 guest had system Python 3.6.9 and Python 3.8.0 but no pandas,
numpy, matplotlib, or pytest for Python 3.8.  A local test-only dependency
directory was created at `/home/danni/step6_deps` with the project's retrieval
tests under an isolated Python 3.8 interpreter (numpy 1.24.3, pandas 1.5.3,
matplotlib 3.7.3, PyYAML 6.0.1, pytest 7.4.4).  The repository's official
environment remains the Python 3.10 environment in `pyproject.toml`.

The retrieval package was copied to `/home/danni/step6_code` and tested inside
U18:

```bash
cd /home/danni/step6_code
PYTHONPATH=/home/danni/step6_deps:/home/danni/step6_code/src \
MPLCONFIGDIR=/home/danni/step6_mplconfig \
/usr/bin/python3.8 -m pytest tests/test_retrieval.py -q
# 13 passed
```

The archived manuscript result/timing tables were then evaluated inside U18:

```bash
REF=/mnt/hgfs/Share/step6_ref
/usr/bin/python3.8 scripts/10_figure_retrieval.py --mode evaluate \
  --raw-results "$REF/df_query_rslt_rawdata_basesomectype_Top1.data" \
  --skeleton-results "$REF/df_query_rslt_prinsktdata_basesomectype_Top1.data" \
  --raw-timings "$REF/raw_full_timings.csv" \
  --skeleton-timings "$REF/prinskt_full_timings.csv" \
  --labels "$REF/BIL_info_swc.csv" \
  --skeleton-strip-prefix OUR2_method_ \
  --output-dir results/retrieval/evaluation \
  --figure results/figures/retrieval/fig_retrieval.png \
  --check-acceptance
```

Result: **PASS**.

| Quantity | Raw | Skeleton |
|---|---:|---:|
| Mean active total time | **357.12 s** (n=885) | **11.77 s** (n=967) |
| Top-1 accuracy | **0.6942** (697/1004) | **0.7769** (780/1004) |

Speedup is 30.35x; accuracy gain is +8.27 percentage points.

A separate real-binary smoke test inside U18 copied two raw/sampled and
skeleton/sampled pairs into `/home/danni/step6_smoke`, ran the actual repaired
BlastNeuron binaries from
`/home/danni/Desktop/test/blastneuron_prinskt_fix_wyd7dtmn`, and completed both
skeleton query pipelines (`2/2 success`, including prune, pointcloud, and tree
matching).  This validates the Python wrapper and paired database path against
the real executables without running the Linux binaries on the Windows host.
