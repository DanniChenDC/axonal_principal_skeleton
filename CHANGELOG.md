# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `run_all.py --demo` now preserves example SWCs under
  `results/demo/data/raw/demo/` instead of regenerating them.  When no example
  files are present, it still falls back to the four-neuron synthetic demo.
- Demo-mode step 01 uses the repository CCFv3 atlas and an optional
  `region_map.csv` for preserved example data; generated synthetic mode keeps
  its synthetic atlas.

### Added

- A curated four-neuron example set under `results/demo/` containing the
  four example SWCs, selected step 01-06 outputs, and the run manifest.
- Optional `--region-map` support in `scripts/01_prepare_data.py` for
  per-file `soma_region_*` / `soma_major_region` overrides.
- A `provenance` block and figure banner automatically label synthetic
  archived retrieval outputs produced by demo-mode step 10.

## [1.0.0] - 2026-12-16

### Added

- `scripts/run_all.py` and `scripts/run_all.sh`: a sequential steps 01-10
  orchestrator with per-invocation logging, timing, a JSON run manifest,
  step selection, input/pair limits, dry-run mode, and a synthetic demo
  mode (four generated whole-neuron SWCs plus a tiny synthetic atlas) for a
  fresh clone and CI.
- Demo retrieval evaluation: synthetic archived top-1 result and timing
  tables exercise `10_figure_retrieval.py --mode evaluate` without requiring
  the Linux BlastNeuron binaries.
- `--baseline-config-dir` orchestration support and
  `configs/baselines_full/`, the accelerated full-scale Liu configuration.
- `docs/reproduction.md` with environment, data, one-command and step-by-step
  commands, expected outputs, measured demo/sample runtimes, and the archived
  retrieval acceptance values.
- Expanded `docs/installation.md` covering BlastNeuron (including the external
  Linux ELF layout and build prerequisites), the pinned PC-Skeletor/Open3D
  stack, the optional CCFv3 atlas, and supported platforms.
- A top-level workflow entry point and version note in `docs/api.md`; a
  pipeline-context pointer in `docs/algorithm.md`.
- A complete `README.md` (overview, workflow, quick start, data, usage,
  configuration, testing, citation, and contact) and an updated
  `CITATION.cff` with the manuscript authors/title and release version.
- GitHub Actions CI (`.github/workflows/ci.yml`) installing the pinned
  environment, running the test suite, and exercising the demo pipeline.
- Package version `1.0.0` and `axonal_principal_skeleton.__version__`.
- Data conventions, the four-source dataset index, CCFv3 atlas conventions,
  and the special-structure exclusion rule in `data/README.md`.
- SWC parsing and tree operations (topology, tips, bifurcations, and path
  distances) in `extraction/tree.py`.
- CCFv3 annotation/structure loading, coordinate mapping, and major-region
  lookup in `visualization/ccf.py`.
- `scripts/01_prepare_data.py`, which validates SWCs with `swcgeom`, excludes
  cycle-like special structures, and writes a preparation manifest and summary.
- Tree-operation tests in `tests/test_extraction.py`.
- Manuscript Algorithm 1 extraction: farthest-leaf primary path, Scott-bandwidth
  KDE with baseline subtraction and tau truncation, attached-subtree primary
  paths, and the subtree scale/relative-length filters.
- Central thresholds in `configs/extraction.yaml` and validated configuration
  loading.
- `scripts/02_extract_skeletons.py`, including batch SWC output, a summary
  table, and optional per-axon JSON/density-CSV/PNG diagnostics for manual
  inspection.
- Synthetic-tree tests for all extraction steps, SWC serialization, and batch
  script modes.
- Thin compatibility modules under `src/extraction` for the short import path
  requested by the extraction task; the implementation remains in
  `src/axonal_principal_skeleton/extraction`.
- `cut_by_type` / `cut_axon_tree` helpers matching the reference workflow's
  type-2 axon isolation (ancestors and the soma are preserved), with batch
  script default isolation and a full-tree fallback warning.
- Configurable reference safeguards for the primary path: retain the full path
  when the soma-most bifurcation qualifies and when a density cutoff would keep
  at most `primary_fallback_fraction` of the initial path.
- PSValidity evaluation modules: PSSimplicity, symmetric k-d-tree Hausdorff
  distance, PSValidity, and the three retained-property ratios, with a
  hand-computable test example.
- `configs/metrics.yaml` plus pair-manifest loading for standalone and marked
  SWC layouts, automatic script-01/script-02 pairing, regional aggregation,
  and Table 2/3 formatting.
- `scripts/04_evaluate_validity.py` and
  `scripts/05_retained_properties.py`, including batch summaries, region
  filtering, undefined-value accounting, and optional worker threads.
- Thin `src/metrics` compatibility modules for the short metric import path.
- `PyYAML` as a runtime dependency for the centralized YAML configuration.
- Three Table 2 baselines under `src/axonal_principal_skeleton/baselines/`:
  Gao (farthest-leaf primary path plus the reference longest first-order
  collateral rules), Liu/AutoArbor (reference simplified-tree construction,
  affinity matrix, and adaptive spectral clustering), and
  Petkantchin/Markram (300 um tip radius, 1000 um path distance, reference tip
  subsampling and shared-path retention).
- `configs/baselines/{gao,liu,petkantchin}.yaml`, shared marked-SWC output
  helpers, `scripts/03_run_baselines.py` (file/directory/manifest modes,
  process workers, summaries, and Table 2 pair manifest), and
  `tests/test_baselines.py`.
- Reference-compatible node ordering and marked-SWC output: Gao retains the
  reference input order, while Liu and the Petkantchin reference variants can
  use `sort_nodes=True`; all three keep the complete isolated axon and mark
  retained nodes as type 6 for `CutByType(6)` evaluation.
- Optional `dense_reuse` Liu spectral-embedding mode and configurable
  `kmeans_n_init` for full-dataset runs; the defaults remain the reference
  per-cluster-count `SpectralClustering` call with 10 KMeans initializations.
- Step-5 visualization in `src/axonal_principal_skeleton/visualization/`:
  complete-axon/skeleton comparison overlays, XY/XZ/YZ three-view projections,
  30 um top-density common-pathway analysis with an optional PC-Skeletor call
  and deterministic MST fallback, and chunked 3-D Gaussian-KDE bifurcation
  density with a top-10% close-up.
- `configs/visualization.yaml`, validated nested visualization configuration,
  and skeleton/summary discovery shared by all figure scripts.
- `scripts/06_figure_compare.py` through `scripts/09_figure_bifurcation.py`,
  each independently runnable from `results/skeletons`, with sidecar CSV/JSON
  outputs and optional region filtering.
- `tests/test_visualization.py`, covering SciPy-compatible KDE values, voxel
  density and mean-Y restoration, PC-Skeletor fallback, rendering helpers, and
  all four CLI scripts end to end on synthetic skeletons.
- Step-6 morphology retrieval in `src/axonal_principal_skeleton/retrieval/`:
  timed BlastNeuron command wrappers and product validation, paired raw/skeleton
  databases with complete NFB featurebase assembly, strict non-self Top-1
  matching, per-query active-total timing, per-class/per-query Top-1 accuracy,
  and the two-panel Fig. retrieval.
- `configs/retrieval.yaml`, including bounded query workers, matching-memory
  admission, executable locations, and manuscript acceptance targets.
- `scripts/10_figure_retrieval.py` with `all`, `run`, and `evaluate` modes,
  archived-result reproduction of the reported `357.12 -> 11.77 s` and
  `0.69 -> 0.78` values, and a Linux-only guard for executing the BlastNeuron
  programs.
- `tests/test_retrieval.py` and in-U18 validation: 13 retrieval tests passed
  under an isolated Python 3.8 dependency directory, the acceptance script
  reproduced the manuscript values inside U18, and a two-pair real-binary
  skeleton smoke test completed both query pipelines successfully.  The real
  retrieval entry point is documented as U18/Linux-only; the Windows host is
  limited to evaluation and figure reproduction.
- Thin `src/visualization` compatibility modules mirroring the maintained
  visualization API for the task-brief import path.
- PC-Skeletor runtime backend in the default environment configuration:
  `pc-skeletor==1.0.0`, `open3d==0.19.0`, `robust-laplacian==1.0.0`,
  `mistree==1.2.0`, and `numpy==1.26.4` in `requirements.txt`,
  `pyproject.toml`, and `environment.yml`, with installation and verification
  notes in `docs/installation.md`.  The pinned stack was used to run a real
  PC-Skeletor LBC extraction.

### Changed

- Promoted the development series to the `v1.0.0` submission release.
- Replaced the README placeholder sections with final project documentation.
- Trimmed the dependency metadata to runtime packages present in the
  `pcskt_vis` conda environment.
- Added `pynrrd` and `swcgeom` to the runtime dependencies now that CCFv3
  reading and SWC validation are implemented.
- Held NumPy at 1.26.4 for the pinned PC-Skeletor/Open3D/`mistree`/
  `robust-laplacian` stack; this overrides the earlier NumPy 2.1.3 pin.

### Removed

- Speculative runtime and development dependencies not present in `pcskt_vis`:
  `h5py`, `scikit-image`, `pytest`, `pytest-cov`, `ruff`, and `build`.

## [0.1.0] - 2026-12-15

### Added

- Repository governance files: `.gitignore`, MIT `LICENSE`, `CITATION.cff`,
  packaging metadata, and this changelog.
- `.gitignore` rules for `data/`, `results/`, caches, local environments,
  model checkpoints, and large generated files.
- Python 3.10 packaging configuration, pinned to 3.10.20 to match the
  `pcskt_vis` conda environment, with pinned runtime and development
  dependencies.
- Initial `README.md` framework and repository structure template.
