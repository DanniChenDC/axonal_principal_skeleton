# API reference

This page documents the public Python API and the workflow entry point.  The
maintained package is `axonal_principal_skeleton`; thin compatibility modules
under `src/extraction`, `src/metrics`, `src/visualization`, and
`src/baselines` re-export the same objects under the short import paths
`extraction`, `metrics`, `visualization`, and `baselines`.  The package
version is available as
`axonal_principal_skeleton.__version__` (`1.0.0`).

## Workflow entry point

`scripts/run_all.py` (or `scripts/run_all.sh`) is the top-level CLI.  It runs
the numbered scripts in order, records every command and duration in
`results/run_all/run_all_manifest.json`, and writes per-step logs under
`results/run_all/logs/`.

```bash
python scripts/run_all.py --demo          # example or synthetic demo
python scripts/run_all.py --workers 8     # real data, steps 01-10
python scripts/run_all.py --steps 1,2,6-9 --skip-baselines
```

Key options are `--demo/--no-demo`, `--data-dir`, `--steps`, `--limit`,
`--workers`, `--skip-atlas`, `--skip-baselines`, `--overwrite`,
`--retrieval-mode {auto,run,evaluate,skip}`, `--dry-run`, and `--quiet`.
When no source SWCs are present, the script uses demo mode unless `--no-demo`
is supplied.  `--demo` preserves user-supplied or included example SWCs under
`results/demo/data/raw/demo/` and uses the repository CCFv3 atlas plus an
optional `region_map.csv`; if the folder is empty or contains only generated
synthetic files, it creates a synthetic demo dataset instead.  Step 10 still
evaluates synthetic archived tables and labels them as a smoke test when the
Linux BlastNeuron environment is unavailable.  See
[Reproduction](reproduction.md) for the complete command list and expected
outputs.

```python
from axonal_principal_skeleton.extraction import (
    ExtractionConfig,
    extract_principal_skeleton,
    load_extraction_config,
    read_swc,
)
```

## Top-level extraction

### `load_extraction_config(path=None) -> ExtractionConfig`

Read and validate `configs/extraction.yaml` (or an explicit path).  Unknown keys
and out-of-range values raise `ConfigError`.  An empty YAML file means defaults.

`ExtractionConfig` fields: `tau_factor`, `relative_length`, `subtree_fraction`,
`primary_fallback_fraction`, `terminal_density_guard`,
`include_terminal_subtrees`, `skeleton_type`, and `coordinate_precision`.
`config.replace(...)` returns a validated copy; `config.to_dict()` returns a
JSON-friendly mapping.

### `extract_principal_skeleton(tree, config=None, **overrides) -> SkeletonExtractionResult`

`tree` is a validated project `Tree`.  `config` may be an `ExtractionConfig`, a
mapping, a YAML path, or `None`.  Optional keyword overrides are
`tau_factor`, `relative_length`, `subtree_fraction`,
`primary_fallback_fraction`, `terminal_density_guard`, and
`include_terminal_subtrees`.

The result exposes:

- `result.primary`: `PrimaryPathResult`, including `farthest_leaf_id`,
  `initial_path_ids`, `bifurcation_ids`, `density_profile`, `cutoff_id`,
  `path_ids`, `path_length`, `truncated`, and `fallback_reason`.
- `result.selection`: `SubtreeSelection`, including `candidates`,
  `selected_indices`, `selected_count`, `max_length`, `min_total_length`, and
  `relative_length_threshold`.
- `result.skeleton_ids`, `result.skeleton_length`, and `result.n_nodes`.
- `result.to_dict()`: a JSON-serializable record of all steps.
- `result.to_swc_text()`, `result.write_swc(path)`, and
  `write_skeleton_swc(result, path)`.

Example:

```python
tree = read_swc("data/raw/peng2021/axon.swc")
config = load_extraction_config("configs/extraction.yaml")
result = extract_principal_skeleton(tree, config)
result.write_swc("results/skeletons/axon_principal.swc")
print(result.primary.cutoff_id, result.primary.truncated)
print(result.selection.selected_count, result.selection.reason)
```

## Axon isolation helper

`cut_by_type(tree, type_code)` returns the connected subtree containing all
nodes of that SWC type plus their ancestor nodes.  `cut_axon_tree(tree)` is the
type-2 convenience wrapper used by the reference workflow.  Neither function
mutates the input tree.  A tree with no nodes of the requested type raises
`ValueError` instead of returning an empty tree.

The batch script uses `cut_by_type(tree, 2)` by default; `--axon-type` selects
another code and `--no-axon-filter` bypasses isolation.  The extraction core
itself expects an axon tree and does not apply this filter.

## Stage-level functions

### Primary path

`find_farthest_leaf(tree, root_id=None)` returns the farthest leaf by tree-path
distance.  `farthest_leaf_path` returns the root-to-leaf identifiers.

`extract_primary_path(tree, root_id=None, tau_factor=0.8,
primary_fallback_fraction=0.5, terminal_density_guard=True)` returns a
`PrimaryPathResult`.  Supplying `root_id` runs the procedure on a rooted subtree
and excludes the connecting edge above that root.  Paths begin at `root_id`.
The fallback/guard defaults match the reference workflow; see
[Algorithm](algorithm.md) for their exact behavior.

`bifurcations_on_path(tree, path_ids)` returns bifurcations ordered from the
leaf toward the root/soma.  A node is a bifurcation when it has more than one
child.

### Density

`scott_bandwidth(samples)` returns `std(samples, ddof=1) * N**(-1/5)`.

`gaussian_kde_density(samples, evaluation_points=None)` evaluates the
closed-form Gaussian KDE.  For constant samples it returns a flat unit profile,
so downstream baseline subtraction has no peak.

`compute_density_profile(positions, tau_factor=0.8)` returns a
`DensityProfile` with positions, raw KDE density, baseline-subtracted density,
bandwidth, threshold, qualifying indices, and `is_degenerate`.

`cutoff_bifurcation(profile, bifurcation_ids, min_qualifying=2)` returns the last
qualifying node in leaf-to-soma order, or `None` when fewer than
`min_qualifying` nodes qualify.

### Attached subtrees

`find_attached_subtrees(tree, primary_path_ids, include_terminal=False)` finds
off-path children of primary-path nodes.  The terminal node's children are
excluded by default.

`build_subtree_candidates(tree, primary_path_ids, tau_factor=0.8,
include_terminal=False)` applies the primary-path procedure to every attached
subtree.

`select_subtree_candidates(candidates, primary_path_length,
relative_length=0.5, subtree_fraction=0.1)` applies the scale gate and
relative-length filter.  `SubtreeSelection.selected_candidates` and
`selected_path_ids` expose the retained paths.

`extract_subtree_selection(...)` is a convenience wrapper combining the two
steps.

### SWC output

`order_skeleton_nodes(tree, node_ids)` validates that the node set retains the
root and is parent-closed, then returns a root-first ordering.

`skeleton_swc_text(tree, node_ids, skeleton_type=6, precision=6, comments=())`
renders SWC text.  `write_swc_subset` writes through a temporary file and
replaces the destination after the write completes.
`write_skeleton_swc(result, path)` uses the result's configuration and records
extraction metadata as SWC comments.

## Evaluation metrics

```python
from axonal_principal_skeleton.metrics import (
    evaluate_validity,
    retained_ratios,
    load_metrics_config,
)
```

- `tree_length(tree)`, `bounding_box_volume(tree)`, and
  `ps_simplicity(skeleton_tree)` implement PSSimplicity.  `tree_len`, `volume`,
  and `simplicity` are reference-style aliases.
- `hausdorff_distance(points_a, points_b)` is symmetric;
  `directed_hausdorff_distance` evaluates one direction and
  `tree_hausdorff_distance(skeleton_tree, axon_tree)` accepts trees.
- `evaluate_validity(skeleton_tree, axon_tree)` returns a
  `PSValidityResult` with `skeleton_length`, `skeleton_volume`, `ps_simplicity`,
  `hausdorff`, and `ps_validity`; `ps_validity(...)` returns the scalar score.
- `retained_ratios(skeleton_tree, axon_tree)` returns a `RetainedRatios` object
  with `path_length`, `bifurcations`, and `volume` ratios plus raw values.
- `load_metrics_config(path)` reads `configs/metrics.yaml` and validates the
  region order, method labels, SWC types, and standard-deviation convention.
- `resolve_evaluation_pairs`, `read_pairs_manifest`, and
  `build_pairs_from_extraction` support automatic and generic batch pairing;
  `load_pair_trees` returns `(skeleton_tree, axon_tree)` for standalone or
  marked pairs.
- `aggregate_by_region`, `format_validity_table`, and `format_retained_table`
  implement the regional aggregation and Table 2/3 formatting.

See [Evaluation](evaluation.md) for formulas, manifests, CLI usage, and output
files.  Thin `src/metrics` compatibility modules re-export this API for the
short `metrics/...` import path.

## Visualization API

```python
from axonal_principal_skeleton.visualization import (
    load_visualization_config,
    load_records,
    render_three_view,
    render_comparison_panel,
    build_common_pathway,
    analyse_bifurcation_points,
)
```

- `load_visualization_config(path=None)` reads and validates
  `configs/visualization.yaml`.  `VisualizationConfig.to_dict()` returns a
  JSON/YAML-friendly mapping and unknown keys raise
  `VisualizationConfigError`.
- `load_records(input_root, summary=None, data_dir=None, region=None,
  limit=None)` discovers `*.swc` skeletons and optionally joins
  `extraction_summary.csv` on `output_file` to supply `source_path`,
  `dataset_id`, and `region`.  `read_skeleton(record)` and
  `load_axon_tree(record, config)` load the skeleton and its complete axon.
- `render_three_view(axon_tree, skeleton_tree, output_dir, config=config,
  stem=stem)` writes separate XY/XZ/YZ projections and a combined figure, and
  returns a `{plane: Path}` mapping containing `combined`.
- `render_comparison_panel(...)` and `render_comparison_gallery(...)` implement
  the reference complete-axon/skeleton overlay and gallery.  The gallery takes
  `(label, skeleton_tree, axon_tree)` examples.
- `voxelize_xz_density(points, voxel_size_um=30.0)` returns a pixel table with
  `pixel_i`, `pixel_k`, and `point_count`; `select_high_density_pixels` applies
  the reference cutoff; `high_density_points` restores pixel-center X/Z and
  mean-Y coordinates.
- `pc_skeletor_path(points, down_sample=0.008)` normalizes, calls PC-Skeletor
  `LBC`, and restores micrometres.  `extract_representative_path` prefers that
  path and records a deterministic MST fallback when the optional dependency
  is unavailable.  `build_common_pathway` returns a `CommonPathwayResult` with
  `voxel` (`VoxelDensityResult`) and `representative`
  (`RepresentativePath`) fields.
- `plot_common_pathway` and `write_common_pathway_data` render the XZ density
  map and 3-D common path and write the pixel/point/path CSV and JSON files.
- `kde_density(points, chunk_size=512, bandwidth=None)` evaluates the same
  covariance form as `scipy.stats.gaussian_kde` in chunks.
  `select_top_density(density, fraction=0.10)` returns the boolean top band.
  `analyse_bifurcation_points` returns a `BifurcationAnalysis` with `points`,
  `density`, `top_mask`, `top_points`, and `top_density`; `plot_bifurcation_density`
  and `write_bifurcation_data` render/write the full density and top close-up.
- `morphology_metrics(tree)` returns path length, bifurcation count, and
  axis-aligned bounding-box volume.

The maintained package is `src/axonal_principal_skeleton/visualization/`.
Thin `src/visualization` modules re-export the same modules for the short
`visualization/...` task-brief path.

## Retrieval API

```python
from axonal_principal_skeleton.retrieval import (
    BlastNeuronRunner,
    build_feature_database,
    discover_pairs,
    evaluate_accuracy,
    evaluate_timing,
    load_retrieval_config,
    run_representation,
)
```

- `load_retrieval_config(path=None)` validates `configs/retrieval.yaml` and
  resolves paths against the repository root.
- `discover_pairs(config.database, base_dir=...)` builds the frozen
  raw/skeleton pairing from the extraction summary (preferred) or by
  normalized filename and dataset directory.
- `build_feature_database(pairs, representation, runner, work_dir, ...)` runs
  `batch_compute` per input, validates each 3-line NFB record, and assembles
  the complete featurebase.
- `BlastNeuronRunner` exposes `compute_features`, `retrieve`, `prune`,
  `pointcloud`, and `tree_match`; each returns a timed `ProcessResult`.
- `run_representation(config, pairs, representation, runner, ...)` builds the
  featurebase and runs the independent query pipelines with the configured
  worker and matching-memory policy.
- `evaluate_accuracy`, `evaluate_timing`, and `build_retrieval_report` compute
  the Top-1 and active-total statistics, including configurable per-class
  result overrides.
- `write_retrieval_reports`, `plot_retrieval_figure`, and `check_acceptance`
  write the sidecar tables/JSON, draw Fig. retrieval, and compare the measured
  overall values with the manuscript targets.

The actual BlastNeuron execution is Linux/U18-only.  On Windows use
`--mode evaluate` with archived result/timing tables.  See
[Retrieval](retrieval.md) for the pairing rules, timing definition, and U18
test procedure.

## Compatibility import path

The short compatibility paths live under `src/extraction`, `src/metrics`,
and `src/visualization`.  These modules re-export the maintained APIs from
`src/axonal_principal_skeleton/`; no algorithm code is duplicated there.
