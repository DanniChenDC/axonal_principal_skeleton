# PSValidity and retained-property evaluation (Tables 2 and 3)

The implementation follows the manuscript evaluation definitions and the
reference PSValidity notebook (`method_compare.ipynb`).

| Quantity | Definition |
| --- | --- |
| Skeleton length | Sum of retained edge lengths |
| Bounding-box volume | `(max_x-min_x) * (max_y-min_y) * (max_z-min_z)` |
| `PSSimplicity` | `Length(PS) / Volume(PS)` |
| `Hausdorff(PS, axon)` | Symmetric Hausdorff distance between node coordinate sets |
| `PSValidity` | `PSSimplicity * Hausdorff(PS, axon)` |
| `R(path length)` | `Length(PS) / Length(complete axon)` |
| `R(bifurcations)` | `B(PS) / B(complete axon)` |
| `R(volume)` | `Volume(PS) / Volume(complete axon)` |

`B` counts nodes with more than one child in the tree being measured. Thus a
selected path that passes through an original branch point as a degree-2 node
is not a bifurcation within the skeleton. Lower `PSSimplicity` and `PSValidity`
values are better. A zero-volume skeleton or a zero bifurcation denominator is
undefined and is recorded as `NaN`; aggregation excludes it and reports counts
rather than inventing a fallback value.

## Modules and configuration

- `src/axonal_principal_skeleton/metrics/simplicity.py`: `tree_length`,
  `bounding_box_volume`, `ps_simplicity` (reference-style aliases `tree_len`,
  `volume`, `simplicity`).
- `src/axonal_principal_skeleton/metrics/hausdorff.py`:
  `directed_hausdorff_distance`, `hausdorff_distance` (alias
  `hausdorff_distance_optimized`), `tree_hausdorff_distance`.
- `src/axonal_principal_skeleton/metrics/validity.py`: `evaluate_validity`
  returning a component record, and scalar `ps_validity`.
- `src/axonal_principal_skeleton/metrics/retained_ratios.py`:
  `retained_ratios` returning all three ratios plus raw values.
- `src/axonal_principal_skeleton/metrics/pairs.py`: pair-manifest loading,
  marked/standalone tree extraction, and the 01 + 02 automatic join.
- `src/axonal_principal_skeleton/metrics/reporting.py`: unweighted regional
  means, standard deviations, and Table 2/3 formatting.

`configs/metrics.yaml` holds the evaluation conventions:

```yaml
skeleton_type: 6
axon_type: 2
default_method: OUR2_method
std_ddof: 1
regions: [Isocortex, OLF, HPF, CTXsp, CNU, HY, HB, TH]
all_regions_label: All regions
method_labels:
  OUR2_method: Our method
  Gao2_method: Gao's method
  Liu_method: Liu's method
  Markram_method: Petkantchin's method
```

`std_ddof: 1` uses the sample standard deviation, matching pandas `.std()` in
the reference aggregation code. Regional values are means over axons, not
ratios of regional means. `All regions` is pooled over all selected axons.

## Input layout

Metric scripts accept either a pair manifest or the project's own outputs.

### Pair manifest (arbitrary methods and reference marked outputs)

```csv
method,axon_file,skeleton_file,skeleton_format,axon_type,skeleton_type,dataset_id,nrn_file_name,region
OUR2_method,data/raw/peng2021/axon.swc,results/skeletons/peng2021/axon_principal.swc,standalone,2,6,peng2021,axon.swc,HY
Gao2_method,reference/Gao2_method/Gao2_method_axon.swc,reference/Gao2_method/Gao2_method_axon.swc,marked,,6,peng2021,axon.swc,HY
```

Relative paths are relative to the manifest file.

- `standalone`: `skeleton_file` is a separate connected skeleton SWC. When
  `axon_type` is set (normally `2`), the complete-axon file is first restricted
  to that type, keeping required ancestors including the soma.
- `marked`: the file contains a complete axon with retained skeleton nodes
  marked by `skeleton_type`; selecting that type recovers the skeleton subtree.
  This is the reference method-comparison layout.

### Project 01 → 02 automatic join

```bash
python scripts/04_evaluate_validity.py \
  --prepared-manifest data/processed/swc_manifest.csv \
  --extraction-summary results/skeletons/extraction_summary.csv \
  --output results/tables

python scripts/05_retained_properties.py \
  --prepared-manifest data/processed/swc_manifest.csv \
  --extraction-summary results/skeletons/extraction_summary.csv \
  --output results/tables
```

The join uses `(dataset_id, source filename)` to obtain the
`soma_major_region` from the script-01 manifest.  If script 02 ran in directory
mode and has no `dataset_id`, a source filename that is unique in the
preparation manifest is used as a fallback.  Inputs without a configured region
remain in the per-axon outputs but are excluded from regional tables and
counted in the JSON summary.

## Baseline generation (`03_run_baselines.py`)

The three comparison methods write the marked layout used above:

```bash
python scripts/03_run_baselines.py \
  --manifest data/processed/swc_manifest.csv \
  --config-dir configs/baselines \
  --output results/baselines --workers 8

python scripts/04_evaluate_validity.py \
  --pairs results/baselines/baseline_pairs.csv \
  --output results/tables/baselines
```

Outputs under `results/baselines/<method_key>/` preserve the input-relative
path.  `baseline_summary.csv/.json` record one row per method and input, and
`baseline_pairs.csv` uses the canonical marked-pair columns.  Method keys
`Gao2_method`, `Liu_method`, and `Markram_method` already match
`configs/metrics.yaml`.  Regional Table 2 aggregation uses the
`soma_major_region` of the preparation manifest; directory-mode inputs have no
region and therefore remain in the per-axon CSV but are excluded from regional
tables.

Method-specific reference conventions are centralized in the three YAML files:

- Gao: farthest-leaf primary path, then the single longest first-order
  collateral from the reference angle rules;
- Liu/AutoArbor: reference simplified-tree construction, reference affinity
  matrix, adaptive spectral clustering over 2..10 clusters, and shared
  root-to-LCA paths for every cluster;
- Petkantchin/Markram: tip pairs within 300 um Euclidean distance and 1000 um
  path distance, reference tip subsampling, and shared root-to-LCA paths for
  every tip cluster.

`liu.yaml` also exposes `spectral_embedding_mode: dense_reuse` and
`kmeans_n_init` for full runs.  `dense_reuse` computes one eigen-decomposition
and reuses it for all candidate cluster counts; `kmeans_n_init: 1` uses one
KMeans initialization per count.  Both trade robustness for speed on very
large batches; the defaults `reference` and `10` match the reference script's
clustering calls.

## Scripts and outputs

### `04_evaluate_validity.py`

Computes PSValidity components and Table 2. Useful options: `--methods`,
`--limit`, `--workers`, `--verbose`, and `--save-pairs`.

Outputs in `results/tables/` (or `--output`):

- `ps_validity_per_axon.csv`: one row per pair with status, region, node counts,
  skeleton length/volume, PSSimplicity, Hausdorff, PSValidity, and error text.
- `ps_validity_by_region.csv`: numeric long table with method, region, counts,
  means, and standard deviations for all three components.
- `table2_ps_validity.csv`: `Region` × method cells formatted as
  `mean ± SD`; one `All regions` row.
- `ps_validity_summary.json`: counts, configuration, method labels, outputs,
  and excluded-record counts.

### `05_retained_properties.py`

Computes the three retained ratios for a selected method (default:
`metrics.yaml`'s `default_method`, or the only method present). Use `--method`
to choose another method; `--limit`, `--workers`, and `--verbose` are also
available.

Outputs:

- `retained_ratios_per_axon.csv`: all ratios plus raw lengths, bifurcation
  counts, and bounding-box volumes.
- `retained_properties_by_region.csv`: numeric regional statistics.
- `table3_retained_properties.csv`: paper-style Table 3 percentages.
- `retained_properties_all_regions.csv`: pooled row for the selected method.
- `retained_properties_summary.json`: counts, configuration, and outputs.

## Small-sample and full-dataset checks

A hand-computable example (see `tests/test_metrics.py`) has a skeleton of
length 4 and bbox volume 2 and a complete axon of length 5, bbox volume 3, and
one bifurcation. Its scores are PSSimplicity 2, Hausdorff 1, PSValidity 2,
and retained ratios 0.8, 1.0, and 2/3. The same example is used to test the
marked-pair loader and both scripts end to end.

The metric functions were also checked against the reference notebook's
recorded scores for `211393_174.swc`: the reference reports
`HD=160.621236`, `PSSimplicity=2.949028e-05`, and
`PSValidity=0.004736766` for its method. The project's double-precision SWC
parser reproduces these within a relative difference of about `1e-5`
(the reference stored coordinates as float32). Retained ratios on a sample of
reference OUR2_method Jiao files reproduce the paper's regional ranges
(about 40% path length, 3.9% bifurcations, and 57% volume).

For the 25,272-axon scale, use the automatic 01 + 02 commands above; they are
designed for batch operation and accept `--workers` for file-level
parallelism. The 25,272 figure is the paper's count after region exclusion;
the script records excluded/undefined rows explicitly rather than forcing them
into a regional mean.
