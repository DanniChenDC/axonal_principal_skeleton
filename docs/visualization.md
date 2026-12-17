# Visualization (step 5)

Scripts 06-09 generate the manuscript comparison, three-view, common-pathway,
and critical-bifurcation figures. All four read principal-skeleton SWCs from
`results/skeletons`; each can be run on its own. When
`results/skeletons/extraction_summary.csv` is present, its `input_file` column
supplies the complete axon used in the comparison and three-view overlays and
its optional region columns power `--region` filtering. Without a summary the
scripts still render the skeletons alone.

```bash
python scripts/06_figure_compare.py
python scripts/07_figure_threeview.py
python scripts/08_figure_commonpath.py
python scripts/09_figure_bifurcation.py
```

Defaults and shared styles live in [`configs/visualization.yaml`](../configs/visualization.yaml).
The YAML loader validates unknown keys and ranges; an empty file means use
defaults.

## Script 06 — complete axon vs. principal skeleton

`06_figure_compare.py` follows the reference `decom_methods.ipynb` comparison
style: the complete axon is drawn in light blue, the principal skeleton in
red, and the soma as a black dot. A selected complete source axon is isolated
to the type-2 axon subtree when it is a raw whole-neuron SWC; already marked
SWCs are used as-is.

Outputs under `results/figures/compare/`:

- `<skeleton>_compare.png` (one 3-D panel per selected neuron);
- `compare_gallery.png` (grid of all selected panels);
- `compare_metrics.csv` (length, bifurcation count, bounding-box volume, and
  skeleton/axon length ratio);
- `compare_run.json` (selected inputs, outputs, warnings).

Use `--no-source` to render skeletons without loading complete axons.

## Script 07 — three-view projections

`07_figure_threeview.py` follows the reference XY/XZ/YZ projection layout,
with equal aspect, micrometre axis labels, the complete axon ghosted, the
principal skeleton highlighted, and the soma marked.

Outputs under `results/figures/three_view/`:

- `<skeleton>_xy.png`, `<skeleton>_xz.png`, `<skeleton>_yz.png`;
- `<skeleton>_three_view.png` (combined three-panel figure);
- `three_view_metrics.csv`;
- `three_view_run.json`.

Configure `three_view.planes` to subset the planes or set
`three_view.combined: false` (or pass `--no-combined`).

## Script 08 — population common pathway

`08_figure_commonpath.py` implements the reference
`population_topo_observation2.ipynb` / `pc-skeletor.ipynb` population workflow:

1. Pool principal-skeleton nodes across the selected neurons and reflect
   right-soma neurons using the configured midline (`z -> 11400 - z` by
   default).
2. Voxelize at 30 µm (`common_pathway.voxel_size_um`) and discard the Y voxel
   index, counting nodes per XZ pixel.
3. Keep pixels whose count is at least
   `density_fraction * maximum_pixel_count`. The manuscript range is
   0.10-0.20; the default is 0.15 without an arbitrary percentile cutoff.
4. Restore one 3-D point per retained pixel: pixel-center X/Z and the mean Y
   of the nodes in that voxel.
5. Run PC-Skeletor's Laplacian-based contraction (`LBC`, `down_sample=0.008`)
   after normalizing to `[0, 1]`, then map the contracted cloud back to
   micrometres. A deterministic minimum-spanning-tree diameter path is
   returned as `path_points` for display.
6. Render the XZ density map, the restored high-density cloud, the contracted
   skeleton, and the representative path.

PC-Skeletor is part of the default environment.  The pinned combination is
`pc-skeletor==1.0.0`, `open3d==0.19.0`, `robust-laplacian==1.0.0`,
`mistree==1.2.0`, and `numpy==1.26.4`.  The NumPy 1.26 pin is deliberate:
`mistree` 1.2.0 and `robust-laplacian` 1.0.0 use the NumPy 1.x ABI, while
`robust-laplacian` 1.1.0 crashes on this Python 3.10 / Open3D 0.19 stack.  If
an existing environment was built from an older requirements file, install the
same pins with:

```bash
python -m pip install "numpy==1.26.4" "open3d==0.19.0" \
  "pc-skeletor==1.0.0" "robust-laplacian==1.0.0" "mistree==1.2.0"
```

If `pc-skeletor` or `open3d` cannot be imported and `allow_fallback: true`, the
script records the error and uses the deterministic MST path instead, which
keeps the figure and data outputs available offline. Set
`allow_fallback: false` (or pass `--no-fallback`) to require PC-Skeletor.

Outputs under `results/figures/common_pathway/`:

- `common_pathway.png`;
- `common_pathway_pixel_density.csv`, `common_pathway_high_density_pixels.csv`,
  `common_pathway_high_density_points.csv`;
- `common_pathway_skeleton_points.csv`, `common_pathway_representative_path.csv`;
- `common_pathway_summary.json` and `common_pathway_run.json`.

Useful options: `--region PL5`, `--voxel-size`, `--density-fraction`,
`--limit`, `--max-points`, `--no-fallback`.

## Script 09 — critical bifurcation density

`09_figure_bifurcation.py` implements the reference
`nrn_bifurcation_observation.ipynb` population analysis:

1. Collect all nodes with more than one child from the selected principal
   skeletons and normalize the hemispheres.
2. Fit a 3-D Gaussian KDE. The default Scott factor is
   `N ** (-1 / (3 + 4))`, matching `scipy.stats.gaussian_kde`; covariance is
   evaluated in chunks so the `O(N^2)` point pairs are not materialized at
   once.
3. Select the highest-density `top_fraction` (default 10%) of nodes, using
   the reference notebook's `int(N * fraction)` floor (at least one node is
   kept for very small regional populations).
4. Render the full 3-D density, its XZ projection, and a close-up of the
   top-density band with the same global color normalization.

`bifurcation.max_points` deterministically subsamples very large populations
before fitting/evaluation; the sampling state and analyzed node count are
recorded in `critical_bifurcation_summary.json`.

Outputs under `results/figures/bifurcation/`:

- `critical_bifurcation.png`;
- `critical_bifurcation_density.csv` (x, y, z, density, is_top);
- `critical_bifurcation_top10.csv` (sorted top-density nodes);
- `critical_bifurcation_summary.json` and `critical_bifurcation_run.json`.

Useful options: `--region ZI`, `--top-fraction`, `--max-points`,
`--bandwidth`, `--limit`.

## Python API and compatibility path

The maintained modules are under
`src/axonal_principal_skeleton/visualization/`:

```python
from axonal_principal_skeleton.visualization import (
    load_visualization_config,
    build_common_pathway,
    analyse_bifurcation_points,
    render_three_view,
)
```

The short task-brief path is also available through thin re-export facades:

```python
from visualization.three_view import render_three_view
from visualization.common_pathway import build_common_pathway
from visualization.critical_bifurcation import analyse_bifurcation_points
```

See [`api.md`](api.md#visualization-api) for the function signatures and
result fields. `tests/test_visualization.py` exercises the KDE against SciPy,
the voxel-density selection, the PC-Skeletor fallback, all rendering helpers,
and each of the four scripts end to end on synthetic SWC results.
