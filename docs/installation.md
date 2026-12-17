# Installation

## Supported platforms

| Platform | Steps 01-09 | Step 10 (retrieval) |
| --- | --- | --- |
| Linux x86_64 | Yes | Yes, with the Linux BlastNeuron executables |
| Windows x86_64 | Yes | Evaluation/figure reproduction from archived tables only |
| macOS | Expected to work for steps 01-09 | Not supported for the BlastNeuron binaries |

Python **3.10** is required (the pinned environment uses 3.10.20).  The Python
pipeline itself only uses standard-library orchestration in `run_all.py`; the
step scripts depend on the pinned packages listed below.

## Conda environment (recommended)

```bash
git clone https://github.com/DanniChenDC/axonal_principal_skeleton.git
cd axonal_principal_skeleton
conda env create -f environment.yml
conda activate axonal-principal-skeleton
```

`environment.yml` creates Python 3.10.20, installs the pinned runtime packages
from `requirements.txt`, and installs this project in editable mode.  The
main runtime dependencies are:

| Package | Version | Purpose |
| --- | --- | --- |
| `numpy` | 1.26.4 | Numeric arrays; pinned to the NumPy 1.x ABI |
| `pandas` | 2.2.3 | Manifest, result, and table handling |
| `scipy` | 1.14.1 | Spatial trees, sparse graphs, spectral helpers |
| `matplotlib` | 3.9.2 | Figures |
| `scikit-learn` | 1.5.2 | Liu/AutoArbor spectral clustering |
| `PyYAML` | 6.0.2 | Configuration |
| `pynrrd` | 1.1.3 | CCFv3 annotation reading |
| `swcgeom` | 0.11.0 | SWC validation in step 01 |
| `open3d` | 0.19.0 | Point-cloud geometry for PC-Skeletor |
| `pc-skeletor` | 1.0.0 | Laplacian-based common-pathway contraction |
| `robust-laplacian` | 1.0.0 | Point-cloud Laplacian used by PC-Skeletor |
| `mistree` | 1.2.0 | Minimum-spanning-tree backend used by PC-Skeletor |

The NumPy pin is intentional.  `robust-laplacian` 1.1.0 and NumPy 2.x crash
together on this Python 3.10/Open3D 0.19 stack.  The combination above was
used to verify a real PC-Skeletor LBC extraction.

On Windows, `mistree` may need to be built from source.  If pip reports a
missing Fortran compiler, install `gfortran` (for example through MSYS2) and
make it available on `PATH` before creating the environment.

## pip and virtual environments

```bash
python3.10 -m venv .venv
# Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

The optional test tools are not part of the runtime requirements.  Install
them with the `test` extra:

```bash
python -m pip install -e ".[test]"
```

## Verify the installation

```bash
python --version
python -c "import numpy, pandas, scipy, matplotlib, yaml, swcgeom; print('core imports OK')"
python -m pytest -q
```

PC-Skeletor check:

```bash
python -c "import numpy, open3d; from pc_skeletor import LBC; print(numpy.__version__, open3d.__version__, LBC)"
```

Expected versions start with `1.26.4 0.19.0`; the PC-Skeletor LBC class is
printed after them.  `scripts/08_figure_commonpath.py` calls this LBC path.  If
an environment intentionally omits PC-Skeletor or Open3D, the visualization
script records the import error and uses its deterministic MST fallback when
`allow_fallback` is true (the default).  Set `allow_fallback: false` in
`configs/visualization.yaml` or pass `--no-fallback` to require the real
PC-Skeletor path.

## External dependency: BlastNeuron (step 10, Linux only)

[BlastNeuron](https://doi.org/10.1007/s12021-015-9272-7) is the original
C++/Qt program used for morphology comparison, retrieval, and clustering
(Wan et al., *Neuroinformatics* 13, 487-499, 2015).  It is **not included in
this repository**.  The Python code schedules the original executables and
validates their products; it does not reimplement their feature or matching
algorithms.

The retrieval and comparison programs are Linux ELF executables.  Use the
U18 Ubuntu environment (the environment used for the manuscript runs) or
another prepared Linux host.  Obtain the BlastNeuron distribution from its
original source and build the five programs with its documented qmake/make
pipeline.  On Ubuntu 18.04 a typical build needs `build-essential`,
`qt5-qmake`, and `qtbase5-dev` (or the Qt version expected by the source
distribution):

```bash
sudo apt-get update
sudo apt-get install -y build-essential qt5-qmake qtbase5-dev
# From the BlastNeuron source root:
bash build_pipeline.sh
```

The expected binaries and their default locations are:

| Role | Executable | Default path in this repository |
| --- | --- | --- |
| Feature computation | `batch_compute` | `external/blastneuron/bin/batch_compute` |
| Retrieval | `neuron_retrieve` | `external/blastneuron/bin/neuron_retrieve` |
| Short-branch pruning | `prune_short_branch` | `external/blastneuron/bin/prune_short_branch` |
| Point-cloud matching | `main_pointcloud_match` | `external/blastneuron/bin/main_pointcloud_match` |
| Tree matching | `tree_matching` | `external/blastneuron/bin/tree_matching` |

Point `configs/retrieval.yaml` (`blastneuron.executables`) at the built files
(or at the study's repaired binaries), and make sure they are executable.
The study's Linux run used repaired binaries; if an upstream build fails on
a newer glibc or compiler, follow the build fixes from that environment or
provide a compatible Linux build.  Windows cannot execute these ELF binaries.
On Windows, step 10 is limited to `--mode evaluate` with archived top-1 result
and timing tables; see [Retrieval](retrieval.md).

Verify the executables before a full run:

```bash
ls -l external/blastneuron/bin/
file external/blastneuron/bin/batch_compute
```

## External dependency: CCFv3 atlas (optional but recommended)

Region-aware Tables 2 and 3 and the regional figure filters use the Allen
Mouse Brain CCFv3 annotation:

- `data/atlas/ccf/annotation_10.nrrd` (10 µm annotation volume)
- `data/atlas/ccf/structures.csv` (matching structure hierarchy)

The download URL and the required structure-table columns are documented in
[data/README.md](../data/README.md).  The annotation and structure table must
come from the same release.  If they are absent, step 01 can be run with
`--skip-atlas` (or `scripts/run_all.py --skip-atlas`); region columns remain
blank and regional tables report only the pooled row.

## Data

The full raw SWC datasets, metadata sidecars, and the atlas are not
redistributed.  Follow [data/README.md](../data/README.md) to download the four
public datasets and place them under `data/raw/<dataset_id>/`.
`data/dataset_index.csv` describes the expected layout.  Steps 01 and 02
require only raw SWCs; the atlas is needed for region assignment.  The
repository includes four real example SWCs under
`results/demo/data/raw/demo/`; `--demo` preserves them.

## Quick sanity check without downloaded data

`run_all.py` automatically uses demo mode when no source SWCs are present:

```bash
python scripts/run_all.py --demo
```

If `results/demo/data/raw/demo/` contains example SWCs (the repository includes
four real neurons), `--demo` preserves those files and runs the real-data
steps 01-09 against them.  If the folder is empty or
contains only previously generated synthetic files, it creates a small
synthetic dataset and atlas under `results/demo/`; that fallback is a software
smoke test, not a biological result.  In both cases step 10 evaluates the
synthetic archived retrieval fixture, and its outputs are labelled as such.
When the example SWCs are absent, the synthetic fallback completes in about
15 seconds on a recent desktop (the exact value depends on the machine and on
whether
PC-Skeletor is available).
