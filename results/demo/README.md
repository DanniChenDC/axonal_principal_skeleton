# Example results for the four real SWCs

This directory contains a curated example built from four real mouse-axon
SWCs.  The same inputs and configuration regenerate the full demo tree.

## Example inputs

The four SWCs are under `data/raw/demo/`:

- `1119749364_17109_2401-X9695-Y9693_reg.swc` (Peng et al. 2021)
- `1119749461_17302_2749-X14380-Y42169_reg.swc` (Peng et al. 2021)
- `17897_048.swc` (Gao et al. 2022)
- `210248_019.swc` (Qiu et al. 2024)

[data/dataset_index.csv](data/dataset_index.csv) records their provenance, and
[data/region_map.csv](data/region_map.csv) supplies the soma-region overrides
used by step 01 (`CLA -> CTXsp`, `CP -> CNU`, `FRP5 -> Isocortex`,
`CA1so -> HPF`).

## Included outputs

The checked-in subset contains selected outputs from steps 01-06:

- `data/processed/`: the validation manifest, special-structure report, and
  preparation summary;
- `skeletons/`: the four principal-skeleton SWCs and extraction summaries;
- `baselines/`: baseline summaries and the pair manifest;
- `tables/`: Table 2 validity and Table 3 retained-property results, including
  the three comparison methods under `tables/baselines/`;
- `figures/compare/`: the four-neuron comparison gallery and its sidecar
  metrics;
- [run_all/run_all_manifest.json](run_all/run_all_manifest.json): the full-run
  command and status record.

The following larger or regenerable outputs are intentionally not stored here:
the marked baseline SWCs, per-neuron comparison and three-view figures,
intermediate skeleton files, the CCFv3 atlas, and the synthetic archived
retrieval fixture.

## Reproducing the full example tree

`python scripts/run_all.py --demo` preserves the four SWCs under
`data/raw/demo/` and regenerates the full results tree, including outputs that
are not stored here.  The command uses `data/dataset_index.csv` and
`data/region_map.csv`.

The full CCFv3 atlas is not redistributed.  If it is absent, step 01 uses the
region-map overrides and skips atlas mapping for files without an override.
The committed results were produced with the repository atlas available.

## Step 10

The real retrieval step requires the Linux BlastNeuron binaries, which are not
distributed.  A demo run generates a synthetic archived retrieval fixture
under `results/demo/retrieval/` to exercise the evaluation and figure path; its
values are labelled as synthetic and are not biological results.  See
[Retrieval](../../docs/retrieval.md) for the real workflow.
