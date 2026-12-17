# Principal-skeleton extraction (Algorithm 1)

The implementation follows the manuscript algorithm and the reference extraction
workflow.  It is split into four stages that can be inspected independently.
It is step 02 of the complete workflow; see the [reproduction
guide](reproduction.md) for the full 01-10 pipeline and
`scripts/run_all.py` for the one-command entry point.

| Stage | Module | Main entry points |
| --- | --- | --- |
| Axon isolation for whole-neuron inputs | `extraction/tree.py` | `cut_by_type`, `cut_axon_tree` |
| Farthest soma-to-leaf path | `extraction/primary_path.py` | `find_farthest_leaf`, `farthest_leaf_path`, `extract_primary_path` |
| Scott-bandwidth KDE and tau truncation | `extraction/density.py` | `scott_bandwidth`, `gaussian_kde_density`, `compute_density_profile`, `cutoff_bifurcation` |
| Attached-subtree paths and filtering | `extraction/subtree.py` | `find_attached_subtrees`, `build_subtree_candidates`, `select_subtree_candidates` |
| Top-level orchestration and SWC output | `extraction/skeleton.py` | `extract_principal_skeleton`, `write_skeleton_swc` |

The maintained package is `src/axonal_principal_skeleton/extraction`.  Thin
compatibility modules under `src/extraction` re-export the same API for the
short `extraction` import path.

## Input and output

The algorithm expects a validated, connected SWC tree rooted at the soma.  The
tree model (`extraction/tree.py`) allows sparse node identifiers, non-binary
branch points, and parent rows that appear after their children.

The extraction core does not filter by SWC type.  Whole-neuron source SWCs can
contain type-3/4 dendrites, so the reference workflow first applied
`CutByType(2)`.  The same operation is available as
`cut_by_type(tree, 2)` / `cut_axon_tree(tree)`; it keeps every type-2 node and
all required ancestors (including the type-1 soma) while removing other
neurites.  The batch script performs this isolation by default and falls back
to the full tree with a warning only when no type-2 nodes are present.

`extract_principal_skeleton` returns a `SkeletonExtractionResult` that contains:

- the farthest leaf and untrimmed soma-to-leaf path;
- every bifurcation on that path in leaf-to-soma order;
- the scalar positions, raw KDE density, baseline-subtracted density, Scott
  bandwidth, threshold, and qualifying indices;
- the selected truncation node and the retained primary path;
- every attached-subtree candidate with its own primary-path step, length, and
  selected flag;
- the final SWC-ready node set, in root-first parent-before-child order.

The input tree is not modified.

## Details

### 1. Farthest leaf and initial path

For a path root `s` (the soma or a subtree root), the algorithm selects

```
l_f = argmax over leaves l of Dist_T(s, l)
```

where distances are summed along tree edges (not straight-line distance).
Ties use SWC-file leaf order for a whole tree and deterministic child order in
a subtree.  The initial path is the unique `s`-to-`l_f` path.

A bifurcation is any path node with more than one child.  The reference data
are predominantly binary, but multifurcations are handled without a special
case.

### 2. Bifurcation positions and KDE

Let the bifurcations on the initial path be ordered from `l_f` toward the soma.
Their scalar positions are cumulative Euclidean landmark separations:

```
p_1 = ||b_1 - l_f||
p_i = p_{i-1} + ||b_i - b_{i-1}||,  i > 1
```

With `N` positions, the bandwidth follows Scott's rule:

```
h = std(p, ddof=1) * N^(-1/5)
```

The density at every bifurcation position is the closed-form univariate
Gaussian KDE in the manuscript.  It is equivalent to
`scipy.stats.gaussian_kde(..., bw_method="scott")` for non-degenerate data.
The implementation evaluates it in chunks to avoid a large temporary matrix,
while retaining the `O(N^2)` KDE semantics.

Baseline subtraction and truncation are:

```
rho_tilde(p_i) = rho(p_i) - min_j rho(p_j)
tau = tau_factor * max_i rho_tilde(p_i)
```

A node qualifies when `rho_tilde >= tau` (inclusive), `tau_factor` defaults to
`0.8`, and truncation requires at least two qualifying bifurcations.  The
cutoff is the last qualifying node encountered from the leaf toward the soma;
the retained path is the soma-to-cutoff prefix.  With fewer than two
qualifying nodes, the initial path is retained and the reason is recorded.
A constant/zero-variance sample produces a flat, degenerate profile with no
qualification instead of an undefined KDE peak.

Two reference-workflow safeguards are enabled by default because real axons
can contain a dense bifurcation cluster close to the soma:

1. **Terminal guard** (`terminal_density_guard: true`): if the soma-most
   bifurcation on the path qualifies, retain the full initial path instead of
   cutting almost at the soma.  Set it to `false` for the literal pseudocode
   behavior.
2. **Primary-length fallback** (`primary_fallback_fraction: 0.5`): if a
   density-selected cutoff retains at most this fraction of the initial
   longest path, keep the full initial path.  Set the fraction to `0` to
   disable this check.

The same primary-path procedure, including these safeguards, is applied to
each attached subtree.

### 3. Attached subtrees and path selection

An attached subtree is rooted at a child of a primary-path node that is not on
the primary path.  By default, only internal primary-path nodes produce
candidates.  Children of the terminal node are the dense terminal arbor at
which the KDE step stopped, so considering them would immediately undo the
density truncation; this matches the reference workflow.  Set
`include_terminal_subtrees: true` for the alternative interpretation.

Each candidate is processed with the same primary-path procedure, rooted at the
first node after the attachment.  Its reported length `L_i` excludes the single
connecting edge from the primary path; the final skeleton includes that edge
because original parent links are retained.

Let `Length(P)` be the retained primary-path length and `max_i L_i` the longest
candidate.  Both criteria are inclusive:

```
max_i L_i >= subtree_fraction * Length(P)      # default 0.1
L_i >= relative_length * max_j L_j             # default 0.5
```

If the first criterion fails, the primary path alone is returned.  If it
passes, all candidates meeting the relative-length criterion are added as a
connected union.  Zero-length leaf branches are never added.

### 4. SWC output

`skeleton_swc_text` / `write_skeleton_swc` preserve original SWC identifiers,
coordinates, radii, and parent links.  Rows are written root-first with parents
before children.  Every selected node receives the configured `skeleton_type`
(6 by default, the custom type used by the reference workflow).  Header
comments record the source, thresholds, and path/skeleton lengths.

## Configuration

All thresholds come from `configs/extraction.yaml`:

```yaml
tau_factor: 0.8
relative_length: 0.5
subtree_fraction: 0.1
primary_fallback_fraction: 0.5
terminal_density_guard: true
include_terminal_subtrees: false
skeleton_type: 6
coordinate_precision: 6
```

`ExtractionConfig` validates ranges and rejects unknown keys.  A missing file,
invalid value, or unknown key raises `ConfigError` rather than silently
changing the algorithm.

## Batch usage and manual verification

Process a small directory and write diagnostics for the first three axons:

```bash
python scripts/02_extract_skeletons.py \
  --input data/raw/peng2021 \
  --limit 3 --inspect 3 \
  --output results/skeletons
```

The batch adapter isolates SWC type 2 (axon) by default.  Use
`--axon-type N` for a different code or `--no-axon-filter` to extract from the
entire tree.

Process all validated rows of the preparation manifest:

```bash
python scripts/02_extract_skeletons.py \
  --manifest data/processed/swc_manifest.csv \
  --output results/skeletons
```

The batch script always writes `extraction_summary.csv` and
`extraction_summary.json`.  For every inspected file it also writes:

- `<name>.json`: every path, bifurcation, KDE value, threshold, candidate
  length, selection decision, and skeleton node set;
- `<name>_density.csv`: one row per path bifurcation with raw density,
  baseline density, threshold, and qualifying flag;
- `<name>.png`: a four-panel preview of the longest path/cutoff, subtree
  candidates, final skeleton, and density profile.

The summary's `n_nodes_input`, `n_leaves_input`, and `n_bifurcations_input`
describe the tree that entered Algorithm 1 (after optional axon isolation).
Rows record a warning when the requested axon type was absent and the full
input tree was used.

Existing skeleton outputs are skipped unless `--overwrite` is given.  Failed
inputs are recorded and the batch continues; the process exits non-zero when
any file failed.
