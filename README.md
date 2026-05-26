# Pandora's Box Problem with Sequential Inspections

This repository contains Python code for the numerical experiments in:

> **The Pandora's Box Problem with Sequential Inspections**
> Ali Aouad, Jingwei Ji, and Yaron Shaposhnik
> *Operations Research*

The code provides:
- A **solver library** (`pandora/`) implementing optimal and heuristic policies for the PSI problem
- **Experiment runners** (`experiments/`) that reproduce all tables and figures from the paper
- **Tests and validation** (`tests/`) comparing generated output against the paper's published results

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the tutorial to see how the library works
python tutorial.py

# Quick smoke run that builds the paper/code comparison PDF
python -m experiments.run_paper_shared --preset smoke --fresh --workers 2 --reference-figure-dir data/paper_reference_figures

# Full paper-scale comparison run.
# This writes to output/paper_shared_full/ by default.
python -m experiments.run_paper_shared --preset full --fresh --workers 64 --reference-figure-dir data/paper_reference_figures

# Optional Modal instructions for the full run are in MODAL.md
```

## Repository Structure

```
pandora/                    Core solver library
  box.py                    Box class with opening thresholds
  solver.py                 DP solver: naive Bellman and structured DP
  policies.py               Heuristic policies: index, Whittle, STP, committing, Weitzman
  instance_generator.py     Random instance generation and prototypical box pools
  utils.py                  Helper functions

data/
  legacy_box_pools/         Bundled paper box pool

experiments/                Experiment runners
  config.py                 Parameters matching the paper's experimental setup
  parallel.py               Parallel execution engine with crash-recovery checkpointing
  exp_coverage.py           Theorem coverage analysis -> Table 1
  exp_dp_comparison.py      Naive vs structured DP -> Table 2
  exp_policy_benchmark.py   Policy benchmark -> Tables 3, 4, EC.1
  replicate_table4.py       Focused Table 4 diagnostic driver
  exp_p_opening.py          P-opening analysis -> Figures EC.9, EC.10
  figures.py                Matplotlib figure generators
  formatting.py             LaTeX table formatters
  run_all.py                CLI entry point
  run_paper_shared.py       Shared-computation paper/code comparison runner
  run_paper_comparison.py   Two-option diagnostic comparison runner

tests/                      Validation and comparison
  test_box_thresholds.py    Unit tests for threshold computations
  test_dp_values.py         Unit tests for DP optimal values
  test_dp_efficiency.py     Tests for structured DP efficiency gains
  test_policies.py          Unit tests for heuristic policies
  validate_against_paper.py Compares generated tables to paper values
  comparison.tex            LaTeX source for visual comparison document
  comparison.pdf            Paper figures/tables vs generated output

tutorial.py                 Step-by-step walkthrough for solving a single instance
requirements.txt            Python dependencies
```

## Using the Library

The tutorial (`tutorial.py`) demonstrates the full workflow. Here is a condensed version:

```python
from pandora.box import Box
from pandora.solver import PandoraSolver
from pandora.policies import index_policy, best_committing_policy

# Define a box: 2 values, 2 types, with inspection costs
box = Box(
    value_list=[2.0, 8.0],
    cond_prob_matrix=[[0.8, 0.2], [0.3, 0.7]],  # Pr[V=v | Type=t]
    type_probs=[0.6, 0.4],
    c_P=0.5,   # cost of partial inspection (reveals type)
    c_F=1.5,   # cost of full inspection (reveals value)
)

# Check thresholds (Eqs. 2–5 in the paper)
print(box.f_threshold)   # σ^F
print(box.p_threshold)   # σ^P
print(box.fp_threshold)  # σ^{F/P}

# Solve a 3-box instance optimally via DP
solver = PandoraSolver([box1, box2, box3])
opt_value = solver.solve_dp()

# Evaluate a heuristic policy
idx_value = solver.evaluate_policy(index_policy)
print(f"Index policy achieves {idx_value / opt_value:.1%} of optimal")

# Find the best committing policy (enumerates F/P partitions)
partition, com_value = best_committing_policy(solver)
```

### Key Classes

| Class / Function | Paper Reference | Description |
|---|---|---|
| `Box` | Definition 1, Eqs. 2–5 | A single box with type structure, inspection costs, and computed thresholds |
| `PandoraSolver` | Eq. 1, Theorems 1–3 | Solves a PSI instance via naive or structured DP |
| `index_policy` | Section 5.1 | Index-based heuristic using threshold ordering |
| `whittle_policy` | Section 5.2 | Whittle's integral policy |
| `stp_policy` | Section 5.3 | Single-type policy |
| `best_committing_policy` | Section 5.4 | Best committing policy π^{F*,P*} |
| `weitzman_policy` | Section 3 | Weitzman's original policy (ignores P-opening) |

### Generating Random Instances

```python
from pandora.instance_generator import load_legacy_box_pool

# Load the bundled paper pool and apply the old notebook c_F > c_P filter.
boxes = load_legacy_box_pool(filter_cF_gt_cP=True)

# Sample N boxes from the pool for an instance
import numpy as np
rng = np.random.RandomState(42)
instance = [boxes[i] for i in rng.randint(0, len(boxes), size=5)]
```

## Reproducing the Paper's Experiments

### What Gets Generated

| Output File | Paper Reference |
|---|---|
| `table_1_coverage.csv/.tex` | Table 1 — Coverage rates of Theorems 1–3 |
| `table_2_dp_comparison.csv/.tex` | Table 2 — Naive vs structured DP (states, revisits, runtime) |
| `table_3_performance.csv/.tex` | Table 3 — Normalized policy performance (mean, std, worst) |
| `table_4_exact_optimality.csv/.tex` | Table 4 — Fraction of instances achieving optimality, with only the paper columns |
| `table_EC1_runtime.csv/.tex` | Table EC.1 — Policy runtimes |
| `figure_3_prototypical_boxes.png` | Figure 3 — Prototypical box scatter plot |
| `figure_EC8_*.png` | Figure EC.8 — Box selection visualization |
| `figure_EC9a_*.png`, `figure_EC9b_*.png` | Figure EC.9 — P-ratio and Weitzman performance |
| `figure_EC10a_*.png` through `figure_EC10d_*.png` | Figure EC.10 — Dispersion and "more boxes" analysis |

All output is written to the `output/` directory.

### Running Experiments

```bash
# Full paper-scale comparison run.
# Builds the side-by-side paper/code report and writes all generated tables/figures.
python -m experiments.run_paper_shared --preset full --fresh --workers 64 --reference-figure-dir data/paper_reference_figures

# Quick smoke run of the same report pipeline.
python -m experiments.run_paper_shared --preset smoke --fresh --workers 2 --reference-figure-dir data/paper_reference_figures

# Lower-level runner for one generated option.
# Default: bundled paper pool, c_F > c_P filter, seed 0, old sampling stream.
python -m experiments.run_all --fresh

# Resume the same run from checkpoints
python -m experiments.run_all

# Same design with fresh instances
python -m experiments.run_all --instance-source fresh --seed 123 --fresh

# Quick smoke run
python -m experiments.run_all --small --fresh

# Run a single experiment through the general runner.
# This also defaults to the paper instance stream.
python -m experiments.run_all -e coverage          # Table 1
python -m experiments.run_all -e dp_comparison      # Table 2
python -m experiments.run_all -e policy_benchmark   # Tables 3, 4, EC.1
python -m experiments.run_all -e p_opening          # Figures EC.9, EC.10
python -m experiments.run_all -e box_scatter        # Figures 3, EC.8

# Focused Table 4 check from the bundled paper pool
python -m experiments.replicate_table4 --n-range 2:9

# Focused Table 4 probe generated from scratch with the old Experiment.py
# prototype-selection rule. This does not read the bundled old pool.
python -m experiments.replicate_table4 --pool-source legacy-generated --prototype-boxes 40 --n-range 2:5

# Focused Table 4 probe generated from scratch with the old candidate-blocking
# rule and the mixed threshold order observed in the stored old pool.
python -m experiments.replicate_table4 --pool-source legacy-generated-mixed --prototype-boxes 100 --n-range 2:5

# Use the newer reorganized generator instead of the paper pool
python -m experiments.run_all --instance-source generated

# Optional diagnostic: focused Table 4 replication from the bundled old pool
python -m experiments.replicate_table4 --pool-source old --n-range 2:9
```

### CLI Options

| Flag | Description |
|---|---|
| `--experiment`, `-e` | Run a specific experiment (`coverage`, `dp_comparison`, `policy_benchmark`, `p_opening`, `box_scatter`, or `all`) |
| `--small` | Quick test with reduced N range and fewer instances |
| `--workers N`, `-w N` | Number of parallel worker processes (default: 3) |
| `--fresh` | Clear all checkpoints and start from scratch |
| `--instance-source paper\|fresh\|generated\|legacy-generated\|legacy-generated-mixed` | Instance source. Default: `paper` |
| `--seed N` | Random seed. Defaults to `0` for `paper` and `1` for `fresh` |
| `--pool-source legacy-generated-mixed\|legacy-generated\|generated\|old` | Advanced pool override for diagnostic/backward-compatible runs |
| `--prototype-boxes N` | Number of generated prototypes in legacy-generated pool modes. Default: 100 |
| `--legacy-max-attempts N` | Maximum random draws for legacy-style prototype generation |
| `--table4-pool-source benchmark\|old` | Pool for Table 4. Default: `benchmark`, the same generated pool used by Tables 3/EC.1 |
| `--legacy-pool-dir PATH` | Override the bundled legacy pool directory |
| `--table4-n-range SPEC` | Override Table 4 N range, e.g. `2:5` |
| `--table4-reps N` | Override Table 4 instances per N |
| `experiments.replicate_table4 --pool-source legacy-generated` | Generate a focused Table 4 test pool using the old `Experiment.py` candidate-blocking rule |
| `experiments.replicate_table4 --pool-source legacy-generated-mixed` | Same candidate-blocking rule, but without the archived source's `sigma^P > sigma^F` prefilter |
| `experiments.replicate_table4 --prototype-boxes N` | Number of generated prototypes for focused Table 4 runs |
| `experiments.run_paper_shared --preset full` | Full paper-scale run and comparison PDF using shared per-instance computations |
| `experiments.run_paper_shared --preset diagnostic` | Intermediate N=2..7 comparison PDF |
| `experiments.run_paper_shared --preset smoke` | Small smoke test of the report pipeline |

### Parallel Execution and Crash Recovery

Experiments run in parallel using Python's `ProcessPoolExecutor`. Intermediate
results are checkpointed to `output/.checkpoints/` as JSONL files. If a run is
interrupted (crash, Ctrl-C, SSH disconnect), re-running the same command
automatically resumes from the last checkpoint:

```bash
python -m experiments.run_paper_shared --preset full --fresh    # interrupted at 40%
python -m experiments.run_paper_shared --preset full            # resumes from checkpoint
```

Use `--fresh` to discard checkpoints and restart. This is necessary when
changing parameters (e.g., switching between `--small` and full runs).

For the paper comparison runner, use the same command without `--fresh` to
resume from checkpoints. To rebuild only the comparison PDF after a completed
or partially completed run, use:

```bash
python -m experiments.run_paper_shared --preset full --skip-experiments --reference-figure-dir data/paper_reference_figures
```

### Runtime Estimates

With 4 parallel workers on a modern machine:

| Experiment | Approximate Time |
|---|---|
| Coverage (Table 1) | ~2 hours |
| DP comparison (Table 2, N≤7) | ~3 hours |
| Policy benchmark (Tables 3, 4, EC.1, N≤14) | ~45 hours |
| P-opening analysis (Figures EC.9, EC.10) | ~2 hours |
| **Total** | **~50 hours** |

The `--small` flag reduces this to ~30 minutes for a quick sanity check.

### Full Paper Comparison Run

To generate all paper and appendix tables/figures and a side-by-side
paper/code comparison PDF, run:

```bash
python -m experiments.run_paper_shared --preset full --fresh --workers 64 --reference-figure-dir data/paper_reference_figures
```

The full preset uses:

| Setting | Value |
|---|---|
| Report mode | Option 1 only: bundled paper box pool, seed 0 |
| Main pool filter | `c_F > c_P` |
| DP-based N range | 2--9 |
| DP-based replications | 1,000 per N |
| Heuristic-only N range | 10--16 |
| Heuristic-only replications | 300 per N |
| P-opening figure N range | 1--8 |
| P-opening figure replications | 200 per N |
| P-opening figure ratio | `n_P / (n_P + n_F)` |
| Figure EC.10d N range | 1--7 |
| Workers | 64 in the recommended full-run command |

The shared full-run command is the recommended release command because it
avoids recomputing the same exact-DP solves across multiple tables.  The older
two-option diagnostic runner, `experiments.run_paper_comparison`, is retained
for robustness checks where Option 2 uses a freshly generated legacy-style pool
and sampled instances from a fresh seed.

For a small smoke report, run:

```bash
python -m experiments.run_paper_shared --preset smoke --fresh --workers 2 --reference-figure-dir data/paper_reference_figures
```

For the N=2..7 intermediate report, run:

```bash
python -m experiments.run_paper_shared --preset diagnostic --fresh --workers 12 --reference-figure-dir data/paper_reference_figures
```

Full-run outputs are written to `output/paper_shared_full/` by default,
including:

- `table_1_coverage.csv/.tex`
- `table_2_dp_comparison.csv/.tex`
- `table_3_performance.csv/.tex`
- `table_4_exact_optimality.csv/.tex`
- `table_EC1_runtime.csv/.tex`
- `figure_3_prototypical_boxes.png`
- `figure_EC8_prototypical_boxes_selection.png`
- `figure_EC9a_p_ratio_vs_proportion.png`
- `figure_EC9b_weitzman_vs_proportion.png`
- `figure_EC10a_low_dispersion.png`
- `figure_EC10b_high_dispersion.png`
- `figure_EC10c_p_ratio_vs_dispersion.png`
- `figure_EC10d_p_ratio_vs_num_boxes.png`
- `paper_comparison_full_report.pdf`

The comparison PDF includes paper reference tables and, when
`--reference-figure-dir` is supplied, the paper's original figure PNGs side by
side with the generated figures.

### Prototypical Box Pools

The default `paper` instance source loads the bundled 100-box paper pool from
`data/legacy_box_pools/legacy_selected_boxes_100_0p5.json`, applies the old
notebook filter `c_F > c_P`, and samples boxes with replacement from the
remaining 56 boxes using `np.random.RandomState(0).randint(...)`.  This is the
stream used to generate the stored old `instance.json` files for `N=2,...,9`.
Figures EC.9 and EC.10a--c follow the old `P-F_ratios.ipynb` convention
instead: they sample from the full 100-box selected pool, use `N=1,...,8` with
200 replications per N, and plot `n_P / (n_P + n_F)`.

For fresh robustness checks, use the same pool and sampling rule with a new
seed:

```bash
python -m experiments.run_all --instance-source fresh --seed 123 --fresh
```

Other instance sources are available for diagnostics:

- `--instance-source generated` uses the newer reorganized generator.
- `--instance-source legacy-generated` uses the recovered old candidate-blocking
  rule and imposes `sigma^P > sigma^F`.
- `--instance-source legacy-generated-mixed` uses the same candidate-blocking
  rule without the `sigma^P > sigma^F` prefilter.
- `--pool-source old` is a backward-compatible alias for the bundled paper pool.

To force Table 4 to use the same benchmark pool explicitly, run:

```bash
python -m experiments.run_all --table4-pool-source benchmark
```

## Validating Results

After running experiments, you can compare the output against the paper's
published values:

```bash
# Automated tolerance-based comparison against paper tables
python tests/validate_against_paper.py

# Visual side-by-side comparison (precompiled PDF in tests/)
# To regenerate after re-running experiments:
cd tests && tectonic comparison.tex
```

The visual comparison document (`tests/comparison.pdf`) places each paper table
and figure above the corresponding generated output for easy manual inspection.

**Note on reproducibility:** The default paper-replication path uses the
bundled paper pool, applies the old `c_F > c_P` filter, and samples from that
pool with the old notebook RNG stream.  The generated-pool modes are retained
for robustness checks and diagnostics.

## Running Unit Tests

```bash
pytest tests/ -v
```

The unit tests validate threshold computations, DP values, structured DP
efficiency, and heuristic policy implementations against reference instances.

## Notation Reference

The code uses the paper's notation throughout:

| Symbol | Code | Meaning |
|---|---|---|
| c_F | `c_F` | F-opening (full inspection) cost |
| c_P | `c_P` | P-opening (partial inspection) cost |
| σ^F | `f_threshold` | F-threshold (Eq. 2) |
| σ^{F\|t} | `f_thresholds_by_type[t]` | Conditional F-threshold (Eq. 3) |
| σ^P | `p_threshold` | P-threshold (Eq. 4) |
| σ^{F/P} | `fp_threshold` | FP-threshold (Eq. 5) |

### Dispersion Metric

The dispersion measure used in Figures EC.10a–c is Var(σ^F) + Var(σ^P) computed
across the boxes in each instance. The paper's text describes this as "sum of
standard deviations," but the code computes the sum of variances, which matches
the formula used to generate the published figures.

## Experimental Parameters

All parameters are defined in `experiments/config.py` and match the paper's
Section 6:

| Parameter | Value | Description |
|---|---|---|
| Support size | 5 | Number of possible prize values per box |
| Max types | 3 | Maximum number of types per box |
| Values | U(0, 10) | Prize value distribution |
| c_F | U(0, 5) | F-opening cost distribution |
| c_P | U(0, 3) | P-opening cost distribution, with c_P ≤ c_F |
| Small instances | 1000 | Instances per N for N = 2, ..., 9 |
| Large instances | 300 | Instances per N for N = 10, ..., 16 |
| Prototypical boxes | 100 | Size of the box pool |
| Seed | 0 | Random seed for reproducibility |
