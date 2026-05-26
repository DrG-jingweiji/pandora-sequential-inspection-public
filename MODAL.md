# Modal Runs

This folder is a clean, non-Git working copy for running the full paper-scale
numerical comparison locally or on Modal. Use the shared runner for full runs;
it avoids repeating the same exact-DP solve across multiple tables.

## Local Smoke Test

```powershell
python -m experiments.run_paper_comparison --preset smoke --fresh --workers 2 --reference-figure-dir data\paper_reference_figures --output-dir output\local_smoke
```

## Modal Smoke Test

Install and authenticate Modal on the local machine first:

```powershell
pip install -r requirements-modal.txt
modal setup
```

Then launch a small remote run:

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
modal run modal_paper_shared_run.py --preset smoke --workers 2 --fresh --wait --run-name smoke_test_shared
```

Download the Modal volume output after the run:

```powershell
modal volume get pandora-paper-runs /smoke_test_shared .\modal_outputs --force
```

## Modal Full Paper-Scale Run

This uses the paper-scale sample sizes: 1,000 instances for each
`N=2,...,9`, 300 heuristic-only instances for each `N=10,...,16`,
P-opening figures for `N=1,...,8` with 200 instances per `N`, and Figure
EC.10(d) for `N=1,...,7`. The P-opening figures report
`n_P / (n_P + n_F)`. The command below runs only Option 1, the closest
paper-replication stream, on one Modal container with 64 requested CPUs and a
64-process Python worker pool. It starts with Modal `spawn`, so the run keeps
going after the local command returns.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
modal run modal_paper_shared_run.py --preset full --workers 64 --fresh --run-name paper_full_shared_64cpu
```

Download the full output:

```powershell
modal volume get pandora-paper-runs /paper_full_shared_64cpu .\modal_outputs --force
```

The main PDF will be:

```text
modal_outputs\paper_full_shared_64cpu\paper_comparison_full_report.pdf
```

Check checkpoint progress after downloading:

```powershell
python -m experiments.report_progress .\modal_outputs\paper_full_shared_64cpu\option_1\.checkpoints
```

If only a few large heuristic-only cases remain, run them as independent Modal
tasks and merge their fragments:

```powershell
# List missing large cases
modal run modal_large_case_runner.py --run-name paper_full_shared_64cpu --list-only

# Run all missing large cases and merge them into the main checkpoint
modal run modal_large_case_runner.py --run-name paper_full_shared_64cpu

# If fragments already exist, merge only
modal run modal_large_case_runner.py --run-name paper_full_shared_64cpu --merge-only
```

Then download the volume again and rebuild the PDF from checkpoints:

```powershell
modal volume get pandora-paper-runs /paper_full_shared_64cpu .\modal_outputs --force
python -m experiments.run_paper_shared --preset full --skip-experiments --output-dir .\modal_outputs\paper_full_shared_64cpu --reference-figure-dir data\paper_reference_figures
```

## Modes

The shared Modal full run reports Option 1 only.  Option 1 uses the bundled
old selected prototypical-box pool, the old `c_F > c_P` filter, seed `0`, and
old-style with-replacement sampling.

The two-option diagnostic runner, `experiments.run_paper_comparison`, can also
produce Option 2.  Option 2 uses the same recovered legacy-style data
generating process to build a new 100-box pool, applies the same `c_F > c_P`
filter and policies, and samples with a fresh seed, currently `123`.

For the P-opening figures only, the code follows the old notebook convention:
it samples from the full 100-box selected pool, uses `N=1,...,8` with 200
instances per `N`, and plots `n_P / (n_P + n_F)`.
