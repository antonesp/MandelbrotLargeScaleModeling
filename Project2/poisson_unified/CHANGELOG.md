# Change audit

## All supplied Python files

| File | Update |
| --- | --- |
| `Timing_Template.py` | Executable 2D reference wrapper; the common reporter implements its table layout and global MAX/MIN rates. Final-validation communication is corrected and separated. |
| `par1D.py` | Preserve last-axis slab split; adopt common loop, interior-only errors, one-rank support and shared output. |
| `poisson_solver_par_sheet.py` | Preserve first-axis sheet split; use the same halo-before-update ordering, errors, timers and schema as other solvers. |
| `par2D.py` | Preserve x/y split; remove duplicate timing and report code; eliminate overlapping full-face receive regions. |
| `par2D_numba.py` | Preserve x/y split and JIT stencil expression; move kernel to `numba_kernel.py`, warm up in setup, use sparse coordinates and one thread per rank in jobs. |
| `par_imp_square.py` | Preserve three-axis Cartesian split and callable API; use the same common measurement loop and accepted CLI as all other variants. |
| `poisson_helper.py` | Retain the manufactured forcing, analytic solution and stencil arithmetic; document array/boundary conventions. |
| `more_help_funcs.py` | Share remainder splitting and face specifications; validate empty splits; preserve misspelled helper alias; remove unrelated imports. |

## All supplied batch files

Every file below now uses Bash, the same environment loader, shared experiment
profiles, explicit placement/binding, unique result paths, direct CSV/JSON output
and post-run workload validation. User-specific home paths and display scraping
are removed.

| File | Shared profile / special change |
| --- | --- |
| `par1D.sh` | `strong_small` |
| `par1D_2nodes.sh` | `strong_medium` |
| `par1D_3nodes.sh` | `strong_large` |
| `par1D_spread.sh` | `strong_small_medium`, spread placement |
| `par2D.sh` | `strong_small` |
| `par2D_2nodes.sh` | `strong_medium` |
| `par2D_3nodes.sh` | `strong_large`; replace its inconsistent 20-iteration strong runs |
| `par2D_spread.sh` | `strong_small_medium`, spread placement |
| `par2D_numba.sh` | `strong_small_medium`; same iterations and software environment as NumPy |
| `par2D_numba_base.sh` | `strong_base`; one CPU slot, 25 iterations |
| `par2D_weak.sh` | `weak_small`; 20 fixed iterations, correct selected grid in output |
| `par2D_weak_3nodes.sh` | `weak_large`; same 20-iteration policy |
| `scaling_par_sheet.sh` | `strong_large`; add 52-rank element |
| `scaling_par_square_small.sh` | `strong_small`; add 4-rank element |
| `scaling_par_square_large.sh` | `strong_medium` |
| `scaling_par_square_very_large.sh` | `strong_large` |
| `seq.sh` | `strong_base`; explicit one-rank common NumPy baseline, replacing a reference to an unavailable source file |

## Added shared infrastructure

- `benchmark_solver.py`, `benchmark_reporting.py`, `numba_kernel.py`: common
  experiment lifecycle, reporting schema and isolated JIT kernel.
- `experiment_config.py`: canonical strong and weak workloads plus array profiles.
- `benchmark_common.sh`, `benchmark_environment.sh`, `validate_result.py`: shared
  job runner, runtime environment and output checks.
- Seven `compare_*.sh` jobs: complete matched strong, weak and spread coverage for
  all five distinct implementations; the template is not counted twice.
- `merge_results.py`: schema-checking aggregation with headers and provenance.
- `tests/`, `validate_mpi.py`, `pytest.ini`: local numerical/schema/job regressions
  and a distinct real-MPI validation runner.
- `README.md`, `requirements.txt`, `validation/`: usage, runtime requirements,
  file/job manifests and honest validation records.

## Compatibility notes

The new CSV schema is intentionally not backward compatible with positional
columns in old result files. Rerun benchmarks before combining results: halo
volume, error norms, timing reductions and communication boundaries have been
made consistent, not merely relabelled. Source-level API/CLI compatibility is
retained where the provided code exposed an entry point, but unavailable package
directories or the missing sequential source are not fabricated.
