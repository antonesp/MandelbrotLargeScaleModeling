# Unified Poisson benchmark project

This directory contains updated versions of **all 25 supplied files**: eight
Python files and 17 batch scripts. Shared implementation, reporting and batch
support files are included, along with seven complete-comparison jobs and tests.
Keep the delivered files together. The original uploads were a flat collection;
this is a runnable flat project, not an inferred recreation of unavailable
`Mads/`, `Anton/` or `Jacobs_God_Code/` directory trees.

## What is preserved

All variants solve the same three-dimensional manufactured problem on
`[-1, 1]^3`, using zero Dirichlet boundaries, float64 C-order arrays, a
seven-point Jacobi stencil and a zero initial solution. Here, 1D/2D/3D describes
the **process decomposition**, not the dimensionality of the PDE.

| Entry point | Process grid | Distinguishing implementation |
| --- | --- | --- |
| `par1D.py` | `1 x 1 x P` | Partition the last array axis (z); strided face traversal. |
| `poisson_solver_par_sheet.py` | `P x 1 x 1` | Partition the first array axis (x); sheet traversal. |
| `par2D.py` | `Px x Py x 1` | Cartesian x/y partition, full z on each block. |
| `par2D_numba.py` | `Px x Py x 1` | Same partition, original JIT stencil expression and local error kernel. |
| `par_imp_square.py` | `Px x Py x Pz` | Three-axis Cartesian partition. |
| `Timing_Template.py` | `Px x Py x 1` | Executable reference using the same reporting implementation. |

`benchmark_solver.py` now owns the common setup and iteration loop.
`benchmark_reporting.py` owns the template-style display, timing-derived metrics
and output schema. Thin original-name entry points select only the decomposition
and kernel, so timing logic cannot drift between copies.

The square solver retains `run_Poisson_square(N_int, max_it=..., max_err=...,
report=...)`, returning the final true error. Its historical callable default
`max_err=1e-6` is retained for API compatibility; **all command-line entry points**
share defaults `N=50`, `maxiter=1000000`, `tolerance=1e-14`. Both legacy positional
arguments and named flags work. The old misspelling `--tolerence` remains an alias
for `--tolerance`. The misspelled helper `send_recive` is also retained as an alias.

## Shared experiment policy

The supplied timing template did not specify an iteration schedule. Rather than
silently pick different values per implementation, the delivered project uses
`experiment_config.py` as the sole workload definition.

**Strong scaling:** `N_int=1000`, negative tolerance, and the original non-spread
`par1D.sh`, `par1D_2nodes.sh`, `par1D_3nodes.sh` schedule. The one-rank baseline uses
25 iterations from the supplied `seq.sh`.

| Ranks | Iterations, in matching order |
| --- | --- |
| 1 | 25 |
| 4, 8, 12, 16, 20, 24 | 72, 108, 108, 156, 192, 222 |
| 28, 32, 36, 40, 44, 48 | 270, 300, 330, 342, 366, 408 |
| 52, 56, 60, 64, 68, 72 | 426, 450, 492, 498, 534, 594 |

For a given rank count, this schedule is identical across NumPy, Numba, both
1D traversals, 2D, 3D, and packed/spread placement. No wrapper has its own table.
Because iteration counts vary with rank count, compare **time per iteration**,
iteration rate, or MLUP/s, not raw solver-loop times. For strong-scaling speedup,
use `(loop_time_1 / iterations_1) / (loop_time_P / iterations_P)`.

**Weak scaling:** preserve the supplied grid sizes and use **20 iterations at
every rank count**, adopting the fixed count from `par2D_weak_3nodes.sh`. This is
an explicit change to the low-rank weak jobs, whose old iteration counts varied.
Strong and weak are different workloads; equality of iteration counts across
implementations applies within the same experiment and rank count.

| Ranks | Interior side lengths, in matching order |
| --- | --- |
| 1, 2, 4, 8, 16, 24 | 500, 630, 794, 1000, 1260, 1442 |
| 32, 40, 48, 56, 64, 72 | 1587, 1710, 1817, 1913, 2000, 2080 |

The rounded weak sizes give approximately constant global interior work per
rank. The CSV records the actual size and update count rather than pretending
the rounded workloads are exact. Negative tolerance forces the requested count,
but every iteration still performs the same global error reduction.

## Timing contract and deliberate corrections to the template

The report retains the template's **global maximum/minimum** timing table and
its **end-to-end versus compute-only** performance table. The timing clock is
`perf_counter()`, and each rank measures its own elapsed durations before global
MAX/MIN reductions. Clock timestamps from different hosts are never subtracted.

| Phase | Included work |
| --- | --- |
| Setup / overhead | Communicators, decomposition, arrays, datatypes, setup collectives, Numba warm-up, and the final pre-loop barrier. |
| Solver loop wall time | All iterations, halo exchange, stencil and local error, global error reductions, swaps and loop overhead. |
| Compute (stencil+diff) | Local stencil, local iterate-difference maximum, output assignment and finite-error check. The Numba implementation computes its difference inside the JIT kernel. |
| Communication (MPI) | Per-iteration face exchanges and per-iteration convergence Allreduce only. |
| Final validation | Deallocation of unneeded arrays, owned-cell analytic-error calculation, and its final Allreduce. |
| Total wall time | Setup + loop + final validation on each rank. |

The initial alignment barrier, imports/MPI startup, argument parsing, final
MAX/MIN timing reductions, optional solution gathering, datatype/communicator
cleanup, LSF query and file/console output are outside the measured total.

Two intentional corrections matter for interpretation:

1. The supplied template added the **post-loop true-error Allreduce** to the
   communication counter but divided that counter by **loop time**. The new
   code places it in final validation instead. No phase outside the loop is
   reported as a share of the loop.
2. Error checks now use **owned interior cells only**. Ghost values can refer to
   an older iterate, particularly after the final swap. They are not independent
   degrees of freedom and must not affect steady or final error.

Phase maxima can belong to different ranks, so their displayed shares need not
sum to 100%. The loop maximum, not rank zero's local time, is used for iteration
rate and end-to-end throughput.

For `U = N_int**3 * iterations`:

- End-to-end MLUP/s = `U / (loop_time_max * 1e6)`.
- Compute-only MLUP/s = `U / (compute_time_max * 1e6)`.
- Each column's modelled MB/s = its MLUP/s times **240**.
- Each column's nominal MFLOP/s = its MLUP/s times **9**.

Here "end-to-end" follows the template and means the **solver loop including
MPI**, not total application startup/setup/validation time. The 240-byte and
9-FLOP constants are retained comparison models, **not measured hardware memory
traffic or instruction counts**. In particular, a fused JIT kernel need not
have the NumPy kernel's actual memory traffic.

Numba is warmed up on a small representative float64 C-order input during
setup, before the timed loop. Its real solution remains zero-initialized. A cold
JIT cache can still increase setup and total time; it does not inflate the first
measured iteration. The shared batch environment sets all relevant thread
pools, including Numba, to one thread per MPI rank.

## Communication and memory definitions

All decompositions now exchange only owned face interiors. Edges/corners are not
needed for this stencil. This makes receive regions disjoint; the old 2D code
used full halo-padded faces whose receive regions overlapped at corners/edges.
The x-split versus z-split layout distinction remains intact.

For a cubic interior grid and process grid `(Px, Py, Pz)`:

```
internal_interface_area = ((Px-1) + (Py-1) + (Pz-1)) * N_int**2
comm_points_per_iter = 2 * internal_interface_area
comm_bytes_per_iter = 8 * comm_points_per_iter
```

This volume counts **halo double values sent globally**, in both directions. It
does not include convergence-collective traffic, MPI headers, protocol overhead
or duplicate receive accounting. One rank has zero interfaces and zero halo
volume. Both 1D entry points now handle that case without addressing rank one.
Empty subdomains are rejected explicitly; uneven nonempty partitions work.

`single_grid_kb` and `total_mem_kb` preserve the template's one-global-grid and
four-global-grid estimates. `allocated_solver_mem_kb` instead sums the actual
four halo-padded solver arrays across all ranks; local maximum/minimum are also
recorded. These are decimal KB (`1000 bytes`), not KiB, and exclude temporaries,
MPI buffers and interpreter/JIT memory. `max_mem_mb`, when available, is LSF's
**job peak observed so far**, queried after timing. In a comparison job running
several solvers sequentially, this is a cumulative job statistic, not an
isolated solver peak. Unavailable LSF memory is JSON null / an empty CSV field. `numba_threads=0` means the Numba kernel is not used.

## Run directly

Load one compatible Python/NumPy/mpi4py/Open MPI environment; add Numba to that
same environment for the JIT variant. The target cluster's installed MPI should
be used rather than installing an unrelated second MPI runtime.

```bash
cd poisson_unified
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1

mpirun -np 4 python3 par1D.py 31 10 -1
mpirun -np 4 python3 poisson_solver_par_sheet.py 31 10 -1
mpirun -np 4 python3 par2D.py --n-int 31 --maxiter 10 --tolerance -1
mpirun -np 4 python3 par2D_numba.py --n-int 31 --maxiter 10 --tolerance -1
mpirun -np 4 python3 par_imp_square.py --n-int 31 --maxiter 10 --tolerance -1

mpirun -np 4 python3 Timing_Template.py 31 10 -1 \
    --csv Results/manual.csv --json Results/manual.json
```

Only rank zero writes output. CSV contains a header and full-precision values;
JSON contains the same fields. There is no `grep`/`awk` parsing of rounded output.
`--quiet` still prints just the true error. `--solution-npz` gathers a global
solution after timing; use it only on small validation problems.

## LSF batch jobs

All 17 original `.sh` names are retained, converted to Bash and routed through
`benchmark_common.sh`. The helpers remove hard-coded home directories, share
environment setup, validate array indices and allocations, explicitly bind one
rank per core, create unique output directories, and propagate MPI failures.

The small square sweep now includes **4 ranks**; the sheet large sweep now
includes **52 ranks**, completing their shared profiles. The old `seq.sh` called
`poisson_solver_timed.py`, which was **not supplied**. It now runs the common
NumPy solver at one rank as an explicit baseline; it does not claim to reproduce
an unavailable sequential implementation. The Numba one-rank baseline also
requests one CPU slot and follows the same 25-iteration strong baseline.

Configure `benchmark_environment.sh` once. Its default module strings are taken
from the supplied 3.12.11 batch scripts; their availability on your cluster has
not been checked here. An optional `BENCH_ENV_SETUP` shell file can load a common
module/virtual/Conda environment for **every** variant. The old Numba-only Conda
activation and the square-only Python 3.14 environment have been removed.

```bash
cd poisson_unified
export PROJECT_ROOT="$PWD"
# Optional, when the default modules do not provide the common environment:
# export BENCH_ENV_SETUP=/absolute/path/shared-environment.sh

# Preview the exact workload and launcher without allocating or running it:
BENCH_DRY_RUN=1 BENCH_INDEX=2 bash compare_small.sh

# Original-name jobs are still available:
bsub < par1D.sh
bsub < par2D.sh
bsub < scaling_par_square_small.sh

# Matched comparison jobs: all five distinct implementations per array element.
bsub < compare_base.sh
bsub < compare_small.sh
bsub < compare_medium.sh
bsub < compare_large.sh
bsub < compare_spread.sh
bsub < compare_weak.sh
bsub < compare_weak_3nodes.sh
```

Comparison scripts run variants sequentially within each array element, so they
share the allocated hosts and placement policy. They request longer wall limits
than individual jobs. Review queue limits and memory requests before submission;
no large-grid or scheduler run has been performed here.

Packed mapping is explicitly `--map-by slot --rank-by fill --bind-to core`.
Spread mapping preserves the original **two nodes / four CPU packages** design:
`--map-by ppr:(P/4):package --bind-to core`, on a 48-slot allocation. This assumes
two packages per node and 24 allocated slots per node, as the supplied spread
jobs did. Adapt the common mapping if the target topology differs. Do not mix
packed and spread rows when attributing differences solely to decomposition.

Useful controls, applied uniformly by the common runner:

| Variable | Meaning |
| --- | --- |
| `PROJECT_ROOT` | Delivered benchmark directory on a shared filesystem. |
| `BENCH_ENV_SETUP` | Optional common environment setup shell file. |
| `BENCH_SKIP_MODULES=1` | Use an already prepared environment. |
| `PYTHON_BIN`, `MPIEXEC` | Python executable and MPI launcher executable. |
| `BENCH_IMPLEMENTATIONS` | Space-separated subset, e.g. `par1D sheet square`. |
| `BENCH_REPEATS` | Repeat every selected experiment; default 1. |
| `BENCH_INDEX` | One-based array index for manual/dry runs; LSF index takes precedence. |
| `BENCH_N_INT`, `BENCH_ITERATIONS` | Explicit smoke-test overrides; use the same overrides for compared jobs. |
| `BENCH_DRY_RUN=1` | Print workload and command without loading modules or running MPI. |
| `RESULTS_DIR` | Result root; defaults to `PROJECT_ROOT/Results`. |
| `MPI_EXTRA_ARGS` | Additional whitespace-separated launcher arguments; no shell evaluation or rank/mapping override. |

Example small smoke workload using the actual batch pipeline:

```bash
BENCH_SKIP_MODULES=1 BENCH_N_INT=17 BENCH_ITERATIONS=5 bash compare_small.sh
```

Each invocation creates a distinct directory containing `result.csv`,
`result.json` and `run.log`, under:

```
Results/<strong-or-weak>/<packed-or-spread>/<implementation>/
  job<ID>_idx<I>_p<P>_n<N>_it<IT>_r<R>_<unique>/
```

LSF stdout/stderr use flat filenames in the submission directory, avoiding
scheduler failures from missing log directories before the script starts.

## Result schema and aggregation

`benchmark_reporting.CSV_FIELDS` is the authoritative column order. It includes
implementation, experiment, profile, placement, rank count, grid dimensions,
requested/actual iterations, error tolerance, process grid, halo volume, global
max/min timings, both sets of performance rates, memory estimates, Python/library
versions, host names, mapping/binding, job/array/repeat identifiers and optional
LSF memory. Treat the new schema as a versioned replacement; old positional CSV
columns and old `grep` labels are not compatible.

```bash
python3 merge_results.py Results --output all_results.csv
```

For comparisons, match experiment, `n_int`, `cores`, requested iterations,
tolerance, placement and software environment. Do not silently combine different
profiles, overrides, resource topologies or repetitions. The merger preserves
metadata and does not average or deduplicate observations.

## Validation and remaining cluster checks

`python3 -m pytest -q` runs local regression tests. Numerical tests execute the
actual solver loop with a **test-only in-process MPI simulator**, and compare
assembled solutions with an independent global NumPy Jacobi reference. The real
Numba kernel is compiled/executed in those tests. The simulator tests collective
ordering and datatype face selection, but **does not validate a real MPI
transport, MPI progress behavior, process binding, network performance or LSF**.
It is never imported by production entry points.

The local tests cover 1, 2, 3, 4 and 8 simulated ranks; all entry points; uneven
splits; one-cell local extents; fixed iteration and tolerance stopping; boundary
values; one-rank halos; error norms; timing formulas; CSV/JSON round trips; every
batch-array workload; invalid indices; shell syntax and complete comparison
coverage. See `validation/VALIDATION.md` for the recorded execution status.

A separate real-MPI regression runner is included for the cluster:

```bash
# Run INSIDE an allocation that provides at least eight slots.
python3 validate_mpi.py --ranks 1,2,4,8 --n-int 11 --iterations 7

# Positive-tolerance stopping; a four-slot allocation is sufficient.
python3 validate_mpi.py --ranks 1,2,4 --n-int 9 --iterations 500 \
    --tolerance 1e-5 --output-dir validation/real_mpi_convergence
```

The runner launches each entry point as separate MPI processes, gathers small
solutions after timing and checks them against an independent serial reference.
It fails rather than substitutes a simulated result when MPI is unavailable.
Real MPI/LSF runs and full `N_int=1000` / weak-scaling workloads are **not claimed
as validated** in this delivery.

## Implementation references

The project files are the basis for the numerical problem, decomposition
choices, experiment schedules and reporting format. External documentation was
used only to check MPI installation/launcher behavior:

- MPI for Python installation documentation:
  `https://mpi4py.readthedocs.io/en/stable/install.html`
- Open MPI 5 launcher documentation:
  `https://docs.open-mpi.org/en/v5.0.x/man-openmpi/man1/mpirun.1.html`
