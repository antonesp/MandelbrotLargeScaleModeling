# Validation record

## Passed locally

**110 distinct regression tests passed**: 56 numerical/reporting tests and 54
batch/configuration tests. The suites were executed in smaller groups because
aggregate runs exceeded the tool execution window; the successful group outputs
are included. There are no claimed MPI or scheduler benchmark measurements.

- All **21 Python files** compile successfully.
- All **26 shell files** pass `bash -n`.
- All **24 batch wrappers**, including the **17 original names**, were checked.
- Every one of their **153 array elements** was dry-run, covering **325 solver
  launch plans** with consistent grid sizes, iteration counts and tolerances.
- Numerical checks exercise all five distinct implementations plus the template,
  at **1, 2, 3, 4 and 8 simulated ranks**, including uneven partitions.
- Independent-reference comparisons cover full assembled solutions, steady and
  true errors, fixed-work stopping, tolerance stopping, one-cell local extents,
  one-rank communication and interface volumes.
- The 30 recorded fixed-work full-grid comparisons have a largest absolute
  solution difference of **2.220446049250313e-16**. See
  `numerical_comparison.json` for each case.
- Reporting checks cover global max/min rate formulas, both denominator choices,
  full-precision CSV/JSON round trips, column order and expected display labels.
- Batch checks cover invalid indices, mapping-override rejection, common
  single-thread settings, relative-root handling and complete comparison coverage.

## Important scope limitation

Numerical tests used the **actual NumPy and Numba kernels and actual shared
solver loop**, with a **test-only in-process MPI simulator**. This verifies
numerical equivalence and planned communication routing, but does not validate
real MPI derived-datatype handling, network transport, progress behavior,
process placement or performance. The simulator is not used by production code.

**Real MPI execution: not performed. LSF submission: not performed.
Large-grid scaling measurements: not performed.** No MPI launcher or MPI runtime
was available in the execution environment. `mpi_availability.txt` records the
real-MPI validation runner's explicit failure to start in that environment.
`validate_mpi.py` is supplied for separate-process checks on the target cluster.
The default cluster module names and scheduler resource limits still need to be
confirmed on that cluster.

## Local environment

Python 3.13.5; NumPy 2.3.5; Numba 0.65.1;
pytest 9.0.2. This local validation environment is not claimed to be
the target cluster's Python 3.12.11 module environment.

## Evidence files

`numerical_output.txt` records all 56 numerical/reporting passes.
`jobs_group1.txt` through `jobs_group6.txt` record 51 original batch checks.
`jobs_additional.txt` records three additional checks plus a repeated shell-syntax
check. `collected_tests.txt` lists the 110 distinct tests.
`status.json` provides machine-readable status. `original_manifest.json` records
the 25 input filenames and hashes. `job_manifest.json` records each job's
implementation list, profile, placement and resource directives.
