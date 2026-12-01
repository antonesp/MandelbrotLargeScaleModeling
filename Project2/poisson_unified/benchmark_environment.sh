#!/usr/bin/env bash
# ONE runtime environment for every implementation, including Numba.
# Customize this file once, or provide BENCH_ENV_SETUP=/absolute/path/setup.sh.
# A custom setup must provide a mutually compatible Python, NumPy, mpi4py,
# Open MPI and Numba. No solver silently activates a separate Conda environment.
benchmark_environment() {
    if [[ -n "${BENCH_ENV_SETUP:-}" ]]; then
        [[ -r "$BENCH_ENV_SETUP" ]] || { echo "Missing BENCH_ENV_SETUP: $BENCH_ENV_SETUP" >&2; return 2; }
        source "$BENCH_ENV_SETUP"
    elif [[ "${BENCH_SKIP_MODULES:-0}" != 1 ]] && type module >/dev/null 2>&1; then
        module load "${BENCH_NUMPY_MODULE:-matplotlib/3.10.6-numpy-2.3.1-python-3.12.11}"
        module load "${BENCH_MPI_MODULE:-mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8}"
    fi
    # One rank = one core; do not inherit hidden BLAS/JIT thread pools.
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
}
