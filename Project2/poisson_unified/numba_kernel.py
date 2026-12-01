"""The original 2D JIT stencil, with warm-up outside the measured solve.

Batch jobs set NUMBA_NUM_THREADS=1, so a rank means one CPU core for every
implementation. parallel=True is retained; no fast-math is enabled.
"""
import numpy as np
from numba import njit


@njit(parallel=True, cache=True)
def jit_stencil(phi, F, DX):
    phi_new = (
        phi[:-2, 1:-1, 1:-1] + phi[2:, 1:-1, 1:-1]
        + phi[1:-1, :-2, 1:-1] + phi[1:-1, 2:, 1:-1]
        + phi[1:-1, 1:-1, :-2] + phi[1:-1, 1:-1, 2:]
        + DX**2 * F[1:-1, 1:-1, 1:-1]
    ) / 6
    err = np.max(np.abs(phi_new - phi[1:-1, 1:-1, 1:-1]))
    return phi_new, err


def warm_up():
    """Compile the float64 C-array specialization without changing the solve."""
    a = np.zeros((4, 4, 4), dtype=np.float64)
    jit_stencil(a, a, 1.0)
