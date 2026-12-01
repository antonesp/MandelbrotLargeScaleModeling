"""2D x/y decomposition using the JIT stencil and common timing harness.

The shared harness owns setup, iteration timing, errors and output formatting.
Supports both N_INT MAX_IT MAX_ERR and --n-int/--maxiter/--tolerance.
"""
from benchmark_solver import main, solve


def run(n_int=50, max_it=1_000_000, max_err=1e-14, **kwargs):
    return solve('par2D_numba', n_int, max_it, max_err, **kwargs)


if __name__ == '__main__':
    raise SystemExit(main('par2D_numba'))
