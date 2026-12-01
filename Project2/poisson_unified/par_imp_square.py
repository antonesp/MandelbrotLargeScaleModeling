"""3D Cartesian decomposition, preserving the original function entry point."""
from mpi4py import MPI
from benchmark_solver import main, solve
from benchmark_reporting import enrich_record, format_summary


def run_Poisson_square(N_int, max_it=1_000_000, max_err=1e-6, report=False):
    """Backward-compatible API: return the global final true error."""
    result = solve('square', N_int, max_it, max_err)
    if report and MPI.COMM_WORLD.Get_rank() == 0:
        print(format_summary(enrich_record(result.metrics)))
    return result.metrics['true_error']


def run(n_int=50, max_it=1_000_000, max_err=1e-14, **kwargs):
    return solve('square', n_int, max_it, max_err, **kwargs)


if __name__ == '__main__':
    raise SystemExit(main('square'))
