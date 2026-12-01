from concurrent.futures import ThreadPoolExecutor
import importlib
import math
import numpy as np
import pytest
from benchmark_solver import solve, process_grid, argument_parser
from benchmark_reporting import TIME_NAMES
from fake_mpi import Comm, Group
from reference import reference
from more_help_funcs import halo_specs, split_dimension, optimal_decomposition

IMPLEMENTATIONS = ['par1D', 'sheet', 'par2D', 'par2D_numba', 'square', 'template']


def simulate(implementation, ranks, n, iterations, tolerance=-1.):
    # Compile a real Numba kernel once before exercising concurrent test threads.
    if implementation == 'par2D_numba':
        from numba_kernel import warm_up
        warm_up()
    group = Group(ranks)
    def worker(rank):
        return solve(implementation, n, iterations, tolerance, gather_solution=True,
                     world=Comm(group, rank))
    with ThreadPoolExecutor(max_workers=ranks) as pool:
        results = list(pool.map(worker, range(ranks)))
    return results


@pytest.mark.parametrize('implementation', IMPLEMENTATIONS)
@pytest.mark.parametrize('ranks,n,iterations', [(1,5,1), (2,7,5), (3,10,7), (4,9,6), (8,11,7)])
def test_actual_solver_loop_matches_global_reference(implementation, ranks, n, iterations):
    results = simulate(implementation, ranks, n, iterations)
    ref, it, steady, true = reference(n, iterations)
    np.testing.assert_allclose(results[0].solution, ref, rtol=2e-13, atol=2e-14)
    r = results[0].metrics
    assert r['iterations'] == it == iterations
    assert r['steady_error'] == pytest.approx(steady, rel=2e-13, abs=2e-14)
    assert r['true_error'] == pytest.approx(true, rel=2e-13, abs=2e-14)
    dims = (r['proc_x'], r['proc_y'], r['proc_z'])
    assert math.prod(dims) == ranks
    assert r['internal_interface_area'] == sum(p-1 for p in dims)*n*n
    assert r['comm_points_per_iter'] == 2*r['internal_interface_area']
    assert r['total_updates'] == n**3*iterations
    for name in TIME_NAMES:
        assert 0 <= r[name+'_min'] <= r[name+'_max']
    assert r['compute_time_max'] <= r['loop_time_max']
    assert r['comm_time_max'] <= r['loop_time_max']
    assert all(result.metrics == r for result in results)


@pytest.mark.parametrize('implementation', IMPLEMENTATIONS)
def test_convergence_and_final_owned_cells(implementation):
    results = simulate(implementation, 4, 9, 500, 1e-5)
    ref, it, steady, true = reference(9, 500, 1e-5)
    assert results[0].metrics['iterations'] == it < 500
    np.testing.assert_allclose(results[0].solution, ref, rtol=3e-13, atol=2e-14)
    assert results[0].metrics['true_error'] == pytest.approx(true, rel=3e-13, abs=2e-14)
    assert results[0].metrics['steady_error'] == pytest.approx(steady, rel=3e-11, abs=2e-14)


@pytest.mark.parametrize('implementation', IMPLEMENTATIONS)
def test_one_cell_local_domains(implementation):
    # In 1D this makes each rank own one plane; in 2D/3D it also checks small extents.
    results = simulate(implementation, 4, 4, 3)
    ref, _, _, _ = reference(4, 3)
    np.testing.assert_allclose(results[0].solution, ref, atol=2e-14)


@pytest.mark.parametrize('implementation', IMPLEMENTATIONS)
def test_smallest_global_grid(implementation):
    result = simulate(implementation, 1, 1, 3)[0]
    assert result.metrics['comm_points_per_iter'] == 0
    assert np.isfinite(result.metrics['true_error'])


def test_reject_empty_subdomains_and_bad_input():
    with pytest.raises(ValueError, match='empty subdomains'):
        simulate('par1D', 4, 3, 2)
    for n, it, tol in [(0,1,-1.), (3,0,-1.), (3,1,float('nan')), (3,1,float('inf'))]:
        with pytest.raises(ValueError):
            solve('par2D', n, it, tol)


def test_splitting_and_no_overlapping_receive_faces():
    for n in range(1,20):
        for p in range(1,n+1):
            chunks = [split_dimension(n,p,c) for c in range(p)]
            owned = [j for s,k in chunks for j in range(s,s+k)]
            assert owned == list(range(n))
            assert max(k for _,k in chunks)-min(k for _,k in chunks) <= 1
    counts=(2,3,4)
    specs = halo_specs(counts, [(1,2),(3,4),(5,6)], -2)
    occupied = np.zeros(tuple(n+2 for n in counts), dtype=int)
    for _, _, sub, _, start in specs:
        target = tuple(slice(s,s+n) for s,n in zip(start,sub))
        occupied[target] += 1
    assert occupied.max() == 1


def test_public_api_and_cli_aliases():
    for name in ['par1D','poisson_solver_par_sheet','par2D','par2D_numba','Timing_Template','par_imp_square']:
        module = importlib.import_module(name)
        result = module.run(5,2,-1.)
        assert result.metrics['iterations'] == 2
    from par_imp_square import run_Poisson_square
    assert math.isfinite(run_Poisson_square(5,2,-1.))
    args = argument_parser().parse_args(['--n-int','5','--maxiter','2','--tolerence','-1'])
    assert (args.n_int,args.maxiter,args.tolerance) == (5,2,-1.)
    args = argument_parser().parse_args(['5','2','-1'])
    assert (args.n_pos,args.it_pos,args.tol_pos) == (5,2,-1.)


def test_optimal_decomposition_and_legacy_alias():
    from more_help_funcs import send_receive, send_recive
    assert send_recive is send_receive
    dims, area = optimal_decomposition(8,(10,10,10))
    assert dims == (2,2,2) and area == 300
    with pytest.raises(ValueError):
        split_dimension(2,3,0)
