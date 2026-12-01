"""Common Jacobi experiment harness; decomposition and compute kernel vary.

This is the only timed loop. All entry points therefore share phase boundaries,
error definitions, communication protocol, iteration limits and reporting.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter
from typing import Any
import numpy as np
from mpi4py import MPI
from poisson_helper import force_term, true_sol, stencil_update_better
from more_help_funcs import split_dimension, halo_specs, send_receive
from benchmark_reporting import build_record, enrich_record, format_summary, write_outputs

INTERIOR = (slice(1, -1),) * 3
STRATEGIES = {
    'par1D': ('1D-z', 'numpy'),
    'sheet': ('1D-x', 'numpy'),
    'par2D': ('2D-xy', 'numpy'),
    'par2D_numba': ('2D-xy', 'numba'),
    'square': ('3D-xyz', 'numpy'),
    'template': ('2D-xy', 'numpy'),
}


@dataclass
class SolverResult:
    metrics: dict[str, Any]
    # Full GLOBAL solution is collected only when explicitly requested, after timing.
    solution: np.ndarray | None = None


def process_grid(implementation: str, ranks: int) -> tuple[int, int, int]:
    if implementation not in STRATEGIES:
        raise ValueError(f'Unknown implementation: {implementation}')
    decomposition = STRATEGIES[implementation][0]
    if decomposition == '1D-z':
        return (1, 1, ranks)
    if decomposition == '1D-x':
        return (ranks, 1, 1)
    if decomposition == '2D-xy':
        px, py = MPI.Compute_dims(ranks, 2)
        return (px, py, 1)
    return tuple(MPI.Compute_dims(ranks, 3))


def make_halos(cart, local_shape):
    """Only face interiors, no overlapping receives or unused halo corners."""
    neighbors = [cart.Shift(axis, 1) for axis in range(3)]
    specs = halo_specs(local_shape, neighbors, MPI.PROC_NULL)
    shape = tuple(n + 2 for n in local_shape)
    halos = []
    local_comm_points = 0
    try:
        for neighbor, tag, subsizes, send_start, recv_start in specs:
            send_t = MPI.DOUBLE.Create_subarray(shape, subsizes, send_start, order=MPI.ORDER_C)
            send_t.Commit()
            try:
                recv_t = MPI.DOUBLE.Create_subarray(shape, subsizes, recv_start, order=MPI.ORDER_C)
                recv_t.Commit()
            except BaseException:
                send_t.Free()
                raise
            halos.append((neighbor, tag, send_t, recv_t))
            local_comm_points += math.prod(subsizes)
    except BaseException:
        for _, _, send_t, recv_t in halos:
            send_t.Free()
            recv_t.Free()
        raise
    return halos, local_comm_points


def solve(implementation: str, n_int: int = 50, max_it: int = 1_000_000,
          max_err: float = 1e-14, *, experiment: str = 'manual',
          gather_solution: bool = False, world=None) -> SolverResult:
    """Solve collectively. Negative tolerance forces exactly max_it iterations.

    Setup includes Numba warm-up and the one pre-loop synchronization. The
    solver-loop MPI counter excludes final validation and timing reductions.
    Final errors use ONLY owned cells, never stale ghost values.
    """
    if n_int < 1 or max_it < 1 or not math.isfinite(max_err):
        raise ValueError('n_int and max_it must be positive; tolerance must be finite')
    if implementation not in STRATEGIES:
        raise ValueError(f'Unknown implementation: {implementation}')
    world = MPI.COMM_WORLD if world is None else world
    # Initial synchronization, interpreter imports and CLI parsing are not timed.
    world.Barrier()
    t1 = perf_counter()
    comm = world.Dup()
    cart = None
    halos = []
    try:
        size = comm.Get_size()
        dims = process_grid(implementation, size)
        if any(p > n_int for p in dims):
            raise ValueError(f'Process grid {dims} would create empty subdomains for n_int={n_int}')
        cart = comm.Create_cart(dims, periods=(False, False, False), reorder=False)
        rank = cart.Get_rank()
        coords = cart.Get_coords(rank)
        chunks = [split_dimension(n_int, p, c) for p, c in zip(dims, coords)]
        starts = tuple(s for s, _ in chunks)
        counts = tuple(n for _, n in chunks)
        domain = np.linspace(-1.0, 1.0, n_int + 2)
        local_domains = [domain[s:s + n + 2] for s, n in chunks]
        X, Y, Z = np.meshgrid(*local_domains, indexing='ij', sparse=True)
        dx = 2.0 / (n_int + 1)
        F = np.asarray(force_term(X, Y, Z), dtype=np.float64, order='C')
        shape = tuple(n + 2 for n in counts)
        old = np.zeros(shape, dtype=np.float64, order='C')
        new = old.copy()
        diff = np.empty_like(old)
        diff.fill(0.0)
        halos, local_points = make_halos(cart, counts)
        global_points = int(cart.allreduce(local_points, op=MPI.SUM))
        local_bytes = F.nbytes + old.nbytes + new.nbytes + diff.nbytes
        allocated_bytes = cart.allreduce(local_bytes, op=MPI.SUM)
        max_bytes = cart.allreduce(local_bytes, op=MPI.MAX)
        min_bytes = cart.allreduce(local_bytes, op=MPI.MIN)
        hosts = ','.join(sorted(set(cart.allgather(MPI.Get_processor_name()))))
        decomposition, kernel = STRATEGIES[implementation]
        numba_threads = 0
        jit_update = None
        if kernel == 'numba':
            from numba import get_num_threads
            from numba_kernel import jit_stencil, warm_up
            # Compilation/initialization happens in setup, not iteration one.
            warm_up()
            jit_update = jit_stencil
            numba_threads = get_num_threads()
        local_error = np.zeros(1, dtype=np.float64)
        global_error = np.array([np.inf], dtype=np.float64)
        compute_time = 0.0
        comm_time = 0.0
        iterations = 0
        # All participants start from a ready-to-run state; waiting is setup.
        cart.Barrier()
        t2 = perf_counter()
        while iterations < max_it and (max_err < 0 or global_error[0] > max_err):
            tick = perf_counter()
            send_receive(old, halos, cart)
            comm_time += perf_counter() - tick

            tick = perf_counter()
            if jit_update is None:
                stencil_update_better(old, new[INTERIOR], F, dx)
                np.subtract(new[INTERIOR], old[INTERIOR], out=diff[INTERIOR])
                np.abs(diff[INTERIOR], out=diff[INTERIOR])
                local_error[0] = np.max(diff[INTERIOR])
            else:
                new[INTERIOR], local_error[0] = jit_update(old, F, dx)
            # Propagate nonfinite local results collectively, not just on one rank.
            if not np.isfinite(local_error[0]):
                local_error[0] = np.inf
            compute_time += perf_counter() - tick

            tick = perf_counter()
            cart.Allreduce(local_error, global_error, op=MPI.MAX)
            comm_time += perf_counter() - tick
            if not np.isfinite(global_error[0]):
                raise FloatingPointError('Non-finite Jacobi update detected')
            iterations += 1
            old, new = new, old
        t3 = perf_counter()

        # Validation is part of total wall time but NOT loop MPI or compute time.
        del F, new
        np.subtract(old[INTERIOR], true_sol(X[1:-1, :, :], Y[:, 1:-1, :], Z[:, :, 1:-1]),
                    out=diff[INTERIOR])
        np.abs(diff[INTERIOR], out=diff[INTERIOR])
        local_error[0] = np.max(diff[INTERIOR])
        true_error = np.empty(1, dtype=np.float64)
        cart.Allreduce(local_error, true_error, op=MPI.MAX)
        t5 = perf_counter()
        local_times = np.array([t5-t1, t2-t1, t3-t2, compute_time, comm_time, t5-t3])
        max_times = np.empty_like(local_times)
        min_times = np.empty_like(local_times)
        cart.Allreduce(local_times, max_times, op=MPI.MAX)
        cart.Allreduce(local_times, min_times, op=MPI.MIN)
        metadata = {
            'implementation': implementation, 'decomposition': decomposition, 'kernel': kernel,
            'experiment': experiment, 'cores': size, 'n_int': n_int,
            'requested_iterations': max_it, 'tolerance': max_err,
            'proc_x': dims[0], 'proc_y': dims[1], 'proc_z': dims[2],
            'internal_interface_area': global_points // 2, 'comm_points_per_iter': global_points,
            'allocated_solver_mem_kb': allocated_bytes/1e3,
            'local_solver_mem_kb_max': max_bytes/1e3, 'local_solver_mem_kb_min': min_bytes/1e3,
            'numba_threads': numba_threads, 'hosts': hosts,
            'mpi_library_version': MPI.Get_library_version().strip(),
        }
        metrics = build_record(metadata, max_times, min_times, iterations,
                               float(global_error[0]), float(true_error[0]))
        solution = None
        if gather_solution:
            parts = cart.gather((starts, old[INTERIOR].copy()), root=0)
            if rank == 0:
                solution = np.zeros((n_int + 2,)*3, dtype=np.float64)
                for offsets, values in parts:
                    dest = tuple(slice(s+1, s+1+n) for s, n in zip(offsets, values.shape))
                    solution[dest] = values
        return SolverResult(metrics, solution)
    finally:
        for _, _, send_t, recv_t in halos:
            send_t.Free()
            recv_t.Free()
        if cart is not None:
            cart.Free()
        comm.Free()


def argument_parser():
    parser = argparse.ArgumentParser(description='Uniform 3D Poisson/Jacobi benchmark')
    # Keep old positional invocations as well as the square solver's flag API.
    parser.add_argument('n_pos', nargs='?', type=int, help='Legacy positional interior size')
    parser.add_argument('it_pos', nargs='?', type=int, help='Legacy positional iteration limit')
    parser.add_argument('tol_pos', nargs='?', type=float, help='Legacy positional tolerance')
    parser.add_argument('--n-int', type=int, default=None)
    parser.add_argument('--maxiter', '--max-it', type=int, default=None)
    parser.add_argument('--tolerance', '--tolerence', '--max-err', type=float, default=None)
    parser.add_argument('--experiment', default='manual')
    parser.add_argument('--csv', type=Path, help='Write a header and one unrounded CSV row (rank zero)')
    parser.add_argument('--json', type=Path, help='Write the same fields as JSON (rank zero)')
    parser.add_argument('--solution-npz', type=Path,
                        help='Gather solution AFTER timing; intended only for small validation grids')
    parser.add_argument('--quiet', action='store_true', help='Print only the final true error')
    return parser


def main(implementation: str, argv=None) -> int:
    parser = argument_parser()
    args = parser.parse_args(argv)
    values = []
    for label, positional, flagged, default in (
        ('n-int', args.n_pos, args.n_int, 50),
        ('maxiter', args.it_pos, args.maxiter, 1_000_000),
        ('tolerance', args.tol_pos, args.tolerance, 1e-14),
    ):
        if positional is not None and flagged is not None:
            parser.error(f'Specify {label} either positionally or by flag, not both')
        values.append(flagged if flagged is not None else positional if positional is not None else default)
    n_int, max_it, max_err = values
    if n_int < 1 or max_it < 1 or not math.isfinite(max_err):
        parser.error('n-int and maxiter must be positive; tolerance must be finite')
    try:
        result = solve(implementation, n_int, max_it, max_err,
                       experiment=args.experiment, gather_solution=args.solution_npz is not None)
        if MPI.COMM_WORLD.Get_rank() == 0:
            record = enrich_record(result.metrics)
            if args.quiet:
                print(record['true_error'])
            else:
                print(format_summary(record))
            write_outputs(record, args.csv, args.json)
            if args.solution_npz:
                args.solution_npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(args.solution_npz, phi=result.solution)
    except Exception as exc:
        import sys
        print(f'[{implementation}, rank {MPI.COMM_WORLD.Get_rank()}] {exc}', file=sys.stderr, flush=True)
        if MPI.COMM_WORLD.Get_size() > 1:
            MPI.COMM_WORLD.Abort(1)
        return 1
    return 0
