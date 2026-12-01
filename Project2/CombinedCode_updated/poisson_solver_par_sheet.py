import sys
import numpy as np
from poisson_helper import force_term, true_sol, stencil_update_better
from mpi4py import MPI
import matplotlib.pyplot as plt
import time

t1 = time.time()

comm = MPI.COMM_WORLD.Clone()

size = comm.Get_size()
rank = comm.Get_rank()

argv = sys.argv[1:]
N_int = 50
max_it = 1_000_000
max_err = 1e-14
if argv:
    N_int = int(argv.pop(0))    
if argv:
    max_it = int(argv.pop(0))    
if argv:
    max_err = float(argv.pop(0))   

N_bound = 2
N_tot = N_int + N_bound

upper = 1
lower = -1
DX = (upper - lower) / (N_tot - 1)

DOMAIN = np.linspace(-1, 1, num=N_tot, endpoint=True)

N_intz = N_int // size + (1 if rank < (N_int % size) else 0)

Nx, Ny, Nz = N_intz + N_bound, N_tot, N_tot

x_lwr = rank * (N_int // size) + min(rank, N_int % size)
x_upp = min(x_lwr + N_intz, N_int) + N_bound

domain_x = DOMAIN[x_lwr:x_upp]
domain_y = DOMAIN
domain_z = DOMAIN

X, Y, Z = np.meshgrid(domain_x, domain_y, domain_z, indexing='ij', sparse=True)

F = force_term(X, Y, Z)
phi = np.zeros(shape=(N_intz+N_bound, N_tot, N_tot))

def send_face(face_idx):
    face = MPI.DOUBLE.Create_subarray(
        sizes=(Nx, Ny, Nz),
        subsizes=(1, Ny, Nz),
        starts=(face_idx, 0, 0)
    )
    face.Commit()
    return face

msg_size = np.array([Ny * Nz], dtype=np.int64)

if rank == 0:
    msg_send_back = send_face(Nx-2)
    msg_recv_back = send_face(Nx-1)
elif rank == size-1:
    msg_send_front = send_face(1)
    msg_recv_front = send_face(0)
else:
    msg_send_front = send_face(1)
    msg_recv_front = send_face(0)
    msg_send_back = send_face(Nx-2)
    msg_recv_back = send_face(Nx-1)
    msg_size *= 2

global_msg_size = np.zeros(shape=(1,), dtype=np.int64)
comm.Allreduce(sendbuf=msg_size, recvbuf=global_msg_size, op=MPI.SUM)
internal_interface_area = global_msg_size[0] // 2

local_error = np.array([np.inf], dtype=np.float64)
global_error = np.array([np.inf], dtype=np.float64)
it = 0
phi_prev = phi.copy()
diff = np.empty_like(phi)
band_time = 0
comm_time = 0

t2 = time.time()
while (it < max_it) and (global_error[0] > max_err):
    t1_band = time.time()
    stencil_update_better(phi_prev,phi[1:-1, 1:-1, 1:-1], F, DX)
    np.subtract(phi, phi_prev, out=diff)
    np.abs(diff, out=diff)
    local_error[0] = np.max(diff)
    t2_band = time.time()
    band_time += t2_band - t1_band
    reqs = []

    t1_comm = time.time()
    if rank == 0:
        reqs.append(comm.Isend([phi, 1, msg_send_back], dest=rank+1))
        reqs.append(comm.Irecv([phi, 1, msg_recv_back], source=rank+1))
    elif rank == size-1:
        reqs.append(comm.Isend([phi, 1, msg_send_front], dest=rank-1))
        reqs.append(comm.Irecv([phi, 1, msg_recv_front], source=rank-1))
    else:
        reqs.append(comm.Isend([phi, 1, msg_send_back], dest=rank+1))
        reqs.append(comm.Irecv([phi, 1, msg_recv_back], source=rank+1))
        reqs.append(comm.Isend([phi, 1, msg_send_front], dest=rank-1))
        reqs.append(comm.Irecv([phi, 1, msg_recv_front], source=rank-1))

    MPI.Request.Waitall(reqs)
    t2_comm = time.time()
    comm_time += t2_comm - t1_comm

    t3_comm = time.time()
    comm.Allreduce(sendbuf=local_error, recvbuf=global_error, op=MPI.MAX)
    comm_time += time.time() - t3_comm

    it += 1
    phi, phi_prev = phi_prev, phi
t3 = time.time()

del F, phi

global_true_error = np.array([np.inf], dtype=np.float64)
np.subtract(phi_prev, true_sol(X, Y, Z), out=diff)
np.abs(diff, out=diff)
local_true_error = np.max(diff)

t4_comm = time.time()
comm.Allreduce(sendbuf=local_true_error, recvbuf=global_true_error, op=MPI.MAX)
comm_time += time.time() - t4_comm

t5 = time.time()
# Local timing durations for this rank
overhead_local = t2 - t1
loop_local = t3 - t2
total_local = t5 - t1

# Pack local timings into a single array for vectorized Allreduce (MAX and MIN across all ranks)
local_times = np.array(
    [total_local, overhead_local, loop_local, band_time, comm_time],
    dtype=np.float64,
)
max_times = np.zeros_like(local_times)
min_times = np.zeros_like(local_times)

comm.Allreduce(sendbuf=local_times, recvbuf=max_times, op=MPI.MAX)
comm.Allreduce(sendbuf=local_times, recvbuf=min_times, op=MPI.MIN)

if rank == 0:
    # Unpack global MAX times (bottleneck across all ranks)
    total_time_max, overhead_max, loop_time_max, compute_time_max, comm_time_max = max_times
    # Unpack global MIN times (fastest rank)
    total_time_min, overhead_min, loop_time_min, compute_time_min, comm_time_min = min_times

    # Percentage breakdowns (using global MAX denominators consistently)
    overhead_pct = 100.0 * overhead_max / total_time_max
    loop_pct = 100.0 * loop_time_max / total_time_max
    compute_pct = 100.0 * compute_time_max / loop_time_max
    comm_pct = 100.0 * comm_time_max / loop_time_max

    # Work totals
    total_updates = (N_int ** 3) * it
    iter_per_sec = it / loop_time_max

    # 1. End-to-End Performance (Denominator = loop_time_max, includes MPI comm)
    e2e_Mlup = total_updates / (loop_time_max * 1e6)
    e2e_MBs = e2e_Mlup * 240.0
    e2e_MFlops = (total_updates * 9.0) / (loop_time_max * 1e6)

    # 2. Pure Compute Performance (Denominator = compute_time_max, excludes MPI comm)
    comp_Mlup = total_updates / (compute_time_max * 1e6)
    comp_MBs = comp_Mlup * 240.0
    comp_MFlops = (total_updates * 9.0) / (compute_time_max * 1e6)

    # Memory footprint (single 3D double array vs. all 4 solver arrays: phi, phi_prev, diff, F)
    single_grid_kb = (N_tot ** 3 * 8) / 1e3
    total_mem_kb = single_grid_kb * 4

    print(
        f"\n{' Simulation Summary ':=^76}\n"
        f"Problem & Decomposition ({size} ranks: {size}x1x1)\n"
        f"  {'Interior grid:':<28} {N_int}^3 ({N_int**3:,} points)\n"
        f"  {'Internal interface area:':<28} {internal_interface_area:>10,d} points\n"
        f"  {'Communication volume/iter:':<28} {global_msg_size[0]:>10,d} doubles "
        f"({global_msg_size[0] * 8 / 1e3:,.1f} KB)\n"
        f"\n"
        f"Timing (Global Max / Min across {size} ranks)\n"
        f"  {'Phase':<28} {'Max Time':>12} {'Min Time':>12} {'Share':>18}\n"
        f"  {'-' * 72}\n"
        f"  {'Total wall time:':<28} {total_time_max:>10.5f} s {total_time_min:>10.5f} s {'100.00%':>18}\n"
        f"  {'Setup / overhead time:':<28} {overhead_max:>10.5f} s {overhead_min:>10.5f} s {f'{overhead_pct:6.2f}% of total':>18}\n"
        f"  {'Solver loop wall time:':<28} {loop_time_max:>10.5f} s {loop_time_min:>10.5f} s {f'{loop_pct:6.2f}% of total':>18}\n"
        f"  {'  ├─ Compute (stencil+diff):':<28} {compute_time_max:>10.5f} s {compute_time_min:>10.5f} s {f'{compute_pct:6.2f}% of loop':>18}\n"
        f"  {'  └─ Communication (MPI):':<28} {comm_time_max:>10.5f} s {comm_time_min:>10.5f} s {f'{comm_pct:6.2f}% of loop':>18}\n"
        f"  {'Iteration rate (at max):':<28} {iter_per_sec:>10,.2f} it/s\n"
        f"\n"
        f"Convergence (it = {it:,})\n"
        f"  {'Steady-state error:':<28} {global_error[0]:>10.3e}\n"
        f"  {'True final error:':<28} {global_true_error[0]:>10.3e}\n"
        f"\n"
        f"Performance (1 Grid: {single_grid_kb:,.1f} KB | Total 4 Arrays: {total_mem_kb:,.1f} KB)\n"
        f"  {'Metric':<28} {'End-to-End (w/ MPI)':>20} {'Compute-Only':>20}\n"
        f"  {'-' * 72}\n"
        f"  {'Throughput (MLUP/s):':<28} {e2e_Mlup:>20.2f} {comp_Mlup:>20.2f}\n"
        f"  {'Memory bandwidth (MB/s):':<28} {e2e_MBs:>20.2f} {comp_MBs:>20.2f}\n"
        f"  {'Compute rate (MFLOP/s):':<28} {e2e_MFlops:>20.2f} {comp_MFlops:>20.2f}\n"
        f"{'=' * 76}\n"
    )
