import sys
import time
import numpy as np
from numba import jit, stencil, njit
from mpi4py import MPI
from poisson_helper import force_term, stencil_update, true_sol, stencil_update_better

# Since it loops through axis backward to step any row, we have to advance the z- and y-axis
def send_col(col_idx):
    col = MPI.DOUBLE.Create_subarray(
        sizes=(Nx, Ny, Nz),
        subsizes=(1, Ny, Nz),
        starts=(col_idx, 0, 0)
    )
    col.Commit()
    return col

def send_row(row_idx):
    row = MPI.DOUBLE.Create_subarray(
        sizes=(Nx, Ny, Nz),
        subsizes=(Nx, 1, Nz),
        starts=(0, row_idx, 0)
    )
    row.Commit()
    return row

# Setup
t1 = time.time()
comm = MPI.COMM_WORLD.Clone()
size = comm.Get_size()

argv = sys.argv[1:]

# Create cartesian communicator split in the x,y plane with full z
dim = 2
dims = MPI.Compute_dims(comm.Get_size(), dim)
cart_comm = comm.Create_cart(dims, [False, False])

# Get the placement in our subdivided grid
coords = cart_comm.Get_coords(comm.Get_rank())
rank = cart_comm.Get_cart_rank(coords)

# Define the solver params, global interior nodes and boundary nodes
N_INT = 50
max_it = 1_000_000
max_err = 1e-14
if argv:
    N_INT = int(argv.pop(0))    
if argv:
    max_it = int(argv.pop(0))    
if argv:
    max_err = float(argv.pop(0))    

if rank == 0:
    print(f"{N_INT=}, {max_it=}, {max_err=}")

N_BOUND = 2
N_TOT = N_INT + N_BOUND
(no_x, no_y), _, _ = cart_comm.topo

# Define global domain size
lower = -1                            # Lower domain limit
upper = 1                             # Upper domain limit
DX = (upper - lower) / (N_TOT - 1)    # Global step size

# Find the local division
N_intx = N_INT // no_x + (1 if coords[0] < (N_INT % no_x) else 0)
N_inty = N_INT // no_y + (1 if coords[1] < (N_INT % no_y) else 0)

Nx, Ny, Nz = N_intx + N_BOUND, N_inty + N_BOUND, N_TOT

# Define our domain
DOMAIN = np.linspace(-1, 1, num=N_TOT, endpoint=True)   # Defines the x, y, z 

x_lwr = coords[0] * (N_INT // no_x) + min(coords[0], N_INT % no_x)
x_upp = min(x_lwr + N_intx, N_INT) + N_BOUND
y_lwr = coords[1] * (N_INT // no_y) + min(coords[1], N_INT % no_y)
y_upp = min(y_lwr + N_inty, N_INT) + N_BOUND

domain_x = DOMAIN[x_lwr:x_upp]
domain_y = DOMAIN[y_lwr:y_upp]
domain_z = DOMAIN

X, Y, Z = np.meshgrid(domain_x, domain_y, domain_z, indexing='ij')

F = force_term(X, Y, Z)
phi = np.zeros(shape=(N_intx+N_BOUND, N_inty+N_BOUND, N_TOT))

# Find our local ranks neighbors
xm, xp = cart_comm.Shift(0, 1)
ym, yp = cart_comm.Shift(1, 1)

neighbor_place = [0, 2, 1, 3]
neighbors = [xm, xp, ym, yp]
neighbor_place_filt = []
neighbors_filt = []
for npl, n in zip(neighbor_place, neighbors):
    if n != MPI.PROC_NULL:
        neighbor_place_filt.append(npl)
        neighbors_filt.append(n)


def make_subarray(shape, subsizes, starts):
    sub = MPI.DOUBLE.Create_subarray(sizes=shape, subsizes=subsizes, starts=starts)
    sub.Commit()
    return sub

shape = (Nx, Ny, Nz)
halo_specs = [
    (xm, (1, Ny, Nz), (1, 0, 0),      (0, 0, 0)),       # left
    (xp, (1, Ny, Nz), (Nx - 2, 0, 0), (Nx - 1, 0, 0)),  # right
    (ym, (Nx, 1, Nz), (0, 1, 0),      (0, 0, 0)),       # top
    (yp, (Nx, 1, Nz), (0, Ny - 2, 0), (0, Ny - 1, 0)),  # bottom
]

halos = [
    (nbr, make_subarray(shape, sub, s_start), make_subarray(shape, sub, r_start))
    for nbr, sub, s_start, r_start in halo_specs
    if nbr != MPI.PROC_NULL
]

# Message sizes
msg_size = np.array([0], dtype=np.int64)
for (nbr, sub, _, _) in halo_specs:
    if nbr != MPI.PROC_NULL:
        msg_size += np.prod(sub)
global_msg_size = np.zeros(shape=(1,), dtype=np.int64)
comm.Allreduce(sendbuf=msg_size, recvbuf=global_msg_size, op=MPI.SUM)
internal_interface_area = global_msg_size[0] // 2

# Define initial errors and loop
local_error = np.array([np.inf], dtype=np.float64)
global_error = np.array([np.inf], dtype=np.float64)
it = 0

phi_prev = phi.copy()
diff = np.empty_like(phi)

band_time = 0
comm_time = 0

# @stencil
@jit(parallel=True, nopython=False)
# @njit(parallel=False)
def jit_stencil(phi, F, DX):
    phi_new = (
        phi[:-2, 1:-1, 1:-1] + phi[2:, 1:-1, 1:-1] +
        phi[1:-1, :-2, 1:-1] + phi[1:-1, 2:, 1:-1] +
        phi[1:-1, 1:-1, :-2] + phi[1:-1, 1:-1, 2:] +
        DX**2 * F[1:-1, 1:-1, 1:-1]
    ) / 6
    err = np.max(np.abs(phi_new - phi[1:-1, 1:-1, 1:-1]))
    return phi_new, err

t2 = time.time()
while (it < max_it) and (global_error[0] > max_err):
    reqs = []

    t1_comm = time.time()
    for nbr, send_t, recv_t in halos:
        reqs.append(cart_comm.Isend([phi_prev, 1, send_t], dest=nbr))
        reqs.append(cart_comm.Irecv([phi_prev, 1, recv_t], source=nbr))
    MPI.Request.Waitall(reqs)
    t2_comm = time.time()
    comm_time += t2_comm - t1_comm

    t1_band = time.time()
    phi[1:-1, 1:-1, 1:-1], local_error[0] = jit_stencil(phi_prev, F, DX)
    t2_band = time.time()
    band_time += t2_band - t1_band
    
    t3_comm = time.time()
    comm.Allreduce(sendbuf=local_error, recvbuf=global_error, op=MPI.MAX)
    comm_time += time.time() - t3_comm
    it += 1
    phi_prev, phi = phi, phi_prev
t3 = time.time()

del F 

# Final error tracking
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
    total_updates = (N_INT ** 3) * it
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
    single_grid_kb = (N_TOT ** 3 * 8) / 1e3
    total_mem_kb = single_grid_kb * 4

    print(
        f"\n{' Simulation Summary ':=^76}\n"
        f"Problem & Decomposition ({size} ranks: {no_x}x{no_y}x1)\n"
        f"  {'Interior grid:':<28} {N_INT}^3 ({N_INT**3:,} points)\n"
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

# Clean-up for all the messages
for _, send_t, recv_t in halos:
    send_t.Free()
    recv_t.Free()