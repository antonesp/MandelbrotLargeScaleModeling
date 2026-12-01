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
if rank == 0:
    time_spent = t3 - t2
    Mlup = N_int**3 * it / (band_time * 1e6)
    MBs = Mlup * 240
    MFlops = N_int**3 * it * 9 / (time_spent * 1e6)

    overhead = t2 - t1
    compute_time = t3 - t2
    total_time = t5 - t1

    overhead_pct = 100 * overhead / total_time
    comm_pct = 100 * comm_time / compute_time
    iter_per_sec = it / compute_time
    grid_kb = (N_tot**3 * 8) / 1e3

    print(
        f"\n{' Simulation Summary ':=^56}\n"
        f"Problem\n"
        f"  {'Internal interface area:':<24} {internal_interface_area:>10d} points\n"
        f"  {'Communication points/iter:':<24} {global_msg_size[0]:>8d} values\n"
        f"Timing\n"
        f"  {'Total time:':<24} {total_time:>10.5f} s \n"
        f"  {'Overhead time:':<24} {overhead:>10.5f} s  ({overhead_pct:.2f}% of total)\n"
        f"  {'Compute time:':<24} {compute_time:>10.5f} s  ({iter_per_sec:,.2f} it/s)\n"
        f"  {'Communication time:':<24} {comm_time:>10.5f} s  ({comm_pct:.2f}% of compute time)\n"
        f"\n"
        f"Convergence (it = {it:,})\n"
        f"  {'Steady-state error:':<24} {global_error[0]:>10.3e}\n"
        f"  {'True final error:':<24} {global_true_error[0]:>10.3e}\n"
        f"\n"
        f"Performance (Grid: {grid_kb:,.1f} KB)\n"
        f"  {'Throughput:':<24} {Mlup:>10.2f} MLUP/s\n"
        f"  {'Memory bandwidth:':<24} {MBs:>10.2f} MB/s\n"
        f"  {'Compute rate:':<24} {MFlops:>10.2f} MFLOP/s\n"
        f"{'=' * 56}\n"
    )