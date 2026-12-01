import sys
import time
import numpy as np
from mpi4py import MPI
from poisson_helper import force_term, stencil_update, true_sol, stencil_update_better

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

print(f"{rank=}, has {phi.shape}")