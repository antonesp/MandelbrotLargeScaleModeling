import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD.Clone()

dim = 3
for n in range(8, 52, 4):
    print(MPI.Compute_dims(n, dim))

# dims = MPI.Compute_dims(4, dim)
# cart_comm = comm.Create_cart(dims, [False, False])

# Get the placement in our subdivided grid
# coords = cart_comm.Get_coords(0)
# rank = cart_comm.Get_cart_rank(coords)
# print(coords, rank)
