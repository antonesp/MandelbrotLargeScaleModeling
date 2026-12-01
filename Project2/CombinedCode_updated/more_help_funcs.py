# This is where we do the splitting strategies.
import numpy as np
from poisson_helper import force_term, stencil_update, true_sol
from mpi4py import MPI


def split_dimension(N, P, coord):
    q, r = divmod(N, P)

    n_local = q + (coord < r)
    start = coord * q + min(coord, r)

    return start, n_local

def send_recive(phi_prev, halos, cart):
    requests = []

    for neighbor, tag, send_type, recv_type in halos:
        requests.append(
            cart.Irecv(
                [phi_prev, 1, recv_type],
                source=neighbor,
                tag=tag,
            )
        )

        requests.append(
            cart.Isend(
                [phi_prev, 1, send_type],
                dest=neighbor,
                tag=tag,
            )
        )

    MPI.Request.Waitall(requests)

    return phi_prev


def optimal_decomposition(cores, shape):
    Nx, Ny, Nz = shape

    best_dims = None
    best_area = np.inf

    for Px in range(1, cores + 1):

        if cores % Px != 0:
            continue

        remaining = cores // Px

        for Py in range(1, remaining + 1):

            if remaining % Py != 0:
                continue

            Pz = remaining // Py

            area = (
                (Px - 1) * Ny * Nz
                + (Py - 1) * Nx * Nz
                + (Pz - 1) * Nx * Ny
            )

            if area < best_area:
                best_area = area
                best_dims = (Px, Py, Pz)

    return best_dims, best_area