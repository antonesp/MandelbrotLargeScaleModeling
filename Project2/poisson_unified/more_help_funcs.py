"""Decomposition utilities shared by all entry points; MPI is imported lazily."""
from math import inf, prod


def split_dimension(N, P, coord):
    """Return the zero-based interior offset and count, distributing remainders."""
    if N < 1 or P < 1 or P > N or not 0 <= coord < P:
        raise ValueError(f"Invalid split: N={N}, P={P}, coord={coord}; require 1 <= P <= N")
    q, r = divmod(N, P)
    return coord * q + min(coord, r), q + int(coord < r)


def halo_specs(local_shape, neighbors, proc_null):
    """Return (neighbor, axis-tag, extent, send-start, receive-start).

    Tangential halo cells are excluded: edges/corners are not needed by a
    seven-point stencil, and concurrent receive buffers must not overlap.
    neighbors contains (minus, plus) for each of the three axes.
    """
    specs = []
    for axis, pair in enumerate(neighbors):
        extent = list(local_shape)
        extent[axis] = 1
        for side, neighbor in enumerate(pair):
            if neighbor == proc_null:
                continue
            send = [1, 1, 1]
            recv = [1, 1, 1]
            send[axis] = 1 if side == 0 else local_shape[axis]
            recv[axis] = 0 if side == 0 else local_shape[axis] + 1
            specs.append((neighbor, axis, tuple(extent), tuple(send), tuple(recv)))
    return specs


def send_receive(phi_prev, halos, cart):
    """Exchange all face interiors using committed MPI subarray datatypes."""
    from mpi4py import MPI
    requests = [cart.Irecv([phi_prev, 1, recv_type], source=neighbor, tag=tag)
                for neighbor, tag, _, recv_type in halos]
    requests.extend(cart.Isend([phi_prev, 1, send_type], dest=neighbor, tag=tag)
                    for neighbor, tag, send_type, _ in halos)
    MPI.Request.Waitall(requests)
    return phi_prev


# Preserve the misspelled public helper for old imports.
send_recive = send_receive


def optimal_decomposition(cores, shape):
    """Find a nonempty 3D process grid minimizing geometric interface area."""
    if cores < 1 or len(shape) != 3 or min(shape) < 1 or cores > prod(shape):
        raise ValueError("Invalid core count or domain shape")
    nx, ny, nz = shape
    best_dims, best_area = None, inf
    for px in range(1, min(cores, nx) + 1):
        if cores % px:
            continue
        remaining = cores // px
        for py in range(1, min(remaining, ny) + 1):
            if remaining % py:
                continue
            pz = remaining // py
            if pz > nz:
                continue
            area = (px - 1) * ny * nz + (py - 1) * nx * nz + (pz - 1) * nx * ny
            if area < best_area:
                best_dims, best_area = (px, py, pz), area
    if best_dims is None:
        raise ValueError("No nonempty Cartesian decomposition exists")
    return best_dims, best_area
