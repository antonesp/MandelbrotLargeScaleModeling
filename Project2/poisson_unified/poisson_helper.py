"""Shared manufactured Poisson problem and in-place NumPy stencil.

Every implementation solves -Laplacian(u) = f on [-1, 1]^3 with zero
Dirichlet data. Arrays are float64 in C order, with one halo per face.
"""
from numpy import pi, sin, add, divide


def force_term(x, y, z):
    return 3 * pi**2 * sin(pi * x) * sin(pi * y) * sin(pi * z)


def true_sol(x, y, z):
    return sin(pi * x) * sin(pi * y) * sin(pi * z)


def stencil_update(phi, F, step_size):
    """Return the new owned interior; retained for callers of the old helper."""
    return (
        phi[:-2, 1:-1, 1:-1] + phi[2:, 1:-1, 1:-1]
        + phi[1:-1, :-2, 1:-1] + phi[1:-1, 2:, 1:-1]
        + phi[1:-1, 1:-1, :-2] + phi[1:-1, 1:-1, 2:]
        + step_size**2 * F[1:-1, 1:-1, 1:-1]
    ) / 6


def stencil_update_better(phi, phi_new, F, step_size):
    """Write the new interior in place, preserving the original traversal."""
    add(phi[:-2, 1:-1, 1:-1], phi[2:, 1:-1, 1:-1], out=phi_new)
    add(phi_new, phi[1:-1, 2:, 1:-1], out=phi_new)
    add(phi_new, phi[1:-1, :-2, 1:-1], out=phi_new)
    add(phi_new, phi[1:-1, 1:-1, 2:], out=phi_new)
    add(phi_new, phi[1:-1, 1:-1, :-2], out=phi_new)
    add(phi_new, step_size**2 * F[1:-1, 1:-1, 1:-1], out=phi_new)
    divide(phi_new, 6, out=phi_new)


def enforce_bounds(phi):
    """Zero all exterior faces of a GLOBAL grid (not a local MPI subdomain)."""
    phi[0, :, :] = phi[-1, :, :] = 0.0
    phi[:, 0, :] = phi[:, -1, :] = 0.0
    phi[:, :, 0] = phi[:, :, -1] = 0.0
    return phi
