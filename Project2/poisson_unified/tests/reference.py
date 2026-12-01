"""Independent global Jacobi reference (no halo exchange and no MPI)."""
import numpy as np


def reference(n, max_it, tolerance=-1.0):
    domain = np.linspace(-1., 1., n+2)
    x, y, z = np.meshgrid(domain[1:-1], domain[1:-1], domain[1:-1], indexing='ij', sparse=True)
    exact = np.sin(np.pi*x)*np.sin(np.pi*y)*np.sin(np.pi*z)
    force = 3*np.pi**2*exact
    h = 2/(n+1)
    old = np.zeros((n+2,)*3)
    new = np.zeros_like(old)
    error, it = np.inf, 0
    while it < max_it and (tolerance < 0 or error > tolerance):
        new[1:-1,1:-1,1:-1] = (
            old[:-2,1:-1,1:-1] + old[2:,1:-1,1:-1]
            + old[1:-1,:-2,1:-1] + old[1:-1,2:,1:-1]
            + old[1:-1,1:-1,:-2] + old[1:-1,1:-1,2:]
            + h*h*force) / 6
        error = float(np.max(np.abs(new-old)))
        old, new = new, old
        it += 1
    true_error = float(np.max(np.abs(old[1:-1,1:-1,1:-1]-exact)))
    return old, it, error, true_error
