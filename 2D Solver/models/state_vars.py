"""2D Euler state allocation: U[j,i,:] = [rho, rho*u, rho*v, rho*E]."""
import numpy as np


def allocate_state(nx, ny):
    nx = int(nx); ny = int(ny)
    if nx <= 0 or ny <= 0:
        raise ValueError("allocate_state: nx and ny must be positive.")
    return np.zeros((ny, nx, 4), dtype=float)
