"""
State variable allocation utilities ( 1D).
- Conservative state U has shape (N, 3) with columns:
    U[:,0] = rho
    U[:,1] = rho*u
    U[:,2] = rho*E   where E = e + 0.5*u^2
"""

from typing import Dict, Any, Tuple
import numpy as np


def allocate_state(N: int) -> np.ndarray:
    """
    N = Number of cell, must be integer

    Returns
    -------
    U : np.ndarray
        Shape (N, 3): [rho, rho*u, rho*E]
    """
    if N <= 0:
        raise ValueError("N must be a positive integer.")
    U = np.zeros((N, 3), dtype=float)
    return U

# primitive variables may be needed later for latent heat modelling