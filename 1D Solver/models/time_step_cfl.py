"""
Compute explicit time step from CFL condition for 1D Euler.

Convention:
  U[:,0] = rho
  U[:,1] = rho*u
  U[:,2] = rho*E   where E = e + 0.5*u^2

For the two-material initialization stage, different cells may use different EOS.
Therefore the CFL step must use the local material id in each cell.

CFL condition (per cell):
  dt_i = CFL * dx_i / (|u_i| + c_i)
dt = min_i(dt_i)
"""

import numpy as np
from models.sound_speed import sound_speed


def compute_dt_cfl(U, dx, materials, material_id, CFL):
    """
    Parameters
    ----------
    U : Conservative interior cell averages, shape (N,3).
    dx : Cell width(s)
    materials :Dictionary cfg["equations"]["materials"].
    material_id : Cellwise material ids
    CFL : CFL number in the case file

    Returns
    -------
    dt : explicit timestep based on CFL.
    """
    U_a = np.asarray(U, dtype=float)
    if U_a.ndim != 2 or U_a.shape[1] != 3:
        raise ValueError("compute_dt_cfl: U must have shape (N,3).")
    N = U_a.shape[0]

    CFL_f = float(CFL)
    if not np.isfinite(CFL_f) or CFL_f <= 0.0:
        raise ValueError("compute_dt_cfl: CFL must be a finite number > 0.")

    dx_a = np.asarray(dx, dtype=float)
    if dx_a.ndim == 0:
        dx_a = np.full(N, float(dx_a), dtype=float)
    if dx_a.ndim != 1 or dx_a.shape[0] != N:
        raise ValueError("compute_dt_cfl: dx must be scalar or shape (N,).")
    if np.any(dx_a <= 0.0):
        raise ValueError("compute_dt_cfl: dx must be > 0 everywhere.")

    material_id_a = np.asarray(material_id, dtype=int)
    if material_id_a.ndim != 1 or material_id_a.shape[0] != N:
        raise ValueError("compute_dt_cfl: material_id must have shape (N,).")

    rho = U_a[:, 0]
    mom = U_a[:, 1]
    Et = U_a[:, 2]

    if np.any(rho <= 0.0):
        raise ValueError("compute_dt_cfl: non-positive density in U.")

    u = mom / rho
    E = Et / rho
    e = E - 0.5 * u * u # to caclulate c

    # Local sound speed using the correct EOS in each cell
    c = np.zeros(N, dtype=float)
    for i in range(N):
        mat_i = int(material_id_a[i])
        if mat_i not in materials:
            raise ValueError(f"compute_dt_cfl: material id {mat_i} not found in materials.")
        eos_i = materials[mat_i]
        c[i] = sound_speed(rho[i], e[i], eos_i)
        
        
    
    if np.any(~np.isfinite(c)):
        raise ValueError("compute_dt_cfl: non-finite sound speed encountered.")

    if np.any(c < 0.0):
        raise ValueError("compute_dt_cfl: negative sound speed encountered.")    
    
    a = np.abs(u) + c
    
    
    
    if np.any(~np.isfinite(a)):
        raise ValueError("compute_dt_cfl: non-finite wave speed encountered.")
    if np.any(a <= 0.0):
        raise ValueError("compute_dt_cfl: non-positive (|u|+c) encountered.")

    dt_local = dx_a / a
    dt = CFL_f * float(np.min(dt_local))

    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("compute_dt_cfl: computed dt is non-finite or <= 0.")

    return dt