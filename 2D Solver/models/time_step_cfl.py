"""2D unsplit explicit CFL time step with optional Numba parallelization."""

import numpy as np

from models.sound_speed import sound_speed
from models.parallel_numba import numba_enabled_for_size, pack_nasg_materials


def compute_dt_cfl(U, dx, dy, materials, material_id, CFL, parallel_cfg=None):
    U = np.asarray(U, dtype=float)
    mat = np.asarray(material_id, dtype=int)
    if U.ndim != 3 or U.shape[2] != 4 or mat.shape != U.shape[:2]:
        raise ValueError(
            "compute_dt_cfl: U must be (ny,nx,4), material_id (ny,nx).")

    ny, nx, _ = U.shape
    dx = np.asarray(dx, dtype=float)
    dy = np.asarray(dy, dtype=float)
    if dx.shape != (nx,) or dy.shape != (ny,) or np.any(dx <= 0) or np.any(dy <= 0):
        raise ValueError("compute_dt_cfl: invalid dx/dy.")

    if numba_enabled_for_size(parallel_cfg, nx * ny):
        from models.numba_kernels import cfl_rate_rows_kernel

        gamma, p_c, b, q, _cv, valid = pack_nasg_materials(materials)
        if np.any(mat < 0) or np.any(mat >= valid.size) or np.any(valid[mat] == 0):
            raise ValueError("compute_dt_cfl: material_id contains an undefined material ID.")
        row_max = cfl_rate_rows_kernel(U, dx, dy, mat, gamma, p_c, b, q)
        if not np.all(np.isfinite(row_max)):
            raise ValueError("compute_dt_cfl: invalid density/EOS state in Numba kernel.")
        max_rate = float(np.max(row_max))
    else:
        rho = U[..., 0]
        u = U[..., 1] / rho
        v = U[..., 2] / rho
        e = U[..., 3] / rho - 0.5 * (u * u + v * v)
        c = np.empty((ny, nx))
        for j in range(ny):
            for i in range(nx):
                c[j, i] = sound_speed(
                    rho[j, i], e[j, i], materials[int(mat[j, i])])
        rate = (
            (np.abs(u) + c) / dx[None, :]
            + (np.abs(v) + c) / dy[:, None]
        )
        max_rate = float(np.max(rate))

    dt = float(CFL) / max_rate
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("compute_dt_cfl: invalid dt.")
    return dt
