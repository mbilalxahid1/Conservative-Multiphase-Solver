"""Piecewise-constant reconstruction for a 2D cell-centered finite-volume mesh."""
import numpy as np


def reconstruct_constant_x(U):
    U = np.asarray(U, dtype=float)
    if U.ndim != 3 or U.shape[2] != 4:
        raise ValueError("reconstruct_constant_x: U must have shape (ny,nx,4).")
    ny, nx, _ = U.shape
    UL = np.zeros((ny, nx+1, 4)); UR = np.zeros_like(UL)
    if nx > 1:
        UL[:,1:nx,:] = U[:,:-1,:]; UR[:,1:nx,:] = U[:,1:,:]
    UL[:,0,:] = U[:,0,:]; UR[:,0,:] = U[:,0,:]
    UL[:,nx,:] = U[:,-1,:]; UR[:,nx,:] = U[:,-1,:]
    return UL, UR


def reconstruct_constant_y(U):
    U = np.asarray(U, dtype=float)
    if U.ndim != 3 or U.shape[2] != 4:
        raise ValueError("reconstruct_constant_y: U must have shape (ny,nx,4).")
    ny, nx, _ = U.shape
    UB = np.zeros((ny+1, nx, 4)); UT = np.zeros_like(UB)
    if ny > 1:
        UB[1:ny,:,:] = U[:-1,:,:]; UT[1:ny,:,:] = U[1:,:,:]
    UB[0,:,:] = U[0,:,:]; UT[0,:,:] = U[0,:,:]
    UB[ny,:,:] = U[-1,:,:]; UT[ny,:,:] = U[-1,:,:]
    return UB, UT


# MUSCL reconstruction with M2C's generalized-minmod limiter (Zeng, 2016).
def _reconstruct_linear(U, widths, materials, material_id, cfg, axis, active_mask=None):
    """Reconstruct both faces of each cell in x (axis=1) or y (axis=0).

    In Volume mode, active_mask is true only for *full* material cells:
    cut cells and their neighbors therefore retain constant face states.
    """
    U = np.asarray(U, dtype=float)
    widths = np.asarray(widths, dtype=float)
    ids = np.asarray(material_id, dtype=int)
    if (U.ndim != 3 or U.shape[2] != 4 or ids.shape != U.shape[:2]
            or widths.shape != (U.shape[axis],) or np.any(widths <= 0.0)):
        raise ValueError("reconstruct_linear: invalid cell states, IDs or widths.")
    cfg = cfg if isinstance(cfg, dict) else {}
    limiter = str(cfg.get("limiter", "GeneralizedMinMod")).lower()
    if limiter not in ("generalizedminmod", "minmod", "none"):
        raise ValueError("reconstruct_linear: limiter must be GeneralizedMinMod or None.")
    alpha = float(cfg.get("generalized_minmod_coefficient", 1.2))
    if not 1.0 <= alpha <= 2.0:
        raise ValueError("reconstruct_linear: generalized_minmod_coefficient must be 1..2.")
    variable = str(cfg.get("variable_type", "Conservative")).lower()
    if variable not in ("conservative", "primitive"):
        raise ValueError("reconstruct_linear: variable_type must be Conservative or Primitive.")

    active = np.ones(U.shape[:2], dtype=bool) if active_mask is None else np.asarray(active_mask, dtype=bool)
    if active.shape != ids.shape:
        raise ValueError("reconstruct_linear: active_mask shape mismatch.")
    values = U.copy()
    if variable == "primitive":
        for mid in np.unique(ids[active]):
            mask = active & (ids == mid)
            W = U[mask]
            rho = W[:, 0]
            velx, vely = W[:, 1]/rho, W[:, 2]/rho
            pars = materials[int(mid)]["nasg"]
            g, pc, b, q = (float(pars[key]) for key in ("gamma", "p_c", "b", "q"))
            e = W[:, 3]/rho - 0.5*(velx**2 + vely**2)
            pressure = (g - 1.0)*(e - q)/(1.0/rho - b) - g*pc
            values[mask] = np.column_stack((rho, velx, vely, pressure))

    minus = values.copy()
    plus = values.copy()
    if U.shape[axis] >= 3:
        # Take 3-cell differences in the requested direction (no material mixing).
        if axis == 1:
            mid = values[:, 1:-1, :]
            dql = mid - values[:, :-2, :]
            dqr = values[:, 2:, :] - mid
            valid = (active[:, :-2] & active[:, 1:-1] & active[:, 2:]
                     & (ids[:, :-2] == ids[:, 1:-1])
                     & (ids[:, 1:-1] == ids[:, 2:]))
        else:
            mid = values[1:-1, :, :]
            dql = mid - values[:-2, :, :]
            dqr = values[2:, :, :] - mid
            valid = (active[:-2, :] & active[1:-1, :] & active[2:, :]
                     & (ids[:-2, :] == ids[1:-1, :])
                     & (ids[1:-1, :] == ids[2:, :]))
        A = (widths[:-2] + widths[1:-1])/(widths[1:-1] + widths[2:])
        B = 2.0*widths[1:-1]/(widths[1:-1] + widths[2:])
        fac = B/(A + 1.0)
        fac = fac[None, :, None] if axis == 1 else fac[:, None, None]
        centered = fac*(dql + dqr)
        if limiter == "none":
            slope = centered
        else:
            # Component-wise signed generalized minmod, as in the 1D solver.
            slope = np.where(dql*dqr > 0.0,
                             np.where(dql > 0.0,
                                      np.minimum(np.minimum(alpha*dql, centered), alpha*dqr),
                                      np.maximum(np.maximum(alpha*dql, centered), alpha*dqr)), 0.0)
        slope *= valid[:, :, None]
        left = mid - 0.5*slope
        right = mid + 0.5*slope

        # Check BOTH cell-face states with the same NASG admissibility rule.
        # Invalid limited slopes revert locally to constant reconstruction.
        acceptable = valid.copy()
        mid_ids = ids[:, 1:-1] if axis == 1 else ids[1:-1, :]
        for material in np.unique(mid_ids[valid]):
            mask = valid & (mid_ids == material)
            pars = materials[int(material)]["nasg"]
            g, pc, b, q = (float(pars[key]) for key in ("gamma", "p_c", "b", "q"))
            for face in (left, right):
                W = face[mask]
                rho = W[:, 0]
                safe_rho = np.where(rho > 0.0, rho, 1.0)
                Vb = 1.0/safe_rho - b
                if variable == "primitive":
                    good = ((rho > 0) & (Vb > 0) & (W[:, 3] + pc > 0))
                else:
                    vx = W[:, 1]/safe_rho
                    vy = W[:, 2]/safe_rho
                    e = W[:, 3]/safe_rho - 0.5*(vx*vx + vy*vy)
                    good = ((rho > 0) & (Vb > 0) & (e - q > pc*Vb))
                acceptable[mask] &= good & np.all(np.isfinite(W), axis=-1)
        left = np.where(acceptable[..., None], left, mid)
        right = np.where(acceptable[..., None], right, mid)
        if axis == 1:
            minus[:, 1:-1, :] = left
            plus[:, 1:-1, :] = right
        else:
            minus[1:-1, :, :] = left
            plus[1:-1, :, :] = right

    if variable == "primitive":
        for mid in np.unique(ids[active]):
            mask = active & (ids == mid)
            pars = materials[int(mid)]["nasg"]
            g, pc, b, q = (float(pars[key]) for key in ("gamma", "p_c", "b", "q"))
            for face in (minus, plus):
                rho, vx, vy, press = face[mask].T
                e = (press + g*pc)*(1.0/rho - b)/(g - 1.0) + q
                face[mask] = np.column_stack((rho, rho*vx, rho*vy,
                                               rho*(e + 0.5*(vx*vx + vy*vy))))

    if axis == 1:
        UL, UR = reconstruct_constant_x(U)
        UL[:, 1:-1, :] = plus[:, :-1, :]
        UR[:, 1:-1, :] = minus[:, 1:, :]
    else:
        UL, UR = reconstruct_constant_y(U)
        UL[1:-1, :, :] = plus[:-1, :, :]
        UR[1:-1, :, :] = minus[1:, :, :]
    return UL, UR


def reconstruct_linear_x(U, dx, materials, material_id, cfg, active_mask=None):
    return _reconstruct_linear(U, dx, materials, material_id, cfg, 1, active_mask)


def reconstruct_linear_y(U, dy, materials, material_id, cfg, active_mask=None):
    return _reconstruct_linear(U, dy, materials, material_id, cfg, 0, active_mask)
