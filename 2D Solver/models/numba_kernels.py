"""Compiled numerical kernels used by the optional Numba backend.

These kernels duplicate the algebra of the readable Python routines in
``flux_rusanov.py``, ``time_step_cfl.py`` and ``level_set_solution.py``.
The public Python functions remain the reference/API layer.
"""

import math
import numpy as np
from numba import njit, prange


@njit(cache=True, inline="always")
def _pressure_nasg(rho, e, gamma, p_c, b, q):
    V_minus_b = 1.0 / rho - b
    return (gamma - 1.0) * (e - q) / V_minus_b - gamma * p_c


@njit(cache=True, inline="always")
def _energy_nasg(rho, p, gamma, p_c, b, q):
    V_minus_b = 1.0 / rho - b
    return (p + gamma * p_c) * V_minus_b / (gamma - 1.0) + q


@njit(cache=True, inline="always")
def _sound_nasg(rho, e, gamma, p_c, b, q):
    V = 1.0 / rho
    V_minus_b = V - b
    p = _pressure_nasg(rho, e, gamma, p_c, b, q)
    c2 = gamma * V * V * (p + p_c) / V_minus_b
    if c2 < 0.0 and c2 > -1.0e-12:
        c2 = 0.0
    if c2 < 0.0:
        return math.nan
    return math.sqrt(c2)


@njit(cache=True)
def _primitive4(U, gamma, p_c, b, q):
    rho = U[0]
    if rho <= 0.0:
        return rho, math.nan, math.nan, math.nan, math.nan, math.nan
    u = U[1] / rho
    v = U[2] / rho
    e = U[3] / rho - 0.5 * (u * u + v * v)
    p = _pressure_nasg(rho, e, gamma, p_c, b, q)
    c = _sound_nasg(rho, e, gamma, p_c, b, q)
    return rho, u, v, e, p, c


@njit(cache=True)
def _physical_flux4(U, gamma, p_c, b, q, direction):
    rho, u, v, e, p, c = _primitive4(U, gamma, p_c, b, q)
    Et = U[3]
    F = np.empty(4, dtype=np.float64)
    if direction == 0:  # x-normal
        F[0] = rho * u
        F[1] = rho * u * u + p
        F[2] = rho * u * v
        F[3] = u * (Et + p)
    else:  # y-normal
        F[0] = rho * v
        F[1] = rho * u * v
        F[2] = rho * v * v + p
        F[3] = v * (Et + p)
    return F


@njit(cache=True)
def _rusanov4(UL, UR, gamma, p_c, b, q, direction):
    rhoL, uL, vL, eL, pL, cL = _primitive4(UL, gamma, p_c, b, q)
    rhoR, uR, vR, eR, pR, cR = _primitive4(UR, gamma, p_c, b, q)
    FL = _physical_flux4(UL, gamma, p_c, b, q, direction)
    FR = _physical_flux4(UR, gamma, p_c, b, q, direction)
    unL = uL if direction == 0 else vL
    unR = uR if direction == 0 else vR
    alpha = max(abs(unL) + cL, abs(unR) + cR)
    out = np.empty(4, dtype=np.float64)
    for k in range(4):
        out[k] = 0.5 * (FL[k] + FR[k]) - 0.5 * alpha * (UR[k] - UL[k])
    return out


@njit(cache=True)
def _roe4(UL, UR, gamma, pc, b, q, direction):
    """2D Roe-Pike with Hu/M2C generalized EOS averages and Harten entropy fix."""
    rhoL,uL,vL,eL,pL,cL = _primitive4(UL, gamma, pc, b, q)
    rhoR,uR,vR,eR,pR,cR = _primitive4(UR, gamma, pc, b, q)
    sL,sR = math.sqrt(rhoL),math.sqrt(rhoR)
    den = sL+sR
    rh = sL*sR
    uh = (sL*uL+sR*uR)/den
    vh = (sL*vL+sR*vR)/den
    Hh = (sL*(UL[3]+pL)/rhoL+sR*(UR[3]+pR)/rhoR)/den
    eh = (sL*eL+sR*eR)/den
    drho,du,dv,de,dp = rhoR-rhoL,uR-uL,vR-vL,eR-eL,pR-pL
    # For NASG: p_rho at constant e and Gamma=(1/rho)*p_e.
    vbl = 1.0/rhoL-b
    vbr = 1.0/rhoR-b
    prhol = (gamma-1.0)*(eL-q)/(rhoL*rhoL*vbl*vbl)
    prhor = (gamma-1.0)*(eR-q)/(rhoR*rhoR*vbr*vbr)
    Gl = (gamma-1.0)/(rhoL*vbl)
    Gr = (gamma-1.0)/(rhoR*vbr)
    Gavg = (sL*Gl+sR*Gr)/den
    prhoavg = (sL*prhol+sR*prhor)/den
    escale = max(abs(eh-q),abs(eL-q),abs(eR-q),1.e-30)
    wr = (drho/rh)**2
    we = (de/escale)**2
    weight=wr+we+1.e-10
    prhoh = ((we+1.e-10)*prhoavg+(dp-Gavg*rh*de)*drho/(rh*rh))/weight
    Gh = ((wr+1.e-10)*Gavg+(dp-prhoavg*drho)*de/(rh*escale*escale))/weight
    dun = du if direction == 0 else dv
    unh = uh if direction == 0 else vh
    poverrho = (sL*pL/rhoL+sR*pR/rhoR)/den+0.5*(dun/den)**2
    c2 = prhoh+Gh*poverrho
    if not (math.isfinite(c2) and c2 > 0.0 and math.isfinite(Gh) and abs(Gh) >= 1.e-12):
        return _rusanov4(UL,UR,gamma,pc,b,q,direction)
    ch = math.sqrt(c2)
    lam0,lam1,lam3 = unh-ch,unh,unh+ch
    tol = 0.2*max(abs(lam0),abs(lam1),abs(lam3))
    l0,l1,l3 = abs(lam0),abs(lam1),abs(lam3)
    if tol>0.0:
        if l0<tol: l0=(lam0*lam0+tol*tol)/(2.0*tol)
        if l1<tol: l1=(lam1*lam1+tol*tol)/(2.0*tol)
        if l3<tol: l3=(lam3*lam3+tol*tol)/(2.0*tol)
    a0=(dp-rh*ch*dun)/(2.0*c2)
    a1=drho-dp/c2
    a2=rh*(dv if direction==0 else du)
    a3=(dp+rh*ch*dun)/(2.0*c2)
    Econtact=eh+0.5*(uh*uh+vh*vh)-prhoh/Gh
    if direction==0:
        r0=np.array([1.0,uh-ch,vh,Hh-unh*ch])
        r1=np.array([1.0,uh,vh,Econtact])
        r2=np.array([0.0,0.0,1.0,vh])
        r3=np.array([1.0,uh+ch,vh,Hh+unh*ch])
    else:
        r0=np.array([1.0,uh,vh-ch,Hh-unh*ch])
        r1=np.array([1.0,uh,vh,Econtact])
        r2=np.array([0.0,1.0,0.0,uh])
        r3=np.array([1.0,uh,vh+ch,Hh+unh*ch])
    FL = _physical_flux4(UL,gamma,pc,b,q,direction)
    FR = _physical_flux4(UR,gamma,pc,b,q,direction)
    out=np.empty(4,dtype=np.float64)
    for k in range(4):
        out[k]=0.5*(FL[k]+FR[k]-(l0*a0*r0[k]+l1*a1*r1[k]+l1*a2*r2[k]+l3*a3*r3[k]))
        if not math.isfinite(out[k]):
            return _rusanov4(UL,UR,gamma,pc,b,q,direction)
    return out


@njit(cache=True)
def _same_flux4(UL, UR, gamma, pc, b, q, direction, flux_method):
    if flux_method == 1:
        return _roe4(UL,UR,gamma,pc,b,q,direction)
    return _rusanov4(UL,UR,gamma,pc,b,q,direction)


@njit(cache=True)
def _wave_curve(pstar, rho, p, c, gamma, p_c, b):
    V = 1.0 / rho
    W = V - b
    P = p + p_c
    Ps = pstar + p_c
    if W <= 0.0 or P <= 0.0 or Ps <= 0.0:
        return math.nan, math.nan

    if pstar > p:
        den = (gamma + 1.0) * Ps + (gamma - 1.0) * P
        f = (pstar - p) * math.sqrt(2.0 * W / den)
        Ws = W * ((gamma + 1.0) * P + (gamma - 1.0) * Ps) / den
    else:
        ratio = Ps / P
        f = (
            2.0 * c * (1.0 - b * rho) / (gamma - 1.0)
            * (ratio ** ((gamma - 1.0) / (2.0 * gamma)) - 1.0)
        )
        Ws = W * ratio ** (-1.0 / gamma)
    return f, 1.0 / (b + Ws)


@njit(cache=True)
def _riemann_residual(ptrial,
                      rhoL, pL, cL, gL, pcL, bL,
                      rhoR, pR, cR, gR, pcR, bR,
                      unL, unR):
    fL, rLs = _wave_curve(ptrial, rhoL, pL, cL, gL, pcL, bL)
    fR, rRs = _wave_curve(ptrial, rhoR, pR, cR, gR, pcR, bR)
    return fL + fR + unR - unL


@njit(cache=True)
def _exact_star4(UL, UR,
                 gL, pcL, bL, qL,
                 gR, pcR, bR, qR,
                 direction):
    rhoL, uL, vL, eL, pL, cL = _primitive4(UL, gL, pcL, bL, qL)
    rhoR, uR, vR, eR, pR, cR = _primitive4(UR, gR, pcR, bR, qR)
    if direction == 0:
        unL, unR = uL, uR
        utL, utR = vL, vR
    else:
        unL, unR = vL, vR
        utL, utR = uL, uR

    scale = max(abs(pL), abs(pR), abs(pcL), abs(pcR), 1.0)
    vscale = max(abs(unL), abs(unR), cL, cR, 1.0)

    if abs(pL - pR) <= 1.0e-12 * scale and abs(unL - unR) <= 1.0e-12 * vscale:
        pstar = 0.5 * (pL + pR)
        unstar = 0.5 * (unL + unR)
        rLs = rhoL
        rRs = rhoR
    else:
        floor = max(-pcL, -pcR) + 1.0e-11 * scale
        flo = _riemann_residual(
            floor, rhoL, pL, cL, gL, pcL, bL,
            rhoR, pR, cR, gR, pcR, bR, unL, unR)
        if not math.isfinite(flo) or flo > 0.0:
            nan4 = np.empty(4, dtype=np.float64)
            for k in range(4):
                nan4[k] = math.nan
            return math.nan, math.nan, nan4, nan4

        pv = 0.5 * (pL + pR) - 0.125 * (unR - unL) * (rhoL + rhoR) * (cL + cR)
        hi = max(pL, pR, pv, floor + scale)
        fhi = _riemann_residual(
            hi, rhoL, pL, cL, gL, pcL, bL,
            rhoR, pR, cR, gR, pcR, bR, unL, unR)
        bracketed = False
        for _ in range(100):
            if fhi >= 0.0:
                bracketed = True
                break
            hi = floor + 2.0 * (hi - floor)
            fhi = _riemann_residual(
                hi, rhoL, pL, cL, gL, pcL, bL,
                rhoR, pR, cR, gR, pcR, bR, unL, unR)
        if not bracketed:
            nan4 = np.empty(4, dtype=np.float64)
            for k in range(4):
                nan4[k] = math.nan
            return math.nan, math.nan, nan4, nan4

        lo = floor
        pstar = 0.5 * (lo + hi)
        for _ in range(100):
            pstar = 0.5 * (lo + hi)
            f = _riemann_residual(
                pstar, rhoL, pL, cL, gL, pcL, bL,
                rhoR, pR, cR, gR, pcR, bR, unL, unR)
            if abs(f) <= 1.0e-12 * vscale or hi - lo <= 1.0e-11 * max(abs(pstar), 1.0):
                break
            if f > 0.0:
                hi = pstar
            else:
                lo = pstar

        fL, rLs = _wave_curve(pstar, rhoL, pL, cL, gL, pcL, bL)
        fR, rRs = _wave_curve(pstar, rhoR, pR, cR, gR, pcR, bR)
        unstar = 0.5 * (unL + unR + fR - fL)

    UstarL = np.empty(4, dtype=np.float64)
    UstarR = np.empty(4, dtype=np.float64)

    eLs = _energy_nasg(rLs, pstar, gL, pcL, bL, qL)
    eRs = _energy_nasg(rRs, pstar, gR, pcR, bR, qR)
    if direction == 0:
        uLs, vLs = unstar, utL
        uRs, vRs = unstar, utR
    else:
        uLs, vLs = utL, unstar
        uRs, vRs = utR, unstar

    UstarL[0] = rLs
    UstarL[1] = rLs * uLs
    UstarL[2] = rLs * vLs
    UstarL[3] = rLs * (eLs + 0.5 * (uLs * uLs + vLs * vLs))
    UstarR[0] = rRs
    UstarR[1] = rRs * uRs
    UstarR[2] = rRs * vRs
    UstarR[3] = rRs * (eRs + 0.5 * (uRs * uRs + vRs * vRs))
    return pstar, unstar, UstarL, UstarR


@njit(cache=True)
def _bimaterial_flux4(UL, UR,
                      gL, pcL, bL, qL,
                      gR, pcR, bR, qR,
                      direction, flux_method=0):
    pstar, unstar, UstarL, UstarR = _exact_star4(
        UL, UR, gL, pcL, bL, qL, gR, pcR, bR, qR, direction)
    FL = _same_flux4(UL, UstarL, gL, pcL, bL, qL, direction, flux_method)
    FR = _same_flux4(UstarR, UR, gR, pcR, bR, qR, direction, flux_method)
    return FL, FR, pstar, unstar


@njit(parallel=True, cache=True)
def rhs_flux_kernel(UL, UR, UB, UT,
                    matL, matR, matB, matT,
                    dx, dy, gamma, p_c, b, q, flux_method=0):
    ny = UL.shape[0]
    nx = UB.shape[1]

    Fx = np.zeros((ny, nx + 1, 4), dtype=np.float64)
    Fy = np.zeros((ny + 1, nx, 4), dtype=np.float64)
    Fx_left = np.zeros_like(Fx)
    Fx_right = np.zeros_like(Fx)
    Fy_bottom = np.zeros_like(Fy)
    Fy_top = np.zeros_like(Fy)
    mismatch_x = np.zeros_like(Fx)
    mismatch_y = np.zeros_like(Fy)

    for j in prange(ny):
        for i in range(nx + 1):
            ml = matL[j, i]
            mr = matR[j, i]
            if ml == mr:
                f = _same_flux4(
                    UL[j, i], UR[j, i],
                    gamma[ml], p_c[ml], b[ml], q[ml], 0, flux_method)
                for k in range(4):
                    Fx[j, i, k] = f[k]
                    Fx_left[j, i, k] = f[k]
                    Fx_right[j, i, k] = f[k]
            else:
                Fl, Fr, pstar, unstar = _bimaterial_flux4(
                    UL[j, i], UR[j, i],
                    gamma[ml], p_c[ml], b[ml], q[ml],
                    gamma[mr], p_c[mr], b[mr], q[mr], 0, flux_method)
                for k in range(4):
                    Fx[j, i, k] = 0.5 * (Fl[k] + Fr[k])
                    Fx_left[j, i, k] = Fl[k]
                    Fx_right[j, i, k] = Fr[k]
                    mismatch_x[j, i, k] = (Fl[k] - Fr[k]) * dy[j]

    for j in prange(ny + 1):
        for i in range(nx):
            mb = matB[j, i]
            mt = matT[j, i]
            if mb == mt:
                f = _same_flux4(
                    UB[j, i], UT[j, i],
                    gamma[mb], p_c[mb], b[mb], q[mb], 1, flux_method)
                for k in range(4):
                    Fy[j, i, k] = f[k]
                    Fy_bottom[j, i, k] = f[k]
                    Fy_top[j, i, k] = f[k]
            else:
                Fb, Ft, pstar, unstar = _bimaterial_flux4(
                    UB[j, i], UT[j, i],
                    gamma[mb], p_c[mb], b[mb], q[mb],
                    gamma[mt], p_c[mt], b[mt], q[mt], 1, flux_method)
                for k in range(4):
                    Fy[j, i, k] = 0.5 * (Fb[k] + Ft[k])
                    Fy_bottom[j, i, k] = Fb[k]
                    Fy_top[j, i, k] = Ft[k]
                    mismatch_y[j, i, k] = (Fb[k] - Ft[k]) * dx[i]

    rhs = np.empty((ny, nx, 4), dtype=np.float64)
    for j in prange(ny):
        for i in range(nx):
            for k in range(4):
                rhs[j, i, k] = (
                    -(Fx_left[j, i + 1, k] - Fx_right[j, i, k]) / dx[i]
                    -(Fy_bottom[j + 1, i, k] - Fy_top[j, i, k]) / dy[j]
                )

    return rhs, Fx, Fy, mismatch_x, mismatch_y


@njit(parallel=True, cache=True)
def cfl_rate_rows_kernel(U, dx, dy, material_id, gamma, p_c, b, q):
    ny, nx, _ = U.shape
    row_max = np.zeros(ny, dtype=np.float64)
    for j in prange(ny):
        local_max = 0.0
        for i in range(nx):
            rho = U[j, i, 0]
            if rho <= 0.0:
                row_max[j] = math.nan
                local_max = math.nan
                break
            u = U[j, i, 1] / rho
            v = U[j, i, 2] / rho
            e = U[j, i, 3] / rho - 0.5 * (u * u + v * v)
            mid = material_id[j, i]
            c = _sound_nasg(rho, e, gamma[mid], p_c[mid], b[mid], q[mid])
            rate = (abs(u) + c) / dx[i] + (abs(v) + c) / dy[j]
            if rate > local_max:
                local_max = rate
        row_max[j] = local_max
    return row_max


@njit(cache=True)
def _lagrange_derivative4(x0, x1, x2, x3, f0, f1, f2, f3, xt):
    xs = (x0, x1, x2, x3)
    fs = (f0, f1, f2, f3)
    value = 0.0
    for k in range(4):
        denom = 1.0
        for l in range(4):
            if l != k:
                denom *= xs[k] - xs[l]
        numer_sum = 0.0
        for m in range(4):
            if m == k:
                continue
            prod = 1.0
            for l in range(4):
                if l != k and l != m:
                    prod *= xt - xs[l]
            numer_sum += prod
        value += fs[k] * numer_sum / denom
    return value


@njit(cache=True)
def _upwind_derivative_x(phi, x, speed, j, i):
    nx = phi.shape[1]
    if speed >= 0.0:
        if 2 <= i <= nx - 2:
            return _lagrange_derivative4(
                x[i-2], x[i-1], x[i], x[i+1],
                phi[j,i-2], phi[j,i-1], phi[j,i], phi[j,i+1], x[i])
        if i > 0:
            return (phi[j,i] - phi[j,i-1]) / (x[i] - x[i-1])
        return 0.0
    else:
        if 1 <= i <= nx - 3:
            return _lagrange_derivative4(
                x[i-1], x[i], x[i+1], x[i+2],
                phi[j,i-1], phi[j,i], phi[j,i+1], phi[j,i+2], x[i])
        if i < nx - 1:
            return (phi[j,i+1] - phi[j,i]) / (x[i+1] - x[i])
        return 0.0


@njit(cache=True)
def _upwind_derivative_y(phi, y, speed, j, i):
    ny = phi.shape[0]
    if speed >= 0.0:
        if 2 <= j <= ny - 2:
            return _lagrange_derivative4(
                y[j-2], y[j-1], y[j], y[j+1],
                phi[j-2,i], phi[j-1,i], phi[j,i], phi[j+1,i], y[j])
        if j > 0:
            return (phi[j,i] - phi[j-1,i]) / (y[j] - y[j-1])
        return 0.0
    else:
        if 1 <= j <= ny - 3:
            return _lagrange_derivative4(
                y[j-1], y[j], y[j+1], y[j+2],
                phi[j-1,i], phi[j,i], phi[j+1,i], phi[j+2,i], y[j])
        if j < ny - 1:
            return (phi[j+1,i] - phi[j,i]) / (y[j+1] - y[j])
        return 0.0


@njit(parallel=True, cache=True)
def level_set_rhs_kernel(U, phi, x, y):
    ny, nx = phi.shape
    rhs = np.empty_like(phi)
    total = ny * nx
    for n in prange(total):
        j = n // nx
        i = n - j * nx
        rho = U[j, i, 0]
        u = U[j, i, 1] / rho
        v = U[j, i, 2] / rho
        phix = _upwind_derivative_x(phi, x, u, j, i)
        phiy = _upwind_derivative_y(phi, y, v, j, i)
        rhs[j, i] = -(u * phix + v * phiy)
    return rhs


@njit(parallel=True, cache=True)
def reinit_increment_kernel(phi, sign0, fixed_mask, x, y, dx, dy, cfl):
    ny, nx = phi.shape
    increment = np.zeros_like(phi)
    residual_abs = np.zeros_like(phi)
    total = ny * nx

    for n in prange(total):
        j = n // nx
        i = n - j * nx
        if fixed_mask[j, i]:
            continue

        if i > 0:
            a = (phi[j,i] - phi[j,i-1]) / (x[i] - x[i-1])
        else:
            a = 0.0
        if i < nx - 1:
            bb = (phi[j,i+1] - phi[j,i]) / (x[i+1] - x[i])
        else:
            bb = 0.0
        if j > 0:
            c = (phi[j,i] - phi[j-1,i]) / (y[j] - y[j-1])
        else:
            c = 0.0
        if j < ny - 1:
            d = (phi[j+1,i] - phi[j,i]) / (y[j+1] - y[j])
        else:
            d = 0.0

        ap = max(a, 0.0); am = min(a, 0.0)
        bp = max(bb, 0.0); bm = min(bb, 0.0)
        cp = max(c, 0.0); cm = min(c, 0.0)
        dp = max(d, 0.0); dm = min(d, 0.0)

        if phi[j,i] >= 0.0:
            grad_norm = math.sqrt(max(ap*ap, bm*bm) + max(cp*cp, dm*dm))
        else:
            grad_norm = math.sqrt(max(am*am, bp*bp) + max(cm*cm, dp*dp))

        residual = grad_norm - 1.0
        residual_abs[j,i] = abs(residual)
        if residual > 1.0:
            clipped = 1.0
        elif residual < -1.0:
            clipped = -1.0
        else:
            clipped = residual
        pseudo_dt = cfl * min(dx[i], dy[j])
        increment[j,i] = -pseudo_dt * sign0[j,i] * clipped

    return increment, residual_abs
