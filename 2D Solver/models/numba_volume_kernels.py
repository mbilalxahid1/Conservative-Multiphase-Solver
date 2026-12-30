"""Optional Numba hot loops for the conservative 2D Volume method.

The Python Volume code remains the reference and fallback.  Reuse the same
NASG/Rusanov/exact-Riemann kernels as the Extrapolation solver; do not alter
the physical fluxes, the interface normal convention, or conservation signs.

Independent cell/face/segment loops are parallel.  Interface contributions
are scattered sequentially so no two threads ever update the same cut cell.
"""

import math
import numpy as np
from numba import njit, prange

from models.numba_kernels import (
    _exact_star4, _pressure_nasg, _rusanov4, _same_flux4,
    _upwind_derivative_x, _upwind_derivative_y,
)


@njit(parallel=True, cache=True)
def volume_recover_kernel(Q0, Q1, area0, area1, gamma, pc, b, q):
    ny, nx = area0.shape
    U0 = np.zeros_like(Q0)
    U1 = np.zeros_like(Q1)
    bad = np.zeros((2, ny, nx), dtype=np.uint8)
    for n in prange(ny * nx):
        j = n // nx
        i = n - j * nx
        for m in range(2):
            a = area0[j, i] if m == 0 else area1[j, i]
            if a <= 0.0:
                continue
            Q = Q0 if m == 0 else Q1
            U = U0 if m == 0 else U1
            for c in range(4):
                U[j, i, c] = Q[j, i, c] / a
            rho = U[j, i, 0]
            if not (math.isfinite(rho) and rho > 0.0):
                bad[m, j, i] = 1
                continue
            u = U[j, i, 1] / rho
            v = U[j, i, 2] / rho
            e = U[j, i, 3] / rho - 0.5 * (u * u + v * v)
            p = _pressure_nasg(rho, e, gamma[m], pc[m], b[m], q[m])
            if (not math.isfinite(p) or p + pc[m] <= 0.0
                    or 1.0 - b[m] * rho <= 0.0):
                bad[m, j, i] = 1
    return U0, U1, bad


@njit(parallel=True, cache=True)
def volume_face_kernel(U0, U1, face0, face1, gamma, pc, b, q,
                       flux_method=0, x_minus=None, x_plus=None,
                       y_minus=None, y_plus=None):
    """Extensive interior fluxes. Boundary fluxes are filled by Python BCs."""
    ny, nx = face0.shape[:2]
    Fx = np.zeros((2, ny, nx + 1, 4), dtype=np.float64)
    Fy = np.zeros((2, ny + 1, nx, 4), dtype=np.float64)
    for n in prange(2 * ny):
        m = n // ny
        j = n - m * ny
        U = U0 if m == 0 else U1
        face = face0 if m == 0 else face1
        for i in range(1, nx):
            a = face[j, i - 1, 1]  # right aperture of left cell
            if a > 0.0:
                if x_minus is None:
                    left, right = U[j, i-1], U[j, i]
                else:
                    left, right = x_minus[m,j,i], x_plus[m,j,i]
                f = _same_flux4(left, right, gamma[m], pc[m], b[m], q[m], 0, flux_method)
                for c in range(4):
                    Fx[m, j, i, c] = a * f[c]
    for n in prange(2 * (ny - 1)):
        m = n // (ny - 1)
        j = 1 + n - m * (ny - 1)
        U = U0 if m == 0 else U1
        face = face0 if m == 0 else face1
        for i in range(nx):
            a = face[j - 1, i, 3]  # top aperture of bottom cell
            if a > 0.0:
                if y_minus is None:
                    bottom, top = U[j-1, i], U[j, i]
                else:
                    bottom, top = y_minus[m,j,i], y_plus[m,j,i]
                f = _same_flux4(bottom, top, gamma[m], pc[m], b[m], q[m], 1, flux_method)
                for c in range(4):
                    Fy[m, j, i, c] = a * f[c]
    return Fx, Fy


@njit(parallel=True, cache=True)
def volume_segment_kernel(segments, internal_count, U0, U1, gamma, pc, b, q,
                          normal_mode=0, normal_star_flux_fallback=False,
                          single_interface_normal=False):
    """Select direction-split or SINGLE geometric-normal Riemann interface flux.

    With single_interface_normal=True there is exactly ONE _exact_star4 call
    per segment, in a rotated frame aligned to n_phi. There is no X/Y Riemann
    solve. Pressure work p*u_n, level-set velocity u_n*n_phi, zero mass flux.

    normal_mode=0: original Riemann velocity direction, full interface speed.
    normal_mode=1: geometric interface direction, projected interface speed.
    Momentum pressure uses the true segment geometry in both modes.
    """
    nseg = segments.shape[0]
    velocity = np.zeros((nseg, 2))
    pressure = np.zeros((nseg, 2))
    flux = np.zeros((nseg, 4))
    star0 = np.zeros((nseg, 4))
    star1 = np.zeros((nseg, 4))
    normal_pressure = np.zeros(nseg)
    star_normals = np.zeros((nseg, 2))
    star_fallback = np.zeros(nseg, dtype=np.uint8)
    # Bitmask: 1=failed X, 2=failed Y, 4=Riemann normal unavailable and
    # geometric interface normal used to solve the emergency Riemann problem.
    flux_fallback_mask = np.zeros(nseg, dtype=np.uint8)
    # Retain unrepaired X/Y solves for diagnostics, even after successful fallback.
    raw_directional_velocity = np.zeros((nseg, 2))
    raw_directional_pressure = np.zeros((nseg, 2))
    for k in prange(nseg):
        i = int(segments[k, 0])
        j = int(segments[k, 1])
        nx = segments[k, 6]
        ny = segments[k, 7]
        j0, i0, j1, i1 = j, i, j, i
        if k >= internal_count:
            x1, y1, x2, y2 = segments[k, 2:6]
            if abs(x1 - x2) < 1.e-13 * max(1.0, abs(x1), abs(x2)):
                if nx > 0.0:
                    i1 += 1
                else:
                    i0 += 1
            elif abs(y1 - y2) < 1.e-13 * max(1.0, abs(y1), abs(y2)):
                if ny > 0.0:
                    j1 += 1
                else:
                    j0 += 1
        UL = U0[j0, i0]
        UR = U1[j1, i1]
        if single_interface_normal:
            # Geometric normal is provided by the reconstructed shared level set.
            # Solve ONCE in the local normal-tangent reference frame.
            L = np.empty(4, dtype=np.float64)
            R = np.empty(4, dtype=np.float64)
            L[0], R[0] = UL[0], UR[0]
            L[1] = nx*UL[1] + ny*UL[2]
            L[2] = -ny*UL[1] + nx*UL[2]
            R[1] = nx*UR[1] + ny*UR[2]
            R[2] = -ny*UR[1] + nx*UR[2]
            L[3], R[3] = UL[3], UR[3]
            p, un, LS, RS = _exact_star4(
                L, R, gamma[0], pc[0], b[0], q[0],
                gamma[1], pc[1], b[1], q[1], 0)
            normal_pressure[k] = p
            star_normals[k, 0], star_normals[k, 1] = nx, ny
            star0[k, 0] = LS[0]
            star0[k, 1] = nx*LS[1] - ny*LS[2]
            star0[k, 2] = ny*LS[1] + nx*LS[2]
            star0[k, 3] = LS[3]
            star1[k, 0] = RS[0]
            star1[k, 1] = nx*RS[1] - ny*RS[2]
            star1[k, 2] = ny*RS[1] + nx*RS[2]
            star1[k, 3] = RS[3]
            pressure[k, 0], pressure[k, 1] = p, p
            velocity[k, 0], velocity[k, 1] = un*nx, un*ny
            flux[k, 0] = 0.0
            flux[k, 1] = p*nx
            flux[k, 2] = p*ny
            flux[k, 3] = p*un
            # Not computed: independent Cartesian star states.
            raw_directional_velocity[k, 0] = np.nan
            raw_directional_velocity[k, 1] = np.nan
            raw_directional_pressure[k, 0] = np.nan
            raw_directional_pressure[k, 1] = np.nan
            continue
        # Solve coordinate-direction Riemann problems with orientation-aware
        # left/right state ordering. Their flux formula is unchanged.
        if abs(nx) >= 1.e-12:
            if nx > 0.0:
                p, speed, _, _ = _exact_star4(
                    UL, UR, gamma[0], pc[0], b[0], q[0],
                    gamma[1], pc[1], b[1], q[1], 0)
            else:
                p, speed, _, _ = _exact_star4(
                    UR, UL, gamma[1], pc[1], b[1], q[1],
                    gamma[0], pc[0], b[0], q[0], 0)
            pressure[k, 0] = p
            velocity[k, 0] = speed
        if abs(ny) >= 1.e-12:
            if ny > 0.0:
                p, speed, _, _ = _exact_star4(
                    UL, UR, gamma[0], pc[0], b[0], q[0],
                    gamma[1], pc[1], b[1], q[1], 1)
            else:
                p, speed, _, _ = _exact_star4(
                    UR, UL, gamma[1], pc[1], b[1], q[1],
                    gamma[0], pc[0], b[0], q[0], 1)
            pressure[k, 1] = p
            velocity[k, 1] = speed
        if abs(nx) < 1.e-12:
            pressure[k, 0] = pressure[k, 1]
        if abs(ny) < 1.e-12:
            pressure[k, 1] = pressure[k, 0]
        raw_directional_velocity[k, 0] = velocity[k, 0]
        raw_directional_velocity[k, 1] = velocity[k, 1]
        raw_directional_pressure[k, 0] = pressure[k, 0]
        raw_directional_pressure[k, 1] = pressure[k, 1]
        failed_axes = 0
        if not (math.isfinite(pressure[k, 0]) and math.isfinite(velocity[k, 0])):
            failed_axes |= 1
        if not (math.isfinite(pressure[k, 1]) and math.isfinite(velocity[k, 1])):
            failed_axes |= 2
        px, py = pressure[k]
        ux, vy = velocity[k]
        flux[k, 1] = px * nx
        flux[k, 2] = py * ny
        sx, sy = nx, ny
        if normal_mode == 0:
            # Original hard-coded Riemann velocity direction (unchanged).
            magnitude = math.hypot(ux, vy)
            if math.isfinite(magnitude) and magnitude > 1.0e-12:
                sx = ux / magnitude
                sy = vy / magnitude
                if sx * nx + sy * ny < 0.0:
                    sx, sy = -sx, -sy
            else:
                # Includes failed directional velocities: n_R cannot be
                # determined reliably; use the geometric normal for the
                # *emergency* solve and mark this diagnostic distinction.
                star_fallback[k] = 1
            flux[k, 3] = px * ux * nx + py * vy * ny
        else:
            # Keep geometric momentum projections; use the SAME interface
            # normal-speed projection for pressure work and level-set motion.
            un = ux * nx + vy * ny
            projected_ux, projected_vy = un * nx, un * ny
            flux[k, 3] = px * projected_ux * nx + py * projected_vy * ny
        star_normals[k, 0] = sx
        star_normals[k, 1] = sy

        # Rotate conservative momentum along the Riemann velocity direction.
        L = np.empty(4, dtype=np.float64)
        R = np.empty(4, dtype=np.float64)
        L[0], R[0] = UL[0], UR[0]
        L[1] = sx * UL[1] + sy * UL[2]
        L[2] = -sy * UL[1] + sx * UL[2]
        R[1] = sx * UR[1] + sy * UR[2]
        R[2] = -sy * UR[1] + sx * UR[2]
        L[3], R[3] = UL[3], UR[3]
        p, vn, LS, RS = _exact_star4(
            L, R, gamma[0], pc[0], b[0], q[0],
            gamma[1], pc[1], b[1], q[1], 0)
        normal_pressure[k] = p
        star0[k, 0] = LS[0]
        star0[k, 1] = sx * LS[1] - sy * LS[2]
        star0[k, 2] = sy * LS[1] + sx * LS[2]
        star0[k, 3] = LS[3]
        star1[k, 0] = RS[0]
        star1[k, 1] = sx * RS[1] - sy * RS[2]
        star1[k, 2] = sy * RS[1] + sx * RS[2]
        star1[k, 3] = RS[3]

        # LAST-RESORT FLUX PATH, performed inside the segment kernel, BEFORE
        # the Python timestep retry/halving machinery sees a failed segment.
        # Do not change valid original X/Y fluxes or level-set velocities.
        # A one-normal-pressure interface flux is finite/conservative if the
        # rotated Riemann solution is admissible and finite. Mass flux = 0.
        if normal_star_flux_fallback and failed_axes:
            valid = (math.isfinite(p) and math.isfinite(vn) and
                     p + pc[0] > 0.0 and p + pc[1] > 0.0)
            for c in range(4):
                valid = (valid and math.isfinite(star0[k, c])
                         and math.isfinite(star1[k, c]))
            if valid:
                mask = failed_axes
                if normal_mode == 0 and star_fallback[k]:
                    mask |= 4
                flux_fallback_mask[k] = mask
                velocity[k, 0], velocity[k, 1] = vn * sx, vn * sy
                pressure[k, 0], pressure[k, 1] = p, p
                flux[k, 0] = 0.0
                flux[k, 1] = p * nx
                flux[k, 2] = p * ny
                flux[k, 3] = p * vn * (sx * nx + sy * ny)
    return (velocity, pressure, flux, star0, star1, normal_pressure,
            star_normals, star_fallback, flux_fallback_mask,
            raw_directional_velocity, raw_directional_pressure)


@njit(parallel=True, cache=True)
def volume_residual_kernel(Fx, Fy, segments, G, internal_count):
    """Shared faces in parallel; interface scatter serial (no data races)."""
    ny, nx = Fx.shape[1], Fy.shape[2]
    R = np.empty((2, ny, nx, 4))
    for n in prange(2 * ny * nx):
        m = n // (ny * nx)
        j = (n // nx) % ny
        i = n % nx
        for c in range(4):
            R[m, j, i, c] = (Fx[m, j, i, c] - Fx[m, j, i+1, c]
                             + Fy[m, j, i, c] - Fy[m, j+1, i, c])
    for k in range(len(segments)):
        i = int(segments[k, 0])
        j = int(segments[k, 1])
        j0, i0, j1, i1 = j, i, j, i
        if k >= internal_count:
            x1, y1, x2, y2 = segments[k, 2:6]
            nx, ny0 = segments[k, 6:8]
            if abs(x1-x2) < 1.e-13 * max(1.0, abs(x1), abs(x2)):
                if nx > 0.0:
                    i1 += 1
                else:
                    i0 += 1
            else:
                if ny0 > 0.0:
                    j1 += 1
                else:
                    j0 += 1
        for c in range(4):
            val = segments[k, 8] * G[k, c]
            R[0, j0, i0, c] -= val
            R[1, j1, i1, c] += val
    return R[0], R[1]


@njit(parallel=True, cache=True)
def volume_speed_extension_kernel(x, y, dx, dy, segments, stars,
                                  riemann_normals, core_cells, transition_cells):
    """Extended Riemann-normal speed; one nearest segment per cell.

    n_R has already been oriented consistently for BOTH the extra Riemann
    state and the level-set field. The weighted velocity S*n_R equals the
    original (u*,v*) whenever the direction is defined.
    """
    ny, nx = len(y), len(x)
    nearest = np.full((ny, nx), -1, dtype=np.int64)
    speed = np.zeros((ny, nx))
    weight = np.zeros((ny, nx))
    band = core_cells + transition_cells
    radius = band * max(np.max(dx), np.max(dy))
    for n in prange(ny*nx):
        j = n // nx
        i = n-j*nx
        xx, yy = x[i], y[j]
        nearest_d2 = math.inf
        nearest_id = -1
        h_nearest = 1.0
        for k in range(len(segments)):
            x1, y1, x2, y2 = segments[k, 2:6]
            if (xx < min(x1, x2)-radius or xx > max(x1, x2)+radius
                    or yy < min(y1,y2)-radius or yy > max(y1,y2)+radius):
                continue
            tx, ty = x2-x1, y2-y1
            length2 = tx*tx+ty*ty
            if length2 <= 0.0:
                continue
            t = ((xx-x1)*tx+(yy-y1)*ty)/length2
            t = min(1.0,max(0.0,t))
            d2 = (xx-x1-t*tx)**2+(yy-y1-t*ty)**2
            rx, ry = riemann_normals[k, 0], riemann_normals[k, 1]
            h = 1.0/math.hypot(rx/dx[i], ry/dy[j])
            if (d2 <= (band*h)**2
                    and d2 < nearest_d2-1.0e-12*h*h):
                nearest_d2 = d2
                nearest_id = k
                h_nearest = h
        nearest[j,i] = nearest_id
        if nearest_id >= 0:
            k = nearest_id
            speed[j,i] = (riemann_normals[k,0]*stars[k,0]
                          + riemann_normals[k,1]*stars[k,1])
            d_units = math.sqrt(nearest_d2)/h_nearest
            if transition_cells == 0:
                weight[j,i] = 1.0 if d_units <= core_cells else 0.0
            else:
                weight[j,i] = max(0.0,min(1.0,
                    (core_cells+transition_cells-d_units)/transition_cells))
    return speed, weight, nearest


@njit(cache=True, inline="always")
def _upwind1_derivative_x(phi, x, speed, j, i):
    """First-order upwind derivative; zero-slope at missing inflow boundary."""
    if speed >= 0.0:
        if i == 0:
            return 0.0
        return (phi[j, i] - phi[j, i-1]) / (x[i] - x[i-1])
    if i == phi.shape[1]-1:
        return 0.0
    return (phi[j, i+1] - phi[j, i]) / (x[i+1] - x[i])


@njit(cache=True, inline="always")
def _upwind1_derivative_y(phi, y, speed, j, i):
    """First-order upwind derivative; zero-slope at missing inflow boundary."""
    if speed >= 0.0:
        if j == 0:
            return 0.0
        return (phi[j, i] - phi[j-1, i]) / (y[j] - y[j-1])
    if j == phi.shape[0]-1:
        return 0.0
    return (phi[j+1, i] - phi[j, i]) / (y[j+1] - y[j])


@njit(cache=True, inline="always")
def _eno2_dd_x(phi, x, j, a, b, c):
    d_ab = (phi[j, b] - phi[j, a]) / (x[b] - x[a])
    d_bc = (phi[j, c] - phi[j, b]) / (x[c] - x[b])
    return (d_bc - d_ab) / (x[c] - x[a])


@njit(cache=True, inline="always")
def _eno2_dd_y(phi, y, i, a, b, c):
    d_ab = (phi[b, i] - phi[a, i]) / (y[b] - y[a])
    d_bc = (phi[c, i] - phi[b, i]) / (y[c] - y[b])
    return (d_bc - d_ab) / (y[c] - y[a])


@njit(cache=True, inline="always")
def _eno2_derivative_x(phi, x, speed, j, i):
    nx = phi.shape[1]
    if speed >= 0.0:
        if i == 0:
            return 0.0
        if nx < 3:
            return (phi[j, i] - phi[j, i - 1]) / (x[i] - x[i - 1])
        if i == nx - 1:
            a, b, c = i - 2, i - 1, i
        elif i == 1:
            a, b, c = i - 1, i, i + 1
        elif abs(_eno2_dd_x(phi, x, j, i - 2, i - 1, i)) <= abs(
                _eno2_dd_x(phi, x, j, i - 1, i, i + 1)):
            a, b, c = i - 2, i - 1, i
        else:
            a, b, c = i - 1, i, i + 1
    else:
        if i == nx - 1:
            return 0.0
        if nx < 3:
            return (phi[j, i + 1] - phi[j, i]) / (x[i + 1] - x[i])
        if i == 0:
            a, b, c = i, i + 1, i + 2
        elif i == nx - 2:
            a, b, c = i - 1, i, i + 1
        elif abs(_eno2_dd_x(phi, x, j, i - 1, i, i + 1)) <= abs(
                _eno2_dd_x(phi, x, j, i, i + 1, i + 2)):
            a, b, c = i - 1, i, i + 1
        else:
            a, b, c = i, i + 1, i + 2
    d_ab = (phi[j, b] - phi[j, a]) / (x[b] - x[a])
    d2 = _eno2_dd_x(phi, x, j, a, b, c)
    return d_ab + d2 * (2.0 * x[i] - x[a] - x[b])


@njit(cache=True, inline="always")
def _eno2_derivative_y(phi, y, speed, j, i):
    ny = phi.shape[0]
    if speed >= 0.0:
        if j == 0:
            return 0.0
        if ny < 3:
            return (phi[j, i] - phi[j - 1, i]) / (y[j] - y[j - 1])
        if j == ny - 1:
            a, b, c = j - 2, j - 1, j
        elif j == 1:
            a, b, c = j - 1, j, j + 1
        elif abs(_eno2_dd_y(phi, y, i, j - 2, j - 1, j)) <= abs(
                _eno2_dd_y(phi, y, i, j - 1, j, j + 1)):
            a, b, c = j - 2, j - 1, j
        else:
            a, b, c = j - 1, j, j + 1
    else:
        if j == ny - 1:
            return 0.0
        if ny < 3:
            return (phi[j + 1, i] - phi[j, i]) / (y[j + 1] - y[j])
        if j == 0:
            a, b, c = j, j + 1, j + 2
        elif j == ny - 2:
            a, b, c = j - 1, j, j + 1
        elif abs(_eno2_dd_y(phi, y, i, j - 1, j, j + 1)) <= abs(
                _eno2_dd_y(phi, y, i, j, j + 1, j + 2)):
            a, b, c = j - 1, j, j + 1
        else:
            a, b, c = j, j + 1, j + 2
    d_ab = (phi[b, i] - phi[a, i]) / (y[b] - y[a])
    d2 = _eno2_dd_y(phi, y, i, a, b, c)
    return d_ab + d2 * (2.0 * y[j] - y[a] - y[b])


@njit(parallel=True, cache=True)
def volume_levelset_rhs_kernel(phi, x, y, u, v, use_eno2=False,
                               use_first_order=False):
    """Numba Riemann-velocity Volume RHS: upwind1, ENO2, or upwind3.

    Original five-argument call still selects upwind3; the sixth argument
    ``use_eno2=True`` still selects ENO2.  The optional seventh argument
    ``use_first_order=True`` selects first-order upwind.  Callers should
    never activate both selection flags.
    """
    ny, nx = phi.shape
    rhs = np.empty_like(phi)
    for n in prange(ny*nx):
        j = n // nx
        i = n-j*nx
        if use_first_order:
            derivative_x = _upwind1_derivative_x(phi, x, u[j,i], j, i)
            derivative_y = _upwind1_derivative_y(phi, y, v[j,i], j, i)
        elif use_eno2:
            derivative_x = _eno2_derivative_x(phi, x, u[j,i], j, i)
            derivative_y = _eno2_derivative_y(phi, y, v[j,i], j, i)
        else:
            derivative_x = _upwind_derivative_x(phi, x, u[j,i], j, i)
            derivative_y = _upwind_derivative_y(phi, y, v[j,i], j, i)
        rhs[j,i] = -(u[j,i] * derivative_x + v[j,i] * derivative_y)
    return rhs
