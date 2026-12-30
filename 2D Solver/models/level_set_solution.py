"""2D level-set advection and reinitialization.

The transported interface satisfies
    phi_t + u*phi_x + v*phi_y = 0.

Reinitialization follows the same full-domain Hamilton-Jacobi idea used by
M2C, reduced to 2D and kept intentionally compact:
    phi_tau + S(phi0) * (|grad(phi)| - 1) = 0.
The cells immediately adjacent to the zero level set are held fixed during
pseudo-time iteration so the interface location is not moved.
"""

import numpy as np
from models.geometry_2d import get_initial_geometry, signed_distance_2d
from models.parallel_numba import numba_enabled_for_size


def _read_level_set_settings(cfg):
    background_id = int(
        cfg["initial_condition"]["default_state"]["material_id"])

    level_sets = cfg.get("space", {}).get("level_set", [])
    if level_sets:
        level_set_material_id = int(level_sets[0]["material_id"])
        reinit_cfg = dict(level_sets[0].get("reinitialization", {}))
    else:
        geometry = get_initial_geometry(cfg)
        region = cfg["initial_condition"].get("initial_vapor_region", {})
        if geometry is not None:
            level_set_material_id = int(geometry["state"]["material_id"])
        elif isinstance(region, dict) and region.get("enabled", False):
            level_set_material_id = int(region["state"]["material_id"])
        else:
            level_set_material_id = background_id
        reinit_cfg = {}

    if level_set_material_id == background_id:
        geometry = get_initial_geometry(cfg)
        region = cfg["initial_condition"].get("initial_vapor_region", {})
        if geometry is not None or (
                isinstance(region, dict) and region.get("enabled", False)):
            raise ValueError(
                "level-set material ID must differ from the background material ID.")

    reinit_cfg.setdefault("frequency", 0)
    reinit_cfg.setdefault("max_iterations", 30)
    reinit_cfg.setdefault("cfl", 0.8)
    reinit_cfg.setdefault("convergence_tolerance", 2.0e-4)

    return background_id, level_set_material_id, reinit_cfg


def initialize_phi_and_material_id_2d(x_cells, y_cells, dx, dy, cfg):
    x = np.asarray(x_cells, dtype=float)
    y = np.asarray(y_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)
    dy = np.asarray(dy, dtype=float)

    if x.ndim != 1 or y.ndim != 1 or dx.shape != x.shape or dy.shape != y.shape:
        raise ValueError(
            "initialize_phi_and_material_id_2d: inconsistent mesh arrays.")

    background_id, level_set_material_id, _reinit_cfg = _read_level_set_settings(cfg)
    materials = cfg["equations"]["materials"]
    if background_id not in materials or level_set_material_id not in materials:
        raise ValueError(
            "initialize_phi_and_material_id_2d: referenced material ID is undefined.")

    X, Y = np.meshgrid(x, y)
    material_id = np.full(X.shape, background_id, dtype=int)

    # Preferred geometric initialization.  Circle/Square geometry itself lives
    # in geometry_2d.py; the level-set solver only consumes its signed distance.
    geometry = get_initial_geometry(cfg)
    region = cfg["initial_condition"].get("initial_vapor_region", {})

    if geometry is not None:
        if isinstance(region, dict) and region.get("enabled", False):
            raise ValueError(
                "initialize_phi_and_material_id_2d: use either "
                "initial_condition.geometry or legacy initial_vapor_region, not both.")

        geometry_material_id = int(geometry["state"]["material_id"])
        if geometry_material_id != level_set_material_id:
            raise ValueError(
                "initialize_phi_and_material_id_2d: geometry material ID must "
                "match space.level_set[0].material_id.")

        phi = np.asarray(signed_distance_2d(X, Y, geometry), dtype=float)
        material_id[phi < 0.0] = level_set_material_id
        return phi, material_id

    if not (isinstance(region, dict) and region.get("enabled", False)):
        magnitude = 2.0 * max(float(np.max(dx)), float(np.max(dy)))
        return np.full(X.shape, magnitude, dtype=float), material_id

    region_material_id = int(region["state"]["material_id"])
    if region_material_id != level_set_material_id:
        raise ValueError(
            "initialize_phi_and_material_id_2d: the initial region material ID "
            "must match space.level_set[0].material_id.")

    x_left = float(region.get("x_left", x[0] - 0.5 * dx[0]))
    x_right = float(region.get("x_right", x[-1] + 0.5 * dx[-1]))
    y_bottom = float(region.get("y_bottom", y[0] - 0.5 * dy[0]))
    y_top = float(region.get("y_top", y[-1] + 0.5 * dy[-1]))

    if x_right < x_left or y_top < y_bottom:
        raise ValueError(
            "initialize_phi_and_material_id_2d: invalid initial-region bounds.")

    mask = (
        (X >= x_left) & (X <= x_right)
        & (Y >= y_bottom) & (Y <= y_top)
    )
    material_id[mask] = level_set_material_id

    domain_x0 = x[0] - 0.5 * dx[0]
    domain_x1 = x[-1] + 0.5 * dx[-1]
    domain_y0 = y[0] - 0.5 * dy[0]
    domain_y1 = y[-1] + 0.5 * dy[-1]
    tolerance = 1.0e-12 * max(
        abs(domain_x1 - domain_x0), abs(domain_y1 - domain_y0), 1.0)

    # Exact signed distance for the common shock-tube extrusion.
    if (
        abs(y_bottom - domain_y0) <= tolerance
        and abs(y_top - domain_y1) <= tolerance
        and abs(x_right - domain_x1) <= tolerance
    ):
        phi = x_left - X

    elif (
        abs(y_bottom - domain_y0) <= tolerance
        and abs(y_top - domain_y1) <= tolerance
        and abs(x_left - domain_x0) <= tolerance
    ):
        phi = X - x_right

    else:
        # Exact signed distance to an axis-aligned rectangle:
        # negative inside the level-set material, positive outside.
        outside_x = np.maximum(np.maximum(x_left - X, 0.0), X - x_right)
        outside_y = np.maximum(np.maximum(y_bottom - Y, 0.0), Y - y_top)
        outside_distance = np.hypot(outside_x, outside_y)
        inside_distance = np.minimum.reduce([
            X - x_left,
            x_right - X,
            Y - y_bottom,
            y_top - Y,
        ])
        phi = np.where(mask, -inside_distance, outside_distance)

    phi = np.where(mask, -np.abs(phi), np.abs(phi))
    return phi.astype(float), material_id


def update_material_id_from_phi(
        phi, material_id_old, background_id, level_set_material_id):
    phi = np.asarray(phi, dtype=float)
    old = np.asarray(material_id_old, dtype=int)
    if phi.shape != old.shape:
        raise ValueError("update_material_id_from_phi: shape mismatch.")

    new = old.copy()
    new[phi < 0.0] = int(level_set_material_id)
    new[phi >= 0.0] = int(background_id)
    return new


def has_interface(phi):
    phi = np.asarray(phi, dtype=float)
    if phi.ndim != 2:
        raise ValueError("has_interface: phi must be a 2D array.")

    if np.any(phi == 0.0):
        return True
    cross_x = np.any(phi[:, :-1] * phi[:, 1:] < 0.0) if phi.shape[1] > 1 else False
    cross_y = np.any(phi[:-1, :] * phi[1:, :] < 0.0) if phi.shape[0] > 1 else False
    return bool(cross_x or cross_y)


def _upwind_derivative_line(values, coords, speeds):
    values = np.asarray(values, dtype=float)
    coords = np.asarray(coords, dtype=float)
    speeds = np.asarray(speeds, dtype=float)

    if values.ndim != 1 or coords.shape != values.shape or speeds.shape != values.shape:
        raise ValueError(
            "_upwind_derivative_line: values, coords and speeds must share one 1D shape.")

    n = len(values)
    derivative = np.zeros(n, dtype=float)

    for i in range(n):
        if speeds[i] >= 0.0:
            if 2 <= i <= n - 2:
                stencil = np.array([i - 2, i - 1, i, i + 1], dtype=int)
            elif i > 0:
                derivative[i] = (
                    (values[i] - values[i - 1])
                    / (coords[i] - coords[i - 1])
                )
                continue
            else:
                derivative[i] = 0.0
                continue
        else:
            if 1 <= i <= n - 3:
                stencil = np.array([i - 1, i, i + 1, i + 2], dtype=int)
            elif i < n - 1:
                derivative[i] = (
                    (values[i + 1] - values[i])
                    / (coords[i + 1] - coords[i])
                )
                continue
            else:
                derivative[i] = 0.0
                continue

        offsets = coords[stencil] - coords[i]
        matrix = np.vstack([
            np.ones(4, dtype=float),
            offsets,
            offsets * offsets,
            offsets * offsets * offsets,
        ])
        weights = np.linalg.solve(
            matrix, np.array([0.0, 1.0, 0.0, 0.0], dtype=float))
        derivative[i] = np.dot(weights, values[stencil])

    return derivative


def compute_level_set_rhs_2d(U, phi, x_cells, y_cells, parallel_cfg=None):
    U = np.asarray(U, dtype=float)
    phi = np.asarray(phi, dtype=float)
    x = np.asarray(x_cells, dtype=float)
    y = np.asarray(y_cells, dtype=float)

    if U.ndim != 3 or U.shape[2] != 4 or phi.shape != U.shape[:2]:
        raise ValueError(
            "compute_level_set_rhs_2d: U (ny,nx,4), phi (ny,nx) required.")

    ny, nx = phi.shape
    if x.shape != (nx,) or y.shape != (ny,):
        raise ValueError(
            "compute_level_set_rhs_2d: coordinate arrays are inconsistent.")

    rho = U[..., 0]
    if np.any(rho <= 0.0):
        raise ValueError("compute_level_set_rhs_2d: density must be positive.")

    if numba_enabled_for_size(parallel_cfg, nx * ny):
        from models.numba_kernels import level_set_rhs_kernel
        rhs = level_set_rhs_kernel(U, phi, x, y)
        if not np.all(np.isfinite(rhs)):
            raise FloatingPointError(
                "compute_level_set_rhs_2d: non-finite Numba level-set RHS.")
        return rhs

    u = U[..., 1] / rho
    v = U[..., 2] / rho
    phi_x = np.zeros_like(phi)
    phi_y = np.zeros_like(phi)

    for j in range(ny):
        phi_x[j, :] = _upwind_derivative_line(phi[j, :], x, u[j, :])
    for i in range(nx):
        phi_y[:, i] = _upwind_derivative_line(phi[:, i], y, v[:, i])

    return -(u * phi_x + v * phi_y)


def _first_layer_mask(phi):
    """Cells touching a sign-changing grid edge; kept fixed in reinitialization."""
    phi = np.asarray(phi, dtype=float)
    fixed = phi == 0.0

    if phi.shape[1] > 1:
        crossing_x = phi[:, :-1] * phi[:, 1:] < 0.0
        fixed[:, :-1] |= crossing_x
        fixed[:, 1:] |= crossing_x

    if phi.shape[0] > 1:
        crossing_y = phi[:-1, :] * phi[1:, :] < 0.0
        fixed[:-1, :] |= crossing_y
        fixed[1:, :] |= crossing_y

    return fixed


def _reinitialization_increment(
        phi, sign0, fixed_mask, x_cells, y_cells, dx, dy, cfl,
        parallel_cfg=None):
    """One M2C-style first-order Godunov pseudo-time increment in 2D."""
    phi = np.asarray(phi, dtype=float)
    ny, nx = phi.shape

    if numba_enabled_for_size(parallel_cfg, nx * ny):
        from models.numba_kernels import reinit_increment_kernel
        increment, residual_abs = reinit_increment_kernel(
            phi, sign0, fixed_mask, x_cells, y_cells, dx, dy, float(cfl))
        return increment, float(np.max(residual_abs))

    increment = np.zeros_like(phi)
    max_residual = 0.0

    for j in range(ny):
        for i in range(nx):
            if fixed_mask[j, i]:
                continue

            if i > 0:
                a = (phi[j, i] - phi[j, i - 1]) / (x_cells[i] - x_cells[i - 1])
            else:
                a = 0.0

            if i < nx - 1:
                b = (phi[j, i + 1] - phi[j, i]) / (x_cells[i + 1] - x_cells[i])
            else:
                b = 0.0

            if j > 0:
                c = (phi[j, i] - phi[j - 1, i]) / (y_cells[j] - y_cells[j - 1])
            else:
                c = 0.0

            if j < ny - 1:
                d = (phi[j + 1, i] - phi[j, i]) / (y_cells[j + 1] - y_cells[j])
            else:
                d = 0.0

            ap = max(a, 0.0)
            am = min(a, 0.0)
            bp = max(b, 0.0)
            bm = min(b, 0.0)
            cp = max(c, 0.0)
            cm = min(c, 0.0)
            dp = max(d, 0.0)
            dm = min(d, 0.0)

            if phi[j, i] >= 0.0:
                grad_norm = np.sqrt(
                    max(ap * ap, bm * bm)
                    + max(cp * cp, dm * dm)
                )
            else:
                grad_norm = np.sqrt(
                    max(am * am, bp * bp)
                    + max(cm * cm, dp * dp)
                )

            local_residual = float(grad_norm - 1.0)
            max_residual = max(max_residual, abs(local_residual))

            pseudo_dt = float(cfl) * min(float(dx[i]), float(dy[j]))
            clipped_residual = np.clip(local_residual, -1.0, 1.0)
            increment[j, i] = (
                -pseudo_dt * sign0[j, i] * clipped_residual)

    return increment, max_residual


def reinitialize_level_set_2d(
        x_cells, y_cells, dx, dy, phi, reinit_cfg=None, parallel_cfg=None):
    """Reinitialize phi toward |grad(phi)|=1 without moving its zero set.

    This is a compact 2D version of M2C's full-domain reinitializer with its
    default FIXED first-layer treatment and SSP-RK3 pseudo-time integration.
    """
    x = np.asarray(x_cells, dtype=float)
    y = np.asarray(y_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)
    dy = np.asarray(dy, dtype=float)
    phi0 = np.asarray(phi, dtype=float)

    if phi0.ndim != 2:
        raise ValueError("reinitialize_level_set_2d: phi must be 2D.")
    ny, nx = phi0.shape
    if x.shape != (nx,) or dx.shape != (nx,) or y.shape != (ny,) or dy.shape != (ny,):
        raise ValueError(
            "reinitialize_level_set_2d: mesh arrays are inconsistent.")

    if not has_interface(phi0):
        return phi0.copy()

    cfg = {} if reinit_cfg is None else dict(reinit_cfg)
    max_iterations = int(cfg.get("max_iterations", 30))
    cfl = float(cfg.get("cfl", 0.8))
    tolerance = float(cfg.get("convergence_tolerance", 2.0e-4))

    if max_iterations <= 0:
        raise ValueError("reinitialize_level_set_2d: max_iterations must be positive.")
    if not (0.0 < cfl <= 1.0):
        raise ValueError("reinitialize_level_set_2d: cfl must be in (0,1].")
    if tolerance <= 0.0:
        raise ValueError(
            "reinitialize_level_set_2d: convergence_tolerance must be positive.")

    fixed_mask = _first_layer_mask(phi0)
    local_h = np.minimum(dy[:, None], dx[None, :])
    sign0 = phi0 / np.sqrt(phi0 * phi0 + local_h * local_h)

    current = phi0.copy()

    for _iteration in range(max_iterations):
        base = current.copy()

        r1, residual = _reinitialization_increment(
            base, sign0, fixed_mask, x, y, dx, dy, cfl, parallel_cfg)
        if residual < tolerance:
            break

        stage1 = base + r1
        stage1[fixed_mask] = phi0[fixed_mask]

        r2, _ = _reinitialization_increment(
            stage1, sign0, fixed_mask, x, y, dx, dy, cfl, parallel_cfg)
        stage2 = 0.75 * base + 0.25 * (stage1 + r2)
        stage2[fixed_mask] = phi0[fixed_mask]

        r3, _ = _reinitialization_increment(
            stage2, sign0, fixed_mask, x, y, dx, dy, cfl, parallel_cfg)
        current = (1.0 / 3.0) * base + (2.0 / 3.0) * (stage2 + r3)
        current[fixed_mask] = phi0[fixed_mask]

        if not np.all(np.isfinite(current)):
            raise FloatingPointError(
                "reinitialize_level_set_2d: non-finite phi encountered.")

    # The fixed first layer should prevent sign changes. Treat any sign change
    # as a solver error instead of silently creating/moving an interface.
    sign_changed = (
        ((phi0 > 0.0) & (current <= 0.0))
        | ((phi0 < 0.0) & (current >= 0.0))
    )
    if np.any(sign_changed):
        indices = np.argwhere(sign_changed)
        raise RuntimeError(
            "reinitialize_level_set_2d: reinitialization changed the level-set "
            f"sign at cell(s) {indices[:8].tolist()}.")

    return current


def level_set_solution(
        U, U_stage, phi, material_id,
        x_cells, y_cells, dx, dy,
        delta_t, step, cfg, volume_velocity_provider=None):
    method = str(
        cfg.get("multiphase", {}).get("phase_change", "Extrapolation")
    ).strip().lower()
    if method == "volume":
        # Only the level-set transport is implemented in Part 2.  The full
        # Volume Euler/sub-volume solver is intentionally still disabled.
        from models.level_set_volume_2d import advance_level_set_volume_2d
        return advance_level_set_volume_2d(
            U, U_stage, phi, material_id, x_cells, y_cells, dx, dy,
            delta_t, step, cfg, volume_velocity_provider)

    background_id, level_set_material_id, reinit_cfg = _read_level_set_settings(cfg)

    phi = np.asarray(phi, dtype=float)
    material_id = np.asarray(material_id, dtype=int)
    if not has_interface(phi):
        return phi.copy(), material_id.copy(), False

    parallel_cfg = cfg.get("parallel", {})

    r1 = compute_level_set_rhs_2d(
        U, phi, x_cells, y_cells, parallel_cfg)
    phi_stage = phi + delta_t * r1

    r2 = compute_level_set_rhs_2d(
        U_stage, phi_stage, x_cells, y_cells, parallel_cfg)
    phi_new = 0.5 * phi + 0.5 * (phi_stage + delta_t * r2)

    material_id_new = update_material_id_from_phi(
        phi_new, material_id, background_id, level_set_material_id)

    reinitialized = False
    frequency = int(reinit_cfg.get("frequency", 0))
    if frequency > 0 and step > 0 and step % frequency == 0 and has_interface(phi_new):
        phi_new = reinitialize_level_set_2d(
            x_cells, y_cells, dx, dy, phi_new, reinit_cfg, parallel_cfg)
        material_id_new = update_material_id_from_phi(
            phi_new, material_id_new, background_id, level_set_material_id)
        reinitialized = True

    return phi_new, material_id_new, reinitialized
