"""
This file advances the 1D level-set function phi that tracks the liquid-vapour interface.
The flow solver already advances the conservative Euler variables U. The interface still
needs its own equation, see zhao JFM 2024

    d(phi)/dt + u*d(phi)/dx = 0 (simple advetion equation)

with u taken directly from U

What this file does
-------------------
1. Reads the velocity from U
2. Solves the 1D level-set advection equation with the M2C third-order upwind scheme
3. Uses the same RK2 idea as the current flow solver.
4. Applies simple zero-gradient ghost-cell boundary conditions for phi.
5. Rebuilds phi into a signed-distance function in 1D when needed.
6. Updates material_id from the sign of phi.
7. Leaves swept/crossed-cell population to bi_material_cell_updates.py.

Important:
- Strictly 1D only.
- Works on nonuniform mesh and uniform mesh.
"""

import numpy as np


def initialize_phi_1d(x_cells, dx, material_id, liquid_id=0, vapour_id=1):
    """
    Build the initial phi field from the current material_id distribution.

    If both liquid and vapour are already present, phi is initialized as a
    signed-distance field. Otherwise it is set to one positive or negative
    constant value.
    """
    x_cells = np.asarray(x_cells, dtype=float) #store the coordinates of cell centers
    dx = np.asarray(dx, dtype=float) # stores the width of each cell (same sequence as above)
    material_id = np.asarray(material_id, dtype=int) # checks which material ID is in each cell (0 or 1)

    if x_cells.ndim != 1: #checks to ensure 1D, mesh and material definations
        raise ValueError("initialize_phi_1d: x_cells must be 1D.")
    if dx.ndim != 1 or dx.shape[0] != x_cells.shape[0]:
        raise ValueError("initialize_phi_1d: dx must have shape (N,).")
    if material_id.ndim != 1 or material_id.shape[0] != x_cells.shape[0]:
        raise ValueError("initialize_phi_1d: material_id must have shape (N,).")

    has_liquid = np.any(material_id == liquid_id)
    has_vapour = np.any(material_id == vapour_id)

    if has_liquid and has_vapour: #checking the true consitions
        sign_field = np.where(material_id == vapour_id, -1.0, 1.0) #assigning vapor as -1 and other/liquid as 1.0
        phi = reinitialize_level_set_1d(x_cells, dx, sign_field)
    elif has_liquid:
        phi = np.full_like(x_cells, 2.0 * np.max(dx), dtype=float)
    elif has_vapour:
        phi = np.full_like(x_cells, -2.0 * np.max(dx), dtype=float)
    else:
        phi = np.full_like(x_cells, 2.0 * np.max(dx), dtype=float)

    return phi


def level_set_solution(U, U_stage, phi, material_id, x_cells, dx,
                       delta_t, step, cfg, volume_interface_velocity_rk1=None,
                       volume_interface_velocity_rk2=None):
    """
    Advance phi by one physical time step and update material_id from sign(phi).

    This function does not change U directly.
    """
    U = np.asarray(U, dtype=float)
    U_stage = np.asarray(U_stage, dtype=float)
    phi = np.asarray(phi, dtype=float).copy()
    material_id = np.asarray(material_id, dtype=int).copy()
    x_cells = np.asarray(x_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)

    if U.ndim != 2 or U.shape[1] != 3:
        raise ValueError("level_set_solution: U must have shape (N,3).")
    if U_stage.shape != U.shape:
        raise ValueError(
            "level_set_solution: U_stage must have the same shape as U.")
    if phi.ndim != 1 or phi.shape[0] != U.shape[0]:
        raise ValueError("level_set_solution: phi must have shape (N,).")
    if material_id.ndim != 1 or material_id.shape[0] != U.shape[0]:
        raise ValueError(
            "level_set_solution: material_id must have shape (N,).")
    if x_cells.ndim != 1 or x_cells.shape[0] != U.shape[0]:
        raise ValueError(
            "level_set_solution: x_cells must have shape (N,).")
    if dx.ndim != 1 or dx.shape[0] != U.shape[0]:
        raise ValueError("level_set_solution: dx must have shape (N,).")
    if not np.isfinite(delta_t) or delta_t <= 0.0:
        raise ValueError("level_set_solution: delta_t must be > 0.")

    liquid_id, vapour_id, reinit_frequency = _read_level_set_settings(cfg)
    volume_method = (
        str(cfg.get("multiphase", {}).get("phase_change", "")).strip().lower()
        == "volume")

    # Check whether phi and material_id were already inconsistent at the
    # beginning of the physical time step. A normal interface crossing during
    # this time step does not by itself trigger reinitialization.
    new_vapour = (material_id == vapour_id) & (phi >= 0.0)
    new_liquid = (material_id == liquid_id) & (phi < 0.0)
    material_change_happened = np.any(new_vapour) or np.any(new_liquid)

    # ---------------------------------------------------------
    # RK2 update of the level-set advection equation.
    # ---------------------------------------------------------
    if has_interface(phi):
        if volume_method:
            if (volume_interface_velocity_rk1 is None
                    or volume_interface_velocity_rk2 is None):
                raise ValueError(
                    "level_set_solution: Volume method needs V* from both RK stages.")

            rhs_1 = compute_level_set_rhs_volume_1d(
                U, phi, x_cells, dx, volume_interface_velocity_rk1)
            phi_stage = phi + delta_t * rhs_1

            rhs_2 = compute_level_set_rhs_volume_1d(
                U_stage, phi_stage, x_cells, dx, volume_interface_velocity_rk2)
        else:
            rhs_1 = compute_level_set_rhs_1d(U, phi, x_cells)
            phi_stage = phi + delta_t * rhs_1

            rhs_2 = compute_level_set_rhs_1d(U_stage, phi_stage, x_cells)

        phi_new = 0.5 * phi + 0.5 * (phi_stage + delta_t * rhs_2)
    else:
        phi_new = phi.copy()

    material_id_new = update_material_id_from_phi(
        phi_new, material_id, liquid_id, vapour_id)

    # Repair an already inconsistent phi/material_id pair before
    # reinitialization. This is retained from the validated level-set path.
    if material_change_happened:
        phi_new[new_vapour] = -0.5 * dx[new_vapour]
        phi_new[new_liquid] = 0.5 * dx[new_liquid]

        for i in np.where(new_vapour)[0]:
            if i > 0 and phi_new[i - 1] >= 0.0:
                phi_new[i - 1] = min(phi_new[i - 1], 0.5 * dx[i - 1])
            if i < phi_new.shape[0] - 1 and phi_new[i + 1] >= 0.0:
                phi_new[i + 1] = min(phi_new[i + 1], 0.5 * dx[i + 1])

        for i in np.where(new_liquid)[0]:
            if i > 0 and phi_new[i - 1] <= 0.0:
                phi_new[i - 1] = max(phi_new[i - 1], -0.5 * dx[i - 1])
            if i < phi_new.shape[0] - 1 and phi_new[i + 1] <= 0.0:
                phi_new[i + 1] = max(phi_new[i + 1], -0.5 * dx[i + 1])

    # Reinitialize only for an already inconsistent phi/material_id pair or
    # according to the user-specified periodic frequency. A normal newly
    # crossed cell does not force reinitialization.
    reinitialized = False
    if has_interface(phi_new):
        if material_change_happened:
            phi_new = reinitialize_level_set_1d(x_cells, dx, phi_new)
            reinitialized = True
        elif (
                reinit_frequency > 0
                and step > 0
                and step % reinit_frequency == 0):
            phi_new = reinitialize_level_set_1d(x_cells, dx, phi_new)
            reinitialized = True

    material_id_new = update_material_id_from_phi(
        phi_new, material_id_new, liquid_id, vapour_id)

    return phi_new, material_id_new, reinitialized

def compute_level_set_rhs_1d(U, phi, x_cells):
    """
    Compute the RHS of phi_t = -u phi_x using the M2C third-order upwind
    finite-difference method on a nonuniform mesh.
    """
    U = np.asarray(U, dtype=float)
    phi = np.asarray(phi, dtype=float)
    x_cells = np.asarray(x_cells, dtype=float)

    if U.ndim != 2 or U.shape[1] != 3:
        raise ValueError("compute_level_set_rhs_1d: U must have shape (N,3).")
    if phi.ndim != 1 or phi.shape[0] != U.shape[0]:
        raise ValueError("compute_level_set_rhs_1d: phi must have shape (N,).")
    if x_cells.ndim != 1 or x_cells.shape[0] != U.shape[0]:
        raise ValueError("compute_level_set_rhs_1d: x_cells must have shape (N,).")

    rho = U[:, 0]
    if np.any(rho <= 0.0):
        raise ValueError("compute_level_set_rhs_1d: density must stay positive.")

    u = U[:, 1] / rho
    N = phi.shape[0]
    rhs = np.zeros(N, dtype=float)

    for i in range(N):
        if u[i] >= 0.0:
            if 2 <= i <= N - 2:
                stencil = np.array([i - 2, i - 1, i, i + 1], dtype=int)
            elif i > 0:
                delta_x = x_cells[i] - x_cells[i - 1]
                dphi_dx = (phi[i] - phi[i - 1]) / delta_x
                rhs[i] = -u[i] * dphi_dx
                continue
            else:
                rhs[i] = 0.0
                continue
        else:
            if 1 <= i <= N - 3:
                stencil = np.array([i - 1, i, i + 1, i + 2], dtype=int)
            elif i < N - 1:
                delta_x = x_cells[i + 1] - x_cells[i]
                dphi_dx = (phi[i + 1] - phi[i]) / delta_x
                rhs[i] = -u[i] * dphi_dx
                continue
            else:
                rhs[i] = 0.0
                continue

        offsets = x_cells[stencil] - x_cells[i]
        matrix = np.vstack([
            np.ones(4, dtype=float),
            offsets,
            offsets * offsets,
            offsets * offsets * offsets,
        ])
        weights = np.linalg.solve(
            matrix, np.array([0.0, 1.0, 0.0, 0.0], dtype=float))
        dphi_dx = np.dot(weights, phi[stencil])
        rhs[i] = -u[i] * dphi_dx

    return rhs

def compute_level_set_rhs_volume_1d(U, phi, x_cells, dx, interface_velocity):
    """
    Compute the level-set RHS with the M2C third-order upwind discretization.

    For the Volume method, use the local Euler velocity away from the material
    interface. In a narrow band around each interface, use V* from the
    bi-material Riemann solution and blend it linearly back to the local
    velocity in the neighboring cells.
    """
    U = np.asarray(U, dtype=float)
    phi = np.asarray(phi, dtype=float)
    x_cells = np.asarray(x_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)
    interface_velocity = np.asarray(interface_velocity, dtype=float)

    N = phi.shape[0]
    if U.ndim != 2 or U.shape != (N, 3):
        raise ValueError(
            "compute_level_set_rhs_volume_1d: U must have shape (N,3).")
    if x_cells.shape != (N,) or dx.shape != (N,):
        raise ValueError(
            "compute_level_set_rhs_volume_1d: x_cells and dx must have shape (N,).")
    if interface_velocity.shape != (N + 1,):
        raise ValueError(
            "compute_level_set_rhs_volume_1d: interface_velocity must have shape (N+1,).")

    rho = U[:, 0]
    if np.any(rho <= 0.0):
        raise ValueError(
            "compute_level_set_rhs_volume_1d: density must stay positive.")

    u_local = U[:, 1] / rho
    u = u_local.copy()

    x_faces = np.zeros(N + 1, dtype=float)
    x_faces[:-1] = x_cells - 0.5 * dx
    x_faces[-1] = x_cells[-1] + 0.5 * dx[-1]

    active_faces = np.where(np.isfinite(interface_velocity))[0]
    active_faces = active_faces[(active_faces > 0) & (active_faces < N)]
    interface_positions = find_zero_crossings_1d(x_cells, phi)

    if active_faces.size == 0 or interface_positions.size == 0:
        return np.zeros(N, dtype=float)

    # Keep V* in a small core around phi = 0 so the material interface still
    # moves with the Riemann velocity. Then blend back to the local cell
    # velocity over the next two cells on each side.
    core_neighbors = 5
    transition_cells = 20
    best_weight = np.zeros(N, dtype=float)
    best_interface_velocity = np.zeros(N, dtype=float)
    nearest_distance = np.full(N, np.inf, dtype=float)

    for x_gamma in interface_positions:
        nearest = active_faces[np.argmin(
            np.abs(x_faces[active_faces] - x_gamma))]
        u_star = interface_velocity[nearest]

        exact_cell = np.where(np.isclose(
            x_cells, x_gamma, rtol=0.0, atol=1.0e-14))[0]

        weights = np.zeros(N, dtype=float)

        if exact_cell.size > 0:
            center = int(exact_cell[0])
            core_left = max(center - core_neighbors, 0)
            core_right = min(center + core_neighbors, N - 1)
        else:
            right = int(np.searchsorted(x_cells, x_gamma, side="right"))
            left = right - 1

            if left < 0 or right >= N:
                continue

            core_left = max(left - core_neighbors, 0)
            core_right = min(right + core_neighbors, N - 1)

        weights[core_left:core_right + 1] = 1.0

        for layer in range(1, transition_cells + 1):
            weight = (transition_cells + 1 - layer) / (transition_cells + 1)
            left_i = core_left - layer
            right_i = core_right + layer

            if left_i >= 0:
                weights[left_i] = weight
            if right_i < N:
                weights[right_i] = weight

        # When the bands overlap, use the closest interface.
        distance = np.abs(x_cells - x_gamma)
        use_interface = (weights > 0.0) & (distance < nearest_distance)
        best_weight[use_interface] = weights[use_interface]
        best_interface_velocity[use_interface] = u_star
        nearest_distance[use_interface] = distance[use_interface]

    u = ((1.0 - best_weight) * u_local
         + best_weight * best_interface_velocity)

    rhs = np.zeros(N, dtype=float)

    for i in range(N):
        if u[i] >= 0.0:
            if 2 <= i <= N - 2:
                stencil = np.array([i - 2, i - 1, i, i + 1], dtype=int)
            elif i > 0:
                delta_x = x_cells[i] - x_cells[i - 1]
                dphi_dx = (phi[i] - phi[i - 1]) / delta_x
                rhs[i] = -u[i] * dphi_dx
                continue
            else:
                rhs[i] = 0.0
                continue
        else:
            if 1 <= i <= N - 3:
                stencil = np.array([i - 1, i, i + 1, i + 2], dtype=int)
            elif i < N - 1:
                delta_x = x_cells[i + 1] - x_cells[i]
                dphi_dx = (phi[i + 1] - phi[i]) / delta_x
                rhs[i] = -u[i] * dphi_dx
                continue
            else:
                rhs[i] = 0.0
                continue

        offsets = x_cells[stencil] - x_cells[i]
        matrix = np.vstack([
            np.ones(4, dtype=float),
            offsets,
            offsets * offsets,
            offsets * offsets * offsets,
        ])
        weights = np.linalg.solve(
            matrix, np.array([0.0, 1.0, 0.0, 0.0], dtype=float))
        dphi_dx = np.dot(weights, phi[stencil])
        rhs[i] = -u[i] * dphi_dx

    return rhs


def apply_level_set_bc_1d(phi):
    """Apply zero-gradient boundary conditions to phi using one ghost cell on each side."""
    phi = np.asarray(phi, dtype=float)
    if phi.ndim != 1:
        raise ValueError("apply_level_set_bc_1d: phi must be 1D.")

    phi_ghost = np.zeros(phi.shape[0] + 2, dtype=float)
    phi_ghost[1:-1] = phi
    phi_ghost[0] = phi[0]
    phi_ghost[-1] = phi[-1]
    return phi_ghost


def reinitialize_level_set_1d(x_cells, dx, phi):
    """
    Rebuild phi directly as a signed-distance function in 1D.
    positive phi → liquid side
    negative phi → vapour side
    zero phi     → interface
    """
    x_cells = np.asarray(x_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)
    phi = np.asarray(phi, dtype=float)

    if x_cells.ndim != 1 or dx.ndim != 1 or phi.ndim != 1:
        raise ValueError("reinitialize_level_set_1d: x_cells, dx, phi must be 1D.")
    if x_cells.shape[0] != dx.shape[0] or x_cells.shape[0] != phi.shape[0]:
        raise ValueError("reinitialize_level_set_1d: all inputs must have shape (N,).")

    interface_positions = find_zero_crossings_1d(x_cells, phi) # stores the physical locations of all interfaces
    phi_new = np.zeros_like(phi)

    if interface_positions.size == 0: # if no iterface was found
        if np.all(phi >= 0.0):
            phi_new[:] = 2.0 * np.max(dx)
        else:
            phi_new[:] = -2.0 * np.max(dx)
        return phi_new

    for i in range(phi.shape[0]): # if interface exists
        dist = np.min(np.abs(x_cells[i] - interface_positions)) # nearest position to interface
        if phi[i] < 0.0:
            phi_new[i] = -dist
        elif phi[i] > 0.0:
            phi_new[i] = dist
        else:
            phi_new[i] = 0.0 # as "material_id = np.where(phi < 0.0, vapour_id, liquid_id)", so Phi = 0 gets the liquid ID

    return phi_new


def find_zero_crossings_1d(x_cells, phi): # called after RK2 update
    """
    Detect zero crossings between neighboring cells and linearly interpolate the
    interface position(s).
    """
    x_cells = np.asarray(x_cells, dtype=float)
    phi = np.asarray(phi, dtype=float)

    if x_cells.ndim != 1 or phi.ndim != 1 or x_cells.shape[0] != phi.shape[0]:
        raise ValueError("find_zero_crossings_1d: x_cells and phi must have shape (N,).")

    interface_positions = []
    N = phi.shape[0]

    for i in range(N - 1):
        phi_i = phi[i]
        phi_ip1 = phi[i + 1]
        x_i = x_cells[i]
        x_ip1 = x_cells[i + 1]

        if phi_i == 0.0:
            interface_positions.append(x_i)
        if phi_i * phi_ip1 < 0.0:
            x_gamma = x_i + phi_i * (x_ip1 - x_i) / (phi_i - phi_ip1)
            interface_positions.append(x_gamma)

    if phi[-1] == 0.0:
        interface_positions.append(x_cells[-1])

    if len(interface_positions) == 0:
        return np.array([], dtype=float)

    interface_positions = np.array(interface_positions, dtype=float)
    interface_positions = np.unique(interface_positions)
    return interface_positions


def update_material_id_from_phi(phi, material_id_old, liquid_id=0, vapour_id=1):
    """
    Update material_id using sign(phi).
    """
    phi = np.asarray(phi, dtype=float)
    material_id_old = np.asarray(material_id_old, dtype=int)

    if phi.ndim != 1 or material_id_old.ndim != 1 or phi.shape[0] != material_id_old.shape[0]:
        raise ValueError("update_material_id_from_phi: inputs must have shape (N,).")

    material_id_new = material_id_old.copy()
    material_id_new[phi < 0.0] = vapour_id
    material_id_new[phi >= 0.0] = liquid_id # Phi = 0 is also a liquid
    return material_id_new




def has_interface(phi):
    """Return True if phi contains at least one zero crossing or exact zero."""
    phi = np.asarray(phi, dtype=float)
    if phi.ndim != 1:
        raise ValueError("has_interface: phi must be 1D.")

    if np.any(phi == 0.0):
        return True
    return np.any(phi[:-1] * phi[1:] < 0.0)


def _read_level_set_settings(cfg):
    """
    Read the liquid id, vapour id, and reinitialization frequency from cfg.
    """
    liquid_id = int(cfg["initial_condition"]["default_state"]["material_id"])
    vapour_id = 1
    reinit_frequency = 3

    if isinstance(cfg.get("space", None), dict):
        level_set_list = cfg["space"].get("level_set", None)
        if isinstance(level_set_list, list) and len(level_set_list) > 0:
            level_set_cfg = level_set_list[0]
            if isinstance(level_set_cfg, dict):
                if "material_id" in level_set_cfg:
                    vapour_id = int(level_set_cfg["material_id"])
                if "reinitialization" in level_set_cfg:
                    reinit_cfg = level_set_cfg["reinitialization"]
                    if isinstance(reinit_cfg, dict) and "frequency" in reinit_cfg:
                        reinit_frequency = int(reinit_cfg["frequency"])

    return liquid_id, vapour_id, reinit_frequency


def initialize_phi_and_material_id_1d(x_cells, dx, cfg):
    """
    Build material_id and phi at t = 0 from cfg["initial_condition"].
    """
    x_cells = np.asarray(x_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)

    if x_cells.ndim != 1:
        raise ValueError("initialize_phi_and_material_id_1d: x_cells must be 1D.")
    if dx.ndim != 1 or dx.shape[0] != x_cells.shape[0]:
        raise ValueError("initialize_phi_and_material_id_1d: dx must have shape (N,).")

    ic_cfg = cfg["initial_condition"]
    liquid_id = int(ic_cfg["default_state"]["material_id"])

    material_id = np.full(x_cells.shape[0], liquid_id, dtype=int)

    vapor_region = ic_cfg.get("initial_vapor_region", {})
    if isinstance(vapor_region, dict) and bool(vapor_region.get("enabled", False)):
        x_left = float(vapor_region["x_left"])
        x_right = float(vapor_region["x_right"])

        if x_left > x_right:
            raise ValueError("initialize_phi_and_material_id_1d: x_left must be <= x_right.")

        vapor_id = int(vapor_region["state"]["material_id"])
        mask = (x_cells >= x_left) & (x_cells <= x_right)
        material_id[mask] = vapor_id
    else:
        vapor_id = 1

    phi = initialize_phi_1d(x_cells, dx, material_id, liquid_id=liquid_id, vapour_id=vapor_id,)

    return phi, material_id