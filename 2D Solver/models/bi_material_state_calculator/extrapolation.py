"""2D constant extrapolation into cells crossed by the material interface.

The primary update follows the M2C extrapolation idea in 2D:
- examine the full 3x3 neighborhood (8 surrounding cells),
- use only cells that already belong to the new material and did not change ID,
- for Upwind extrapolation, weight with the directional cosine between the
  neighbor velocity and the direction from the neighbor to the crossed cell.

If the primary pass leaves a cell unresolved, a clearly separated second pass
mirrors M2C's unresolved-node repair: first retry upwind using valid resolved
neighbors, then use inverse-distance averaging. If the cell is still unresolved,
search progressively wider neighborhoods (up to 10 layers) for a valid density,
while retaining the crossed cell's current velocity and pressure.
"""

import numpy as np

from models.eos_nasg import (
    conservative_to_primitive_2d,
    primitive_to_conservative_2d,
)
from models.bi_material_cell_updates import (
    find_crossed_cells_2d,
    _check_update_inputs,
)


def _neighbor_indices(j, i, ny, nx):
    for jj in range(max(0, j - 1), min(ny, j + 2)):
        for ii in range(max(0, i - 1), min(nx, i + 2)):
            if jj == j and ii == i:
                continue
            yield jj, ii


def _primitive_state(U_state, eos):
    rho, u, v, p, _e, _T = conservative_to_primitive_2d(U_state, eos)
    return np.array([rho, u, v, p], dtype=float)


def _distance_and_direction(j, i, jj, ii, x_cells, y_cells):
    rx = float(x_cells[i] - x_cells[ii])
    ry = float(y_cells[j] - y_cells[jj])
    distance = float(np.hypot(rx, ry))
    if distance <= 0.0:
        return 0.0, 0.0, 0.0
    return distance, rx / distance, ry / distance


def _primary_weight(
        direction_mode, j, i, jj, ii, x_cells, y_cells,
        velocity_u, velocity_v):
    distance, rhat_x, rhat_y = _distance_and_direction(
        j, i, jj, ii, x_cells, y_cells)
    if distance <= 0.0:
        return 0.0

    if direction_mode == "all":
        return 1.0 / distance

    speed = float(np.hypot(velocity_u[jj, ii], velocity_v[jj, ii]))
    if speed <= 0.0:
        return 0.0

    vhat_x = float(velocity_u[jj, ii]) / speed
    vhat_y = float(velocity_v[jj, ii]) / speed
    return max(0.0, rhat_x * vhat_x + rhat_y * vhat_y)


def _weighted_primitive_average(
        donor_states, donor_weights, target_eos):
    if not donor_states:
        return None

    total_weight = float(np.sum(donor_weights))
    if total_weight <= 0.0:
        return None

    primitive_sum = np.zeros(4, dtype=float)
    for state, weight in zip(donor_states, donor_weights):
        primitive_sum += float(weight) * _primitive_state(state, target_eos)
    return primitive_sum / total_weight


def _primary_update_cell(
        j, i, U_candidate, old, new, crossed,
        x_cells, y_cells, velocity_u, velocity_v,
        materials, direction_mode):
    ny, nx = old.shape
    target = int(new[j, i])
    eos = materials[target]
    donor_states = []
    donor_weights = []
    donors = []

    for jj, ii in _neighbor_indices(j, i, ny, nx):
        if int(new[jj, ii]) != target:
            continue
        if crossed[jj, ii]:
            continue

        weight = _primary_weight(
            direction_mode, j, i, jj, ii,
            x_cells, y_cells, velocity_u, velocity_v)
        if weight <= 0.0:
            continue

        donor_states.append(U_candidate[jj, ii])
        donor_weights.append(weight)
        donors.append((jj, ii))

    primitive = _weighted_primitive_average(
        donor_states, donor_weights, eos)
    if primitive is None:
        return None, []

    rho, u, v, p = primitive
    return primitive_to_conservative_2d(rho, u, v, p, eos), donors


def _repair_unresolved_cell(
        j, i, U_resolved, new, unresolved_set,
        x_cells, y_cells, materials, direction_mode):
    """M2C-style local second attempt for an unresolved crossed cell."""
    ny, nx = new.shape
    target = int(new[j, i])
    eos = materials[target]

    # First retry upwind using valid local neighbors that are not themselves
    # unresolved. Successfully resolved crossed cells may now be donors.
    donor_states = []
    donor_weights = []
    donors = []
    for jj, ii in _neighbor_indices(j, i, ny, nx):
        if int(new[jj, ii]) != target or (jj, ii) in unresolved_set:
            continue

        distance, rhat_x, rhat_y = _distance_and_direction(
            j, i, jj, ii, x_cells, y_cells)
        if distance <= 0.0:
            continue

        rho = float(U_resolved[jj, ii, 0])
        u = float(U_resolved[jj, ii, 1] / rho)
        v = float(U_resolved[jj, ii, 2] / rho)
        speed = float(np.hypot(u, v))
        if speed > 0.0:
            weight = max(0.0, rhat_x * u / speed + rhat_y * v / speed)
        else:
            weight = 0.0

        if direction_mode == "upwind" and weight > 0.0:
            donor_states.append(U_resolved[jj, ii])
            donor_weights.append(weight)
            donors.append((jj, ii))

    if donor_states:
        primitive = _weighted_primitive_average(
            donor_states, donor_weights, eos)
        rho, u, v, p = primitive
        return primitive_to_conservative_2d(rho, u, v, p, eos), donors, "upwind-retry"

    # M2C's second local fallback: inverse-distance averaging without enforcing
    # upwinding. This remains local to the immediate 3x3 neighborhood.
    donor_states = []
    donor_weights = []
    donors = []
    for jj, ii in _neighbor_indices(j, i, ny, nx):
        if int(new[jj, ii]) != target or (jj, ii) in unresolved_set:
            continue

        distance, _rhat_x, _rhat_y = _distance_and_direction(
            j, i, jj, ii, x_cells, y_cells)
        if distance <= 0.0:
            continue

        donor_states.append(U_resolved[jj, ii])
        donor_weights.append(1.0 / distance)
        donors.append((jj, ii))

    primitive = _weighted_primitive_average(
        donor_states, donor_weights, eos)
    if primitive is None:
        return None, [], "unresolved"

    rho, u, v, p = primitive
    return primitive_to_conservative_2d(rho, u, v, p, eos), donors, "inverse-distance-retry"


def _density_fallback_cell(
        j, i, U_resolved, old, new, unresolved_set,
        x_cells, y_cells, materials):
    """M2C-style last-resort density search for an unresolved crossed cell."""
    ny, nx = new.shape
    target = int(new[j, i])
    max_layer = 10

    for layer in range(1, max_layer + 1):
        density_sum = 0.0
        weight_sum = 0.0
        donors = []

        j0 = max(0, j - layer)
        j1 = min(ny, j + layer + 1)
        i0 = max(0, i - layer)
        i1 = min(nx, i + layer + 1)

        for jj in range(j0, j1):
            for ii in range(i0, i1):
                if jj == j and ii == i:
                    continue
                if int(new[jj, ii]) != target:
                    continue
                if (jj, ii) in unresolved_set:
                    continue

                distance, _rhat_x, _rhat_y = _distance_and_direction(
                    j, i, jj, ii, x_cells, y_cells)
                if distance <= 0.0:
                    continue

                weight = 1.0 / distance
                density_sum += weight * float(U_resolved[jj, ii, 0])
                weight_sum += weight
                donors.append((jj, ii))

        if weight_sum <= 0.0:
            continue

        rho_new = density_sum / weight_sum

        # M2C keeps the pressure and velocity already present at the crossed
        # cell and only replaces its density in this last-resort treatment.
        old_eos = materials[int(old[j, i])]
        _rho_old, u, v, p, _e, _T = conservative_to_primitive_2d(
            U_resolved[j, i], old_eos)

        state = primitive_to_conservative_2d(
            rho_new, u, v, p, materials[target])
        return state, donors, layer

    return None, [], max_layer


def update_cells_by_extrapolation_2d(
        U_candidate, material_id_old, material_id_new,
        x_cells, y_cells, dx, dy, cfg):
    U, old, new, x, y, _dx, _dy, materials = _check_update_inputs(
        U_candidate, material_id_old, material_id_new,
        x_cells, y_cells, dx, dy, cfg)

    crossed = find_crossed_cells_2d(old, new)
    out = U.copy()
    if not np.any(crossed):
        return out, crossed

    direction_mode = str(
        cfg.get("multiphase", {}).get("phase_change_direction", "Upwind")
    ).strip().lower()
    if direction_mode not in ("upwind", "all"):
        raise ValueError(
            "multiphase.phase_change_direction must be 'Upwind' or 'All'.")

    rho = U[..., 0]
    velocity_u = U[..., 1] / rho
    velocity_v = U[..., 2] / rho

    unresolved = []

    # ------------------------------------------------------------------
    # Primary M2C-style extrapolation pass.
    # ------------------------------------------------------------------
    for j, i in np.argwhere(crossed):
        state, donors = _primary_update_cell(
            int(j), int(i), U, old, new, crossed,
            x, y, velocity_u, velocity_v,
            materials, direction_mode)

        if state is None:
            unresolved.append((int(j), int(i)))
            continue

        out[j, i] = state
        print(
            f"Material ID updated at cell (j={j}, i={i}): "
            f"{old[j,i]} -> {new[j,i]} by {direction_mode} extrapolation, "
            f"using {donors}.")

    if not unresolved:
        return out, crossed

    print(
        f"Warning: {len(unresolved)} crossed cell(s) were unresolved by the "
        "primary extrapolation pass; applying the local second-attempt repair.")

    # ------------------------------------------------------------------
    # Explicit unresolved-cell repair, followed by M2C's last-resort
    # density-only search with progressively wider neighborhoods.
    # ------------------------------------------------------------------
    unresolved_set = set(unresolved)
    still_unresolved = []

    for j, i in unresolved:
        state, donors, mode = _repair_unresolved_cell(
            j, i, out, new, unresolved_set,
            x, y, materials, direction_mode)

        if state is None:
            still_unresolved.append((j, i))
            continue

        out[j, i] = state
        print(
            f"Material ID updated at cell (j={j}, i={i}): "
            f"{old[j,i]} -> {new[j,i]} by {mode}, using {donors}.")

    if still_unresolved:
        print(
            f"Warning: {len(still_unresolved)} crossed cell(s) remain "
            "unresolved locally; applying the M2C-style wider density search.")

        final_unresolved = []
        for j, i in still_unresolved:
            state, donors, layer = _density_fallback_cell(
                j, i, out, old, new, unresolved_set,
                x, y, materials)

            if state is None:
                final_unresolved.append((j, i))
                continue

            out[j, i] = state
            print(
                f"Material ID updated at cell (j={j}, i={i}): "
                f"{old[j,i]} -> {new[j,i]} by density fallback "
                f"at layer {layer}, using {donors}.")

        if final_unresolved:
            raise RuntimeError(
                "update_cells_by_extrapolation_2d: unable to populate crossed "
                f"cell(s) {final_unresolved}. No valid target-material "
                "density donor was found within 10 cell layers.")

    return out, crossed
