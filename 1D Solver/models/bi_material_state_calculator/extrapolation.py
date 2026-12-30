"""Bi-material crossed-cell update by extrapolation."""

import numpy as np
from models.eos_nasg import (conservative_to_primitive_1d,primitive_to_conservative_1d,)
from models.bi_material_cell_updates import find_crossed_cells_1d,_check_update_inputs


def _pick_upwind_neighbours_1d(i, target_material_id, crossed, material_id_new, x_cells, velocity):
    """Find immediate, non-crossed upwind neighbours of the new material."""
    number_of_cells = material_id_new.shape[0]
    neighbours = []
    weights = []

    for neighbour in (i - 1, i + 1):
        if neighbour < 0 or neighbour >= number_of_cells:
            continue
        if material_id_new[neighbour] != target_material_id:
            continue
        if crossed[neighbour]:
            continue

        distance = x_cells[i] - x_cells[neighbour]
        neighbour_velocity = velocity[neighbour]

        if distance == 0.0 or neighbour_velocity == 0.0:
            continue

        direction_to_cell = distance / abs(distance)
        velocity_direction = neighbour_velocity / abs(neighbour_velocity)
        weight = max(0.0, direction_to_cell * velocity_direction)

        if weight > 0.0:
            neighbours.append(int(neighbour))
            weights.append(weight)

    return neighbours, weights

def _update_one_cell_by_extrapolation_1d(
        i, U_candidate, U_new, material_id_old, material_id_new,
        crossed, x_cells, velocity, materials, fallback=False, quiet=False):
    """Populate one crossed cell using the existing upwind extrapolation method."""
    target_material = int(material_id_new[i])
    neighbours, weights = _pick_upwind_neighbours_1d(
        i, target_material, crossed, material_id_new, x_cells, velocity)

    if len(neighbours) == 0:
        print(
            f"Warning: no valid upwind neighbour found for crossed cell {i}. "
            f"Candidate state was retained.")
        return False

    eos = materials[target_material]
    primitive_sum = np.zeros(3, dtype=float)
    sum_weight = 0.0

    for neighbour, weight in zip(neighbours, weights):
        rho_neighbour, u_neighbour, p_neighbour, _, _ = conservative_to_primitive_1d(
            U_candidate[neighbour, :], eos)

        primitive_sum += weight * np.array(
            [rho_neighbour, u_neighbour, p_neighbour], dtype=float)
        sum_weight += weight

    rho_new, u_new, p_new = primitive_sum / sum_weight
    previous_state = U_candidate[i, :].copy()
    U_new[i, :] = primitive_to_conservative_1d(rho_new, u_new, p_new, eos)
    new_state = U_new[i, :].copy()
    
    if not quiet:
        method_text = "conservation fallback extrapolation" if fallback else "extrapolation"
        print(
        f"Material ID updated at cell {i}: "
        f"{material_id_old[i]} -> {material_id_new[i]} by {method_text}, "
        f"using neighbour(s) {neighbours}.\n"
        f"Previous state [rho, rho*u, rho*E] = {previous_state}\n"
        f"New state corrected state [rho, rho*u, rho*E] = {new_state}")

    return True

def update_cells_by_extrapolation_1d(
        U_candidate, material_id_old, material_id_new, x_cells, dx, cfg,
        cells_to_update=None, fallback=False):
    """Update crossed cells using upwind constant extrapolation."""
    U_candidate, material_id_old, material_id_new, x_cells, dx, materials = _check_update_inputs(
        U_candidate, material_id_old, material_id_new, x_cells, dx, cfg)

    crossed = find_crossed_cells_1d(material_id_old, material_id_new)
    U_new = U_candidate.copy()

    if cells_to_update is None:
        cells_to_update = crossed.copy()
    else:
        cells_to_update = np.asarray(cells_to_update, dtype=bool)
        if cells_to_update.shape != crossed.shape:
            raise ValueError("update_cells_by_extrapolation_1d: cells_to_update must have shape (N,).")
        cells_to_update = cells_to_update & crossed

    if not np.any(cells_to_update):
        return U_new, crossed

    velocity = U_candidate[:, 1] / U_candidate[:, 0]

    for i in np.where(cells_to_update)[0]:
        _update_one_cell_by_extrapolation_1d(
            i, U_candidate, U_new, material_id_old, material_id_new,
            crossed, x_cells, velocity, materials, fallback=fallback)

    return U_new, crossed
