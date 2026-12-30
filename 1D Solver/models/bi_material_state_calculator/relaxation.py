"""Bi-material crossed-cell update by relaxation correction."""

import numpy as np
from models.bi_material_cell_updates import (
    find_crossed_cells_1d,
    _check_update_inputs,
    _conservative_state_is_valid_1d,)
from models.bi_material_state_calculator.extrapolation import _update_one_cell_by_extrapolation_1d


def _read_relaxation_correction_steps(cfg, accumulated_steps):
    """Read the relaxation time-step setting from cfg."""
    multiphase_cfg = cfg.get("multiphase", {})
    relaxation_cfg = multiphase_cfg.get("relaxation", {})
    if not isinstance(relaxation_cfg, dict):
        raise ValueError("multiphase.relaxation must be a dictionary.")
    time_step = relaxation_cfg.get("time_step", None)
    if time_step is None:
        correction_steps = max(1, int(accumulated_steps))
    else:
        if isinstance(time_step, bool):
            raise ValueError("multiphase.relaxation.time_step must be a positive integer.")
        correction_steps = int(time_step)
        if correction_steps < 1 or float(time_step) != float(correction_steps):
            raise ValueError("multiphase.relaxation.time_step must be a positive integer.")
    return correction_steps

def _check_relaxation_arrays_1d(
        number_of_cells, accumulated_mismatch_steps,
        correction_reservoir, correction_steps_remaining):
    """Check the arrays used by the relaxation correction."""
    if accumulated_mismatch_steps is None:
        accumulated_mismatch_steps = np.zeros(number_of_cells + 1, dtype=int)
    else:
        accumulated_mismatch_steps = np.asarray(accumulated_mismatch_steps)
        if accumulated_mismatch_steps.shape != (number_of_cells + 1,):
            raise ValueError(
                "update_cells_by_relaxation_1d: accumulated_mismatch_steps must have shape (N+1,).")
    if correction_reservoir is None or correction_steps_remaining is None:
        raise ValueError(
            "update_cells_by_relaxation_1d: correction reservoir arrays are required.")
    correction_reservoir = np.asarray(correction_reservoir, dtype=float)
    correction_steps_remaining = np.asarray(correction_steps_remaining)
    if correction_reservoir.shape != (number_of_cells, 3):
        raise ValueError(
            "update_cells_by_relaxation_1d: correction_reservoir must have shape (N,3).")
    if correction_steps_remaining.shape != (number_of_cells,):
        raise ValueError(
            "update_cells_by_relaxation_1d: correction_steps_remaining must have shape (N,).")
    if np.any(correction_steps_remaining < 0):
        raise ValueError(
            "update_cells_by_relaxation_1d: correction_steps_remaining cannot be negative.")
    return accumulated_mismatch_steps, correction_reservoir, correction_steps_remaining

def _apply_one_relaxation_step_1d(
        i, U_new, material_id_new, materials,
        correction_reservoir, correction_steps_remaining):
    """Apply one part of the remaining relaxation correction to one cell."""
    steps_remaining = int(correction_steps_remaining[i])
    if steps_remaining <= 0:
        return True
    correction_to_add = correction_reservoir[i, :] / steps_remaining
    corrected_state = U_new[i, :] + correction_to_add
    eos = materials[int(material_id_new[i])]
    if not _conservative_state_is_valid_1d(corrected_state, eos):
        correction_reservoir[i, :] -= correction_to_add
        correction_steps_remaining[i] -= 1
        if correction_steps_remaining[i] == 0:
            correction_reservoir[i, :] = 0.0
        print(
            f"Warning: relaxation correction created an invalid state at cell {i}. "
            f"Only this correction portion was discarded.\n"
            f"Discarded state correction [rho, rho*u, rho*E] = {correction_to_add}\n"
            f"Remaining steps = {correction_steps_remaining[i]}, "
            f"remaining state correction = {correction_reservoir[i, :]}")
        return False
    U_new[i, :] = corrected_state
    correction_reservoir[i, :] -= correction_to_add
    correction_steps_remaining[i] -= 1
    if correction_steps_remaining[i] == 0:
        correction_reservoir[i, :] = 0.0
    print(
        f"Relaxation correction applied at cell {i}: "
        f"remaining steps = {correction_steps_remaining[i]}, "
        f"remaining state correction = {correction_reservoir[i, :]}")
    return True

def update_cells_by_relaxation_1d(
        U_candidate, material_id_old, material_id_new, x_cells, dx, cfg,
        accumulated_mismatch, accumulated_mismatch_steps=None,
        correction_reservoir=None, correction_steps_remaining=None):
    """Update crossed cells using extrapolation followed by relaxation."""
    U_candidate, material_id_old, material_id_new, x_cells, dx, materials = _check_update_inputs(
        U_candidate, material_id_old, material_id_new, x_cells, dx, cfg)
    accumulated_mismatch = np.asarray(accumulated_mismatch, dtype=float)
    number_of_cells = U_candidate.shape[0]
    expected_shape = (number_of_cells + 1, 3)
    if accumulated_mismatch.shape != expected_shape:
        raise ValueError(
            "update_cells_by_relaxation_1d: accumulated_mismatch must have shape (N+1,3).")
    accumulated_mismatch_steps, correction_reservoir, correction_steps_remaining = (
        _check_relaxation_arrays_1d(
            number_of_cells, accumulated_mismatch_steps,
            correction_reservoir, correction_steps_remaining))
    crossed = find_crossed_cells_1d(material_id_old, material_id_new)
    U_new = U_candidate.copy()
    # Continue an existing relaxation on cells that did not cross in this step.
    active_relaxation = correction_steps_remaining > 0
    active_relaxation = active_relaxation & (~crossed)
    for i in np.where(active_relaxation)[0]:
        _apply_one_relaxation_step_1d(
            i, U_new, material_id_new, materials,
            correction_reservoir, correction_steps_remaining)
    if not np.any(crossed):
        return U_new, crossed
    velocity = U_candidate[:, 1] / U_candidate[:, 0]
    U_extrapolated = U_candidate.copy()
    for i in np.where(crossed)[0]:
        # For cell i, face i is the left face and face i+1 is the right face.
        mismatch_to_add = accumulated_mismatch[i, :].copy()
        mismatch_to_add += accumulated_mismatch[i + 1, :]
        mismatch_accumulation_steps = max(
            int(accumulated_mismatch_steps[i]),
            int(accumulated_mismatch_steps[i + 1]))
        # This crossed cell has now consumed the mismatch stored at both faces.
        accumulated_mismatch[i, :] = 0.0
        accumulated_mismatch[i + 1, :] = 0.0
        accumulated_mismatch_steps[i] = 0
        accumulated_mismatch_steps[i + 1] = 0
        correction_steps = _read_relaxation_correction_steps(
            cfg, mismatch_accumulation_steps)
        extrapolated = _update_one_cell_by_extrapolation_1d(
            i, U_candidate, U_extrapolated, material_id_old, material_id_new,
            crossed, x_cells, velocity, materials, quiet=True)
        if not extrapolated:
            print(
                f"Warning: relaxation could not build an extrapolated state at crossed cell {i}. "
                f"Candidate state was retained as the extrapolated state.")
        previous_state = U_candidate[i, :].copy()
        extrapolated_state = U_extrapolated[i, :].copy()
        # Slide definition:
        # delta_U = U_previous^(n+1) + F_loss/V - U_ex^(n+1)
        conservative_target = previous_state + mismatch_to_add / dx[i]
        delta_U = conservative_target - extrapolated_state
        # Start this time step from the extrapolated new-material state.
        U_new[i, :] = extrapolated_state
        # Keep any unfinished older correction and add the new conservation loss.
        correction_reservoir[i, :] += delta_U
        correction_steps_remaining[i] = max(
            int(correction_steps_remaining[i]), correction_steps)
        updated = _apply_one_relaxation_step_1d(
            i, U_new, material_id_new, materials,
            correction_reservoir, correction_steps_remaining)
        print(
            f"Material ID updated at cell {i}: "
            f"{material_id_old[i]} -> {material_id_new[i]} by relaxation.\n"
            f"Accumulated mismatch [mass, momentum, energy] = {mismatch_to_add}\n"
            f"Mismatch accumulation steps = {mismatch_accumulation_steps}\n"
            f"Relaxation time steps = {correction_steps}\n"
            f"Previous RK state [rho, rho*u, rho*E] = {previous_state}\n"
            f"Extrapolated state [rho, rho*u, rho*E] = {extrapolated_state}\n"
            f"Total state correction delta_U = {delta_U}\n"
            f"New state [rho, rho*u, rho*E] = {U_new[i, :]}")
        if not updated:
            print(
                f"Warning: first relaxation correction portion was not applied at crossed cell {i}. "
                f"The extrapolated state was retained for this time step.")
    return U_new, crossed
