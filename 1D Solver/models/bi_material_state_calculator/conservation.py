"""Bi-material crossed-cell update by conservation correction."""

import numpy as np
from models.bi_material_cell_updates import (
    find_crossed_cells_1d,
    _check_update_inputs,
    _conservative_state_is_valid_1d,)
from models.bi_material_state_calculator.extrapolation import _update_one_cell_by_extrapolation_1d


def _read_conservation_correction_settings(cfg, accumulated_steps):
    """Read the optional multi-time-step conservation settings from cfg."""
    multiphase_cfg = cfg.get("multiphase", {})
    conservation_cfg = multiphase_cfg.get("conservation", {})

    if not isinstance(conservation_cfg, dict):
        raise ValueError("multiphase.conservation must be a dictionary.")

    correction_time = bool(conservation_cfg.get("correction_time", False))
    time_step = conservation_cfg.get("time_step", None)

    if time_step is None:
        correction_steps = max(1, int(accumulated_steps))
    else:
        if isinstance(time_step, bool):
            raise ValueError("multiphase.conservation.time_step must be a positive integer.")
        correction_steps = int(time_step)
        if correction_steps < 1 or float(time_step) != float(correction_steps):
            raise ValueError("multiphase.conservation.time_step must be a positive integer.")

    return correction_time, correction_steps

def _check_conservation_arrays_1d(
        number_of_cells, accumulated_mismatch_steps,
        correction_reservoir, correction_steps_remaining, correction_time):
    """Check the arrays used by the multi-time-step correction."""
    if accumulated_mismatch_steps is None:
        accumulated_mismatch_steps = np.zeros(number_of_cells + 1, dtype=int)
    else:
        accumulated_mismatch_steps = np.asarray(accumulated_mismatch_steps)
        if accumulated_mismatch_steps.shape != (number_of_cells + 1,):
            raise ValueError(
                "update_cells_by_conservation_1d: accumulated_mismatch_steps must have shape (N+1,).")

    if correction_time:
        if correction_reservoir is None or correction_steps_remaining is None:
            raise ValueError(
                "update_cells_by_conservation_1d: correction reservoir arrays are required when "
                "correction_time is True.")

        correction_reservoir = np.asarray(correction_reservoir, dtype=float)
        correction_steps_remaining = np.asarray(correction_steps_remaining)

        if correction_reservoir.shape != (number_of_cells, 3):
            raise ValueError(
                "update_cells_by_conservation_1d: correction_reservoir must have shape (N,3).")
        if correction_steps_remaining.shape != (number_of_cells,):
            raise ValueError(
                "update_cells_by_conservation_1d: correction_steps_remaining must have shape (N,).")
        if np.any(correction_steps_remaining < 0):
            raise ValueError(
                "update_cells_by_conservation_1d: correction_steps_remaining cannot be negative.")

    return accumulated_mismatch_steps, correction_reservoir, correction_steps_remaining

def _apply_one_reservoir_step_1d(
        i, U_new, material_id_new, dx, materials,
        correction_reservoir, correction_steps_remaining):
    """Add one reservoir part; discard only that part if its state is invalid."""
    steps_remaining = int(correction_steps_remaining[i])
    if steps_remaining <= 0:
        return True

    correction_to_add = correction_reservoir[i, :] / steps_remaining
    corrected_state = U_new[i, :] + correction_to_add / dx[i]
    eos = materials[int(material_id_new[i])]
    
    print(f"Current density = {U_new[i, 0]}")
    print(f"Cell width = {dx[i]}")
    print(f"Mass mismatch portion = {correction_to_add[0]}")
    print(f"Density correction = {correction_to_add[0] / dx[i]}")
    print(f"Corrected density = {corrected_state[0]}")

    if not _conservative_state_is_valid_1d(corrected_state, eos):
        correction_reservoir[i, :] -= correction_to_add
        correction_steps_remaining[i] -= 1

        if correction_steps_remaining[i] == 0:
            correction_reservoir[i, :] = 0.0

        print(
            f"Warning: correction reservoir update created an invalid state at cell {i}. "
            f"Only this correction portion was discarded.\n"
            f"Discarded mismatch [mass, momentum, energy] = {correction_to_add}\n"
            f"Remaining steps = {correction_steps_remaining[i]}, "
            f"remaining mismatch = {correction_reservoir[i, :]}")
        return False

    U_new[i, :] = corrected_state
    correction_reservoir[i, :] -= correction_to_add
    correction_steps_remaining[i] -= 1

    if correction_steps_remaining[i] == 0:
        correction_reservoir[i, :] = 0.0

    print(
        f"Conservation reservoir correction applied at cell {i}: "
        f"remaining steps = {correction_steps_remaining[i]}, "
        f"remaining mismatch = {correction_reservoir[i, :]}")

    return True

def update_cells_by_conservation_1d(
        U_candidate, material_id_old, material_id_new, x_cells, dx, cfg,
        accumulated_mismatch, accumulated_mismatch_steps=None,
        correction_reservoir=None, correction_steps_remaining=None):
    """
    Add accumulated adjacent-face flux mismatch to each crossed cell.

    For cell i, face i is its left face and face i+1 is its right face. The
    accumulated mismatch has already been multiplied by the RK stage time
    weights. Unit face area is used in the current 1D code, so cell volume is dx.
    """
    U_candidate, material_id_old, material_id_new, x_cells, dx, materials = _check_update_inputs(
        U_candidate, material_id_old, material_id_new, x_cells, dx, cfg)

    accumulated_mismatch = np.asarray(accumulated_mismatch, dtype=float)
    number_of_cells = U_candidate.shape[0]
    expected_shape = (number_of_cells + 1, 3)
    if accumulated_mismatch.shape != expected_shape:
        raise ValueError(
            "update_cells_by_conservation_1d: accumulated_mismatch must have shape (N+1,3).")

    conservation_cfg = cfg.get("multiphase", {}).get("conservation", {})
    if not isinstance(conservation_cfg, dict):
        raise ValueError("multiphase.conservation must be a dictionary.")
    correction_time = bool(conservation_cfg.get("correction_time", False))

    accumulated_mismatch_steps, correction_reservoir, correction_steps_remaining = (
        _check_conservation_arrays_1d(
            number_of_cells, accumulated_mismatch_steps,
            correction_reservoir, correction_steps_remaining, correction_time))

    crossed = find_crossed_cells_1d(material_id_old, material_id_new)
    U_new = U_candidate.copy()

    if correction_time:
        active_reservoir = correction_steps_remaining > 0
        active_reservoir = active_reservoir & (~crossed)

        for i in np.where(active_reservoir)[0]:
            _apply_one_reservoir_step_1d(
                i, U_new, material_id_new, dx, materials,
                correction_reservoir, correction_steps_remaining)

    if not np.any(crossed):
        return U_new, crossed

    velocity = U_candidate[:, 1] / U_candidate[:, 0] # only if fallback to extrapolation

    for i in np.where(crossed)[0]:
        # check and adding both face as we do not know the direction of interface moevement
        mismatch_to_add = accumulated_mismatch[i, :].copy()
        mismatch_to_add += accumulated_mismatch[i + 1, :]

        mismatch_accumulation_steps = max(
            int(accumulated_mismatch_steps[i]),
            int(accumulated_mismatch_steps[i + 1]))

        # erases both adjacent face entries as soon as this cell consumes them.
        accumulated_mismatch[i, :] = 0.0
        accumulated_mismatch[i + 1, :] = 0.0
        accumulated_mismatch_steps[i] = 0
        accumulated_mismatch_steps[i + 1] = 0

        correction_available = np.any(mismatch_to_add != 0.0)
        target_material = int(material_id_new[i])
        eos = materials[target_material]

        if correction_available:
            if correction_time:
                _, correction_steps = _read_conservation_correction_settings(
                    cfg, mismatch_accumulation_steps)

                correction_reservoir[i, :] += mismatch_to_add
                correction_steps_remaining[i] = max(
                    int(correction_steps_remaining[i]), correction_steps)

                previous_state = U_candidate[i, :].copy()
                updated = _apply_one_reservoir_step_1d(
                    i, U_new, material_id_new, dx, materials,
                    correction_reservoir, correction_steps_remaining)

                if updated:
                    print(
                        f"Material ID updated at cell {i}: "
                        f"{material_id_old[i]} -> {material_id_new[i]} by conservation over time.\n"
                        f"Accumulated mismatch [mass, momentum, energy] = {mismatch_to_add}\n"
                        f"Correction time steps = {correction_steps}\n"
                        f"Previous state [rho, rho*u, rho*E] = {previous_state}\n"
                        f"New state      [rho, rho*u, rho*E] = {U_new[i, :]}")
                    continue

                print(f"Warning: conservation reservoir update failed at crossed cell {i}. "
                    f"Only this correction portion was discarded. Using extrapolation.")

            else:
                previous_state = U_candidate[i, :].copy()
                corrected_state = previous_state + mismatch_to_add / dx[i]

                if _conservative_state_is_valid_1d(corrected_state, eos):
                    U_new[i, :] = corrected_state
                    print(f"Conservation correction succeeded for cell {i}.")
                    print(
                        f"Material ID updated at cell {i}: "
                        f"{material_id_old[i]} -> {material_id_new[i]} by conservation.\n"
                        f"Accumulated mismatch [mass, momentum, energy] = {mismatch_to_add}\n"
                        f"Previous state [rho, rho*u, rho*E] = {previous_state}\n"
                        f"New state      [rho, rho*u, rho*E] = {corrected_state}")
                    continue

                print(f"Warning: conservation update created an invalid state at crossed cell {i}. "
                    f"Using extrapolation.")
        else:
            print(f"Warning: no accumulated flux mismatch was available at crossed cell {i}. "
                f"Using extrapolation.")

        _update_one_cell_by_extrapolation_1d(i, U_candidate, U_new, material_id_old, material_id_new,
            crossed, x_cells, velocity, materials, fallback=True)

    return U_new, crossed
