"""
Common functions for bi-material cell updates.

The update method is selected in the case file with

    cfg["multiphase"]["phase_change"]

The individual Extrapolation, Conservation, Relaxation or Volume state-update
methods are kept separately in models/bi_material_state_calculator/.
"""

import numpy as np
from models.eos_nasg import p_of_rho_e


def initialize_interfacial_flux_mismatch_1d(number_of_cells):
    """Create array used to accumulate flux mismatch."""
    number_of_cells = int(number_of_cells)
    if number_of_cells < 1:
        raise ValueError("initialize_interfacial_flux_mismatch_1d: number_of_cells must be positive.")
    return np.zeros((number_of_cells + 1, 3), dtype=float)

def initialize_interfacial_flux_mismatch_steps_1d(number_of_cells):
    """Create array used to count physical time steps of mismatch accumulation."""
    number_of_cells = int(number_of_cells)
    if number_of_cells < 1:
        raise ValueError(
            "initialize_interfacial_flux_mismatch_steps_1d: number_of_cells must be positive.")
    return np.zeros(number_of_cells + 1, dtype=int)

def initialize_correction_reservoir_1d(number_of_cells):
    """Create the cell correction reservoir and its remaining-step counter."""
    number_of_cells = int(number_of_cells)
    if number_of_cells < 1:
        raise ValueError(
            "initialize_correction_reservoir_1d: number_of_cells must be positive.")

    correction_reservoir = np.zeros((number_of_cells, 3), dtype=float)
    correction_steps_remaining = np.zeros(number_of_cells, dtype=int)
    return correction_reservoir, correction_steps_remaining

def accumulate_interfacial_flux_mismatch_1d(accumulated_mismatch, stage_mismatch, delta_t_weight):
    """Add one Runge-Kutta stage contribution to the mismatch."""
    accumulated_mismatch = np.asarray(accumulated_mismatch, dtype=float)
    stage_mismatch = np.asarray(stage_mismatch, dtype=float)
    delta_t_weight = float(delta_t_weight)

    if accumulated_mismatch.ndim != 2 or accumulated_mismatch.shape[1] != 3:
        raise ValueError(
            "accumulate_interfacial_flux_mismatch_1d: accumulated_mismatch must have shape (N+1,3).")
    if stage_mismatch.shape != accumulated_mismatch.shape:
        raise ValueError(
            "accumulate_interfacial_flux_mismatch_1d: stage_mismatch must have the same shape.")
    if not np.isfinite(delta_t_weight) or delta_t_weight < 0.0:
        raise ValueError(
            "accumulate_interfacial_flux_mismatch_1d: delta_t_weight must be finite and non-negative.")

    accumulated_mismatch += delta_t_weight * stage_mismatch

def accumulate_interfacial_flux_mismatch_steps_1d(
        accumulated_steps, stage_mismatch_rk1, stage_mismatch_rk2):
    """Count 1 physical step at each face where mismatch was calculated for both stages."""
    accumulated_steps = np.asarray(accumulated_steps)
    stage_mismatch_rk1 = np.asarray(stage_mismatch_rk1, dtype=float)
    stage_mismatch_rk2 = np.asarray(stage_mismatch_rk2, dtype=float)

    if accumulated_steps.ndim != 1:
        raise ValueError(
            "accumulate_interfacial_flux_mismatch_steps_1d: accumulated_steps must have shape (N+1,).")
    if stage_mismatch_rk1.shape != (accumulated_steps.shape[0], 3):
        raise ValueError(
            "accumulate_interfacial_flux_mismatch_steps_1d: RK1 mismatch must have shape (N+1,3).")
    if stage_mismatch_rk2.shape != stage_mismatch_rk1.shape:
        raise ValueError(
            "accumulate_interfacial_flux_mismatch_steps_1d: RK2 mismatch must have shape (N+1,3).")

    active_rk1 = np.any(stage_mismatch_rk1 != 0.0, axis=1) # check if any component is non zero
    active_rk2 = np.any(stage_mismatch_rk2 != 0.0, axis=1)
    accumulated_steps[active_rk1 | active_rk2] += 1

def find_crossed_cells_1d(material_id_old, material_id_new):
    """Return True for cells whose material ID changed during the time step."""
    material_id_old = np.asarray(material_id_old, dtype=int)
    material_id_new = np.asarray(material_id_new, dtype=int)

    if material_id_old.ndim != 1 or material_id_new.ndim != 1:
        raise ValueError("find_crossed_cells_1d: material ID arrays must be 1D.")
    if material_id_old.shape != material_id_new.shape:
        raise ValueError("find_crossed_cells_1d: material ID arrays must have the same shape.")

    return material_id_old != material_id_new

def _check_update_inputs(U_candidate, material_id_old, material_id_new, x_cells, dx, cfg):
    U_candidate = np.asarray(U_candidate, dtype=float)
    material_id_old = np.asarray(material_id_old, dtype=int)
    material_id_new = np.asarray(material_id_new, dtype=int)
    x_cells = np.asarray(x_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)

    if U_candidate.ndim != 2 or U_candidate.shape[1] != 3:
        raise ValueError("bi-material cell update: U_candidate must have shape (N,3).")

    number_of_cells = U_candidate.shape[0]
    if material_id_old.ndim != 1 or material_id_old.shape[0] != number_of_cells:
        raise ValueError("bi-material cell update: material_id_old must have shape (N,).")
    if material_id_new.ndim != 1 or material_id_new.shape[0] != number_of_cells:
        raise ValueError("bi-material cell update: material_id_new must have shape (N,).")
    if x_cells.ndim != 1 or x_cells.shape[0] != number_of_cells:
        raise ValueError("bi-material cell update: x_cells must have shape (N,).")
    if dx.ndim != 1 or dx.shape[0] != number_of_cells:
        raise ValueError("bi-material cell update: dx must have shape (N,).")
    if np.any(dx <= 0.0):
        raise ValueError("bi-material cell update: all cell widths must be positive.")
    if not np.all(np.isfinite(U_candidate)):
        raise ValueError("bi-material cell update: U_candidate contains a non-finite value.")
    if np.any(U_candidate[:, 0] <= 0.0):
        raise ValueError("bi-material cell update: U_candidate contains non-positive density.")

    materials = cfg["equations"]["materials"]
    for material_id in np.unique(material_id_new):
        if int(material_id) not in materials:
            raise ValueError(f"bi-material cell update: material ID {material_id} is not defined.")

    return U_candidate, material_id_old, material_id_new, x_cells, dx, materials

def _conservative_state_is_valid_1d(U_state, eos):
    """Apply the basic NASG state checks used by the M2C correction."""
    if not np.all(np.isfinite(U_state)):
        return False

    rho = float(U_state[0])
    if rho <= 0.0:
        print("Density violation for correction method.")
        return False

    velocity = float(U_state[1] / rho)
    internal_energy = float(U_state[2] / rho - 0.5 * velocity * velocity)

    try:
        pressure = float(p_of_rho_e(rho, internal_energy, eos))
    except (ValueError, FloatingPointError, ZeroDivisionError):
        return False

    if not np.all(np.isfinite([rho, velocity, internal_energy, pressure])):
        return False

    nasg = eos["nasg"] if "nasg" in eos else eos
    pressure_constant = float(nasg["p_c"])
    if pressure + pressure_constant <= 0.0:
        print("Hyperbolcity violation for correction method.")
        return False

    return True

def update_bi_material_cells_1d(
        U_candidate, material_id_old, material_id_new, x_cells, dx, cfg,
        accumulated_mismatch, accumulated_mismatch_steps=None,
        correction_reservoir=None, correction_steps_remaining=None,
        phi=None, left_volumetric_var=None, right_volumetric_var=None):
    """Select the crossed-cell population method from the case file."""
    method = str(cfg.get("multiphase", {}).get("phase_change", "Extrapolation")).strip()
    method_lower = method.lower()

    if method_lower == "extrapolation":
        from models.bi_material_state_calculator.extrapolation import update_cells_by_extrapolation_1d
        return update_cells_by_extrapolation_1d(
            U_candidate, material_id_old, material_id_new, x_cells, dx, cfg)

    if method_lower == "conservation":
        from models.bi_material_state_calculator.conservation import update_cells_by_conservation_1d
        return update_cells_by_conservation_1d(
            U_candidate, material_id_old, material_id_new, x_cells, dx, cfg,
            accumulated_mismatch, accumulated_mismatch_steps,
            correction_reservoir, correction_steps_remaining)

    if method_lower == "relaxation":
        from models.bi_material_state_calculator.relaxation import update_cells_by_relaxation_1d
        return update_cells_by_relaxation_1d(
            U_candidate, material_id_old, material_id_new, x_cells, dx, cfg,
            accumulated_mismatch, accumulated_mismatch_steps,
            correction_reservoir, correction_steps_remaining)

    if method_lower == "volume":
        from models.bi_material_state_calculator.volume import update_cells_by_volume_1d
        return update_cells_by_volume_1d(
            U_candidate, material_id_old, material_id_new, x_cells, dx, cfg,
            phi, left_volumetric_var, right_volumetric_var)

    raise ValueError(
        "update_bi_material_cells_1d: multiphase.phase_change must be "
        "'Extrapolation', 'Conservation', 'Relaxation', or 'Volume'.")
