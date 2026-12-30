"""2D crossed-cell update selector. Extrapolation remains the main-runner path."""

import numpy as np


def find_crossed_cells_2d(material_id_old, material_id_new):
    old = np.asarray(material_id_old, dtype=int)
    new = np.asarray(material_id_new, dtype=int)
    if old.ndim != 2 or new.shape != old.shape:
        raise ValueError(
            "find_crossed_cells_2d: material IDs must share shape (ny,nx).")
    return old != new


def _check_update_inputs(
        U, material_id_old, material_id_new,
        x_cells, y_cells, dx, dy, cfg):
    U = np.asarray(U, dtype=float)
    old = np.asarray(material_id_old, dtype=int)
    new = np.asarray(material_id_new, dtype=int)
    x = np.asarray(x_cells, dtype=float)
    y = np.asarray(y_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)
    dy = np.asarray(dy, dtype=float)

    if U.ndim != 3 or U.shape[2] != 4:
        raise ValueError("2D cell update: U must have shape (ny,nx,4).")

    ny, nx, _ = U.shape
    if old.shape != (ny, nx) or new.shape != (ny, nx):
        raise ValueError("2D cell update: material arrays must have shape (ny,nx).")
    if x.shape != (nx,) or dx.shape != (nx,):
        raise ValueError("2D cell update: x_cells and dx must have shape (nx,).")
    if y.shape != (ny,) or dy.shape != (ny,):
        raise ValueError("2D cell update: y_cells and dy must have shape (ny,).")
    if np.any(dx <= 0.0) or np.any(dy <= 0.0):
        raise ValueError("2D cell update: all cell widths must be positive.")
    if np.any(U[..., 0] <= 0.0) or not np.all(np.isfinite(U)):
        raise ValueError("2D cell update: inadmissible conservative state.")

    materials = cfg["equations"]["materials"]
    for material in np.unique(new):
        mid = int(material)
        if mid not in materials:
            raise ValueError(f"2D cell update: material ID {mid} is not defined.")

    return U, old, new, x, y, dx, dy, materials


def update_bi_material_cells_2d(
        U_candidate, material_id_old, material_id_new,
        x_cells, y_cells, dx, dy, cfg):
    method = str(
        cfg.get("multiphase", {}).get("phase_change", "Extrapolation")
    ).strip().lower()

    if method == "extrapolation":
        from models.bi_material_state_calculator.extrapolation import (
            update_cells_by_extrapolation_2d,
        )
        return update_cells_by_extrapolation_2d(
            U_candidate, material_id_old, material_id_new,
            x_cells, y_cells, dx, dy, cfg)

    if method == "volume":
        raise NotImplementedError(
            "2D Volume is implemented separately in volume_step_2d; "
            "this legacy Euler crossed-cell path has not yet been wired to it.")

    raise ValueError(
        "For this 2D stage, multiphase.phase_change must be "
        "'Extrapolation' or reserved 'Volume'.")
