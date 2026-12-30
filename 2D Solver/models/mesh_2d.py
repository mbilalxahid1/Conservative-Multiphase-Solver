"""Cell-centered 2D Cartesian mesh generator, uniform or control-point nonuniform in each direction."""
import math
import numpy as np


def _build_direction(a0, amax, use_uniform, n, use_control_points, control_points, coord_key, h_key):
    a0 = float(a0); amax = float(amax)
    if amax <= a0:
        raise ValueError(f"{coord_key}max must be > {coord_key}0.")

    do_cp = (not bool(use_uniform)) and bool(use_control_points) and len(control_points) > 0
    if not do_cp:
        n = int(n)
        if n <= 0:
            raise ValueError(f"Uniform mesh requires n{coord_key} > 0.")
        faces = np.linspace(a0, amax, n + 1, dtype=float)
        widths = np.diff(faces)
        cells = 0.5 * (faces[:-1] + faces[1:])
        return cells, faces, widths

    cps = sorted(
        [{coord_key: float(cp[coord_key]), h_key: float(cp[h_key])} for cp in control_points],
        key=lambda d: d[coord_key])
    xs = np.array([c[coord_key] for c in cps], dtype=float)
    hs = np.array([c[h_key] for c in cps], dtype=float)
    if abs(xs[0] - a0) > 1e-12 or abs(xs[-1] - amax) > 1e-12:
        raise ValueError(f"First/last {coord_key} control points must equal domain boundaries.")
    if np.any(hs <= 0.0) or np.any(np.diff(xs) <= 0.0):
        raise ValueError("Control-point widths must be positive and coordinates strictly increasing.")

    slope = (hs[1:] - hs[:-1]) / (xs[1:] - xs[:-1])
    intercept = (hs[:-1] * xs[1:] - hs[1:] * xs[:-1]) / (xs[1:] - xs[:-1])
    eps = 1e-14
    seg_int = np.empty_like(slope)
    for k in range(len(slope)):
        if abs(slope[k]) < eps:
            seg_int[k] = (xs[k+1] - xs[k]) / intercept[k]
        else:
            seg_int[k] = math.log((slope[k]*xs[k+1]+intercept[k]) /
                                  (slope[k]*xs[k]+intercept[k])) / slope[k]
    n_float = float(np.sum(seg_int))
    n_cells = max(1, int(math.floor(n_float)))
    kappa = n_cells / n_float
    cum = np.zeros(len(xs)); cum[1:] = np.cumsum(seg_int)
    faces = np.empty(n_cells + 1); faces[0] = a0; faces[-1] = amax
    for m in range(1, n_cells):
        target = m / kappa
        k = int(np.searchsorted(cum, target, side="right") - 1)
        k = min(max(k, 0), len(slope)-1)
        local = target - cum[k]
        if abs(slope[k]) < eps:
            faces[m] = xs[k] + local * intercept[k]
        else:
            faces[m] = ((slope[k]*xs[k] + intercept[k]) * math.exp(slope[k]*local)
                        - intercept[k]) / slope[k]
    if not np.all(np.diff(faces) > 0.0):
        raise RuntimeError(f"Generated {coord_key} faces are not strictly increasing.")
    widths = np.diff(faces)
    cells = 0.5 * (faces[:-1] + faces[1:])
    return cells, faces, widths


def build_mesh_2d(mesh_cfg):
    x_cells, x_faces, dx = _build_direction(
        mesh_cfg["x0"], mesh_cfg["xmax"], mesh_cfg.get("use_uniform_x", True),
        mesh_cfg.get("nx", 0), mesh_cfg.get("use_control_points_x", False),
        mesh_cfg.get("control_points_x", []), "x", "dx")
    y_cells, y_faces, dy = _build_direction(
        mesh_cfg["y0"], mesh_cfg["ymax"], mesh_cfg.get("use_uniform_y", True),
        mesh_cfg.get("ny", 0), mesh_cfg.get("use_control_points_y", False),
        mesh_cfg.get("control_points_y", []), "y", "dy")
    return x_cells, x_faces, dx, y_cells, y_faces, dy
