# models/mesh_1d.py
"""
1D mesh generator for the solver.

Supports:
1) Uniform mesh: x_faces = linspace(x0, xmax, nx+1)
2) Nonuniform mesh from control points (x_i, h_i) with linear interpolation of H(x)
   and equidistribution of the integral coordinate:

   - Define H(x) piecewise linear between control points.
   - Compute N_float = ∫_{x0}^{xmax} 1/H(x) dx
   - Choose N_cells = floor(N_float) (at least 1)
   - Define kappa = N_cells / N_float
   - Place faces x_k by solving: kappa * ∫_{x0}^{x_k} 1/H(x) dx = k, k=0..N_cells

This follows the algorithm style documented in M2C notes (Quarteroni-style size function)
and standard equidistribution mapping used in variable-step grids.

Inputs expected (from your input.py CONFIG["mesh"]):
- x0, xmax (float)
- use_uniform (bool), nx (int)
- use_control_points (bool), control_points_x (list of dicts with keys "x","dx")

Returns:
- x_cells: ndarray shape (N_cells,)
- x_faces: ndarray shape (N_cells+1,)
- dx     : ndarray shape (N_cells,)

No classes, no __main__ block.
"""

import math
from typing import Dict, List, Tuple, Any

import numpy as np


def build_mesh_1d(mesh_cfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a strictly-1D mesh in x.

    Parameters
    ----------
    mesh_cfg : dict
        Expected keys:
          - "x0" (float), "xmax" (float)
          - "use_uniform" (bool), "nx" (int)   [uniform mode]
          - "use_control_points" (bool), "control_points_x" (list of {"x","dx"}) [CP mode]

    Returns
    -------
    x_cells : np.ndarray
        Cell centers (N,)
    x_faces : np.ndarray
        Cell faces   (N+1,)
    dx : np.ndarray
        Cell widths  (N,)
    """
    x0 = float(mesh_cfg["x0"])
    xmax = float(mesh_cfg["xmax"])
    if xmax <= x0:
        raise ValueError(f"xmax must be > x0. Got x0={x0}, xmax={xmax}")

    use_uniform = bool(mesh_cfg.get("use_uniform", True))
    use_control_points = bool(mesh_cfg.get("use_control_points", False))
    control_points = mesh_cfg.get("control_points_x", [])

    # Decide mode:
    # - If user explicitly sets use_uniform=False AND provides control points, do CP mesh.
    # - Otherwise default to uniform (simple + predictable).
    do_cp = (not use_uniform) and use_control_points and (control_points is not None) and (len(control_points) > 0)

    if not do_cp: # Uniform mesh
        nx = int(mesh_cfg.get("nx", mesh_cfg.get("NumberOfCellsX", 0)))
        if nx <= 0:
            raise ValueError("Uniform mesh requires nx > 0 (e.g. mesh_cfg['nx']=1000).")

        x_faces = np.linspace(x0, xmax, nx + 1, dtype=float)
        dx = np.diff(x_faces)
        x_cells = 0.5 * (x_faces[:-1] + x_faces[1:])
        return x_cells, x_faces, dx


    # Control-point basaed nonuniform mesh
    # example usage
    """
uage of nonuniform ControlPointX set (copy/paste into input.py under:
CONFIG["mesh"]["control_points_x"] and set:
  "use_uniform": False,
  "use_control_points": True
  - First control point MUST be exactly at x0
  - Last control point MUST be exactly at xmax

        "control_points_x": [
            #Each control point: {"x": Coordinate [mm], "dx": CellWidth [mm]}
            {"x": -20.0, "dx": 0.1},
            {"x":  -8.0, "dx": 0.05},
            {"x":  -4.0, "dx": 0.025},
            {"x":  -2.5, "dx": 0.01},
            {"x":   0.0, "dx": 0.01},
            {"x":   2.5, "dx": 0.01},
            {"x":   4.0, "dx": 0.025},
            {"x":   8.0, "dx": 0.05},
            {"x":  20.0, "dx": 0.1},
        ],
    """
    cps = []
    for cp in control_points: # sort control points
        if "x" not in cp or "dx" not in cp:
            raise ValueError("Each control point must have keys {'x','dx'}.")
        cps.append({"x": float(cp["x"]), "dx": float(cp["dx"])})

    cps = sorted(cps, key=lambda d: d["x"])

    # Must span the domain (same requirement as M2C notes)
    if abs(cps[0]["x"] - x0) > 1e-12 or abs(cps[-1]["x"] - xmax) > 1e-12:
        raise ValueError("First and last control points must be exactly at x0 and xmax.")

    xs = np.array([c["x"] for c in cps], dtype=float)
    hs = np.array([c["dx"] for c in cps], dtype=float)

    if np.any(hs <= 0.0):
        raise ValueError("All control point CellWidth values must be > 0.")
    if np.any(np.diff(xs) <= 0.0):
        raise ValueError("Control point coordinates must be strictly increasing.")

    # Piecewise linear H(x) = a_i*x + b_i on [x_i, x_{i+1}]
    a = (hs[1:] - hs[:-1]) / (xs[1:] - xs[:-1])
    b = (hs[:-1] * xs[1:] - hs[1:] * xs[:-1]) / (xs[1:] - xs[:-1])

    # Ensure H(x) stays positive (it will if endpoints positive and interpolation is linear,
    # but we still guard numerically)
    for i in range(len(a)):
        H_left = a[i] * xs[i] + b[i]
        H_right = a[i] * xs[i + 1] + b[i]
        if H_left <= 0.0 or H_right <= 0.0:
            raise ValueError(
                f"Interpolated H(x) not positive on segment {i}. "
                f"H_left={H_left}, H_right={H_right}. Check control points."
            )

    eps = 1e-14

    # Compute N_float = ∫ 1/H(x) dx
    seg_int = np.zeros_like(a, dtype=float)
    for i in range(len(a)):
        if abs(a[i]) < eps:
            # H(x)=b (constant)
            seg_int[i] = (xs[i + 1] - xs[i]) / b[i]
        else:
            # ∫ dx/(a x + b) = (1/a) ln((a x + b)/(a x0 + b))
            seg_int[i] = (1.0 / a[i]) * math.log((a[i] * xs[i + 1] + b[i]) / (a[i] * xs[i] + b[i]))

    N_float = float(np.sum(seg_int))
    if not np.isfinite(N_float) or N_float <= 0.0:
        raise RuntimeError(f"Computed N_float is invalid: {N_float}")

    # Choose number of cells
    N_cells = int(max(1, math.floor(N_float)))

    # Equidistribution factor (so that at xmax, kappa * integral = N_cells)
    kappa = N_cells / N_float

    # Cumulative integrals at control points
    cum = np.zeros(len(xs), dtype=float)
    for i in range(len(seg_int)):
        cum[i + 1] = cum[i] + seg_int[i]

    # Invert the cumulative integral to obtain x_faces
    x_faces = np.empty(N_cells + 1, dtype=float)
    x_faces[0] = x0
    x_faces[-1] = xmax

    for k in range(1, N_cells):
        # Target integral value (without kappa): kappa * I = k  => I = k/kappa
        I_target = k / kappa  # = k * (N_float / N_cells)

        # Find segment containing I_target
        idx = int(np.searchsorted(cum, I_target, side="right") - 1)
        if idx < 0:
            idx = 0
        if idx >= len(a):
            idx = len(a) - 1

        I0 = cum[idx]
        I_local = I_target - I0
        xi = xs[idx]
        ai = a[idx]
        bi = b[idx]

        if abs(ai) < eps:
            # I_local = (x - xi)/bi  => x = xi + I_local*bi
            xk = xi + I_local * bi
        else:
            # I_local = (1/ai)*ln((ai*x + bi)/(ai*xi + bi))
            # exp(ai*I_local) = (ai*x + bi)/(ai*xi + bi)
            # ai*x + bi = (ai*xi + bi)*exp(ai*I_local)
            xk = ((ai * xi + bi) * math.exp(ai * I_local) - bi) / ai

        x_faces[k] = xk

    # Final safety checks
    if not np.all(np.diff(x_faces) > 0.0):
        raise RuntimeError("Generated x_faces are not strictly increasing. Check control points.")

    dx = np.diff(x_faces)
    if np.any(dx <= 0.0):
        raise RuntimeError("Generated dx has non-positive entries. Check control points.")

    x_cells = 0.5 * (x_faces[:-1] + x_faces[1:])
    return x_cells, x_faces, dx




# plotting helper (call from Jupyter; nothing runs on import)
def plot_mesh_1d(x_cells, x_faces, dx, show_faces=False, max_face_markers=2000):
    import numpy as np
    import matplotlib.pyplot as plt

    plt.figure()
    plt.plot(x_cells, dx)
    plt.xlabel("x (cell centers)")
    plt.ylabel("dx")
    plt.title("1D Mesh Spacing (dx vs x)")
    plt.grid(True)

    ax = plt.gca()
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)  # <-- key line

    if show_faces:
        plt.figure()
        nfaces = len(x_faces)
        if nfaces > max_face_markers:
            idx = np.linspace(0, nfaces - 1, max_face_markers).astype(int)
            xf = x_faces[idx]
        else:
            xf = x_faces
        plt.plot(xf, 0.0 * xf, marker="|", linestyle="None")
        plt.xlabel("x (faces)")
        plt.yticks([])
        plt.title("1D Face Locations (markers)")
        plt.grid(True)

    plt.show()






















