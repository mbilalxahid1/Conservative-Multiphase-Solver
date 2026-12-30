"""
Apply 1D boundary conditions using 1 ghost cell on each side.
Input:
  U shape (N,3) with columns:
    U[:,0] = rho
    U[:,1] = rho*u
    U[:,2] = rho*E   where E = e + 0.5*u^2

Output:
  U_bc shape (N+2,3):
    U_bc[1:-1] are the original interior cells
    U_bc[0]    is the left ghost cell
    U_bc[-1]   is the right ghost cell

Supported BC types:
  - "inlet"
  - "outlet" :copy adjacent interior cell
  - "wall"   : flip normal momentum; keep rho and total energy
"""

import numpy as np


def apply_bc_1d(U, bc_cfg, materials, material_id):
    U = np.asarray(U, dtype=float)
    if U.ndim != 2 or U.shape[1] != 3:
        raise ValueError("apply_bc_1d: U must have shape (N,3).")
    N = U.shape[0]
    if N < 1:
        raise ValueError("apply_bc_1d: N must be >= 1.")

    mat_a = np.asarray(material_id, dtype=int)
    if mat_a.shape != (N,):
        raise ValueError("apply_bc_1d: material_id must have shape (N,).")

    # ---------------------------------------------------------------------
    # Build default side specs (try to infer from your case_1.py cfg format)
    # ---------------------------------------------------------------------
    left_spec = {}
    right_spec = {}
    bc_table = {}

    if isinstance(bc_cfg, dict) and ("left" in bc_cfg) and ("right" in bc_cfg): #incase for left and righ B.C
        # Format B
        left_spec = dict(bc_cfg["left"])
        right_spec = dict(bc_cfg["right"])
        bc_table = dict(bc_cfg.get("boundary_conditions", {})) #B.Cs values
    else:
        # Format A (whole cfg)
        cfg = bc_cfg if isinstance(bc_cfg, dict) else {}
        mesh = cfg.get("mesh", cfg)

        left_name = mesh.get("bc_x0", mesh.get("bc_left", mesh.get("left", "outlet"))) #outlet as default
        right_name = mesh.get("bc_xmax", mesh.get("bc_right", mesh.get("right", "outlet"))) #outlet as default

        bc_table = dict(cfg.get("boundary_conditions", {}))

        left_spec = {"type": left_name}
        left_spec.update(dict(bc_table.get(left_name, {})))

        right_spec = {"type": right_name}
        right_spec.update(dict(bc_table.get(right_name, {})))

    # ---------------------------------------------------------------------
    # Allocate ghosted array
    # ---------------------------------------------------------------------
    U_bc = np.zeros((N + 2, 3), dtype=float)
    U_bc[1:-1, :] = U

    # polulating interior neighbors
    UL_int = U_bc[1, :].copy()      # first interior cell
    UR_int = U_bc[-2, :].copy()     # last interior cell

    # ---------------------------------------------------------------------
    # determine BC type
    # ---------------------------------------------------------------------
    def normalize_kind(spec):
        t = str(spec.get("type", "outlet")) #default is outlet
        tl = t.strip().lower()

        if tl in ("outlet", "outflow", "zero_gradient", "zerogradient", "extrapolate"):
            return "outlet"
        if tl in ("wall", "reflective", "slipwall", "solidwall"):
            return "wall"
        if tl in ("inlet", "farfield"):
            return "inlet"

        # If not a known keyword, treat as inlet if rho/u/p provided (like "Inlet" in your cfg)
        if ("rho" in spec) and ("u" in spec) and ("p" in spec):
            return "inlet"

        raise ValueError(f"apply_bc_1d: Unknown BC type/name '{t}'. Provide inlet/outlet/wall.")

    left_kind = normalize_kind(left_spec)
    right_kind = normalize_kind(right_spec)

    # ---------------------------------------------------------------------
    # Select the EOS separately for the left and right boundary states.
    # If material_id is not specified, use the adjacent interior material.
    # ---------------------------------------------------------------------
    left_material_id = int(left_spec.get("material_id", mat_a[0]))
    right_material_id = int(right_spec.get("material_id", mat_a[-1]))

    if left_material_id not in materials:
        raise ValueError(
            f"apply_bc_1d: invalid left boundary material ID {left_material_id}.")
    if right_material_id not in materials:
        raise ValueError(
            f"apply_bc_1d: invalid right boundary material ID {right_material_id}.")

    left_eos = materials[left_material_id]
    right_eos = materials[right_material_id]

    # ---------------------------------------------------------------------
    # LEFT boundary ghost cell
    # ---------------------------------------------------------------------
    if left_kind == "outlet":
        U_bc[0, :] = UL_int

    elif left_kind == "wall":
        # Reflect momentum; keep rho and total energy
        U_bc[0, 0] = UL_int[0]
        U_bc[0, 1] = -UL_int[1]
        U_bc[0, 2] = UL_int[2]

    elif left_kind == "inlet": #Dirichlet inlet boundary condition (pre defined velocity, pressure and density)
        rho = float(left_spec["rho"])
        u = float(left_spec["u"])
        p = float(left_spec["p"])

        eos_params = left_eos["nasg"] if "nasg" in left_eos else left_eos
        gamma = float(eos_params["gamma"])
        p_c = float(eos_params["p_c"])
        b = float(eos_params["b"])
        q = float(eos_params["q"])

        if rho <= 0.0:
            raise ValueError("apply_bc_1d: inlet rho must be > 0.")
        if abs(gamma - 1.0) < 1e-14:
            raise ValueError("apply_bc_1d: gamma too close to 1; NASG inversion would divide by zero.")
        V = 1.0 / rho
        if (V - b) <= 0.0:
            raise ValueError("apply_bc_1d: inlet state violates (1/rho - b) > 0 for NASG.")

        e = q + (p + gamma * p_c) * (V - b) / (gamma - 1.0)
        E = e + 0.5 * u * u

        U_bc[0, 0] = rho
        U_bc[0, 1] = rho * u
        U_bc[0, 2] = rho * E

    # ---------------------------------------------------------------------
    # RIGHT boundary ghost cell
    # ---------------------------------------------------------------------
    if right_kind == "outlet":
        U_bc[-1, :] = UR_int

    elif right_kind == "wall":
        U_bc[-1, 0] = UR_int[0]
        U_bc[-1, 1] = -UR_int[1]
        U_bc[-1, 2] = UR_int[2]

    elif right_kind == "inlet":
        rho = float(right_spec["rho"])
        u = float(right_spec["u"])
        p = float(right_spec["p"])

        eos_params = right_eos["nasg"] if "nasg" in right_eos else right_eos
        gamma = float(eos_params["gamma"])
        p_c = float(eos_params["p_c"])
        b = float(eos_params["b"])
        q = float(eos_params["q"])

        if rho <= 0.0:
            raise ValueError("apply_bc_1d: inlet rho must be > 0.")
        if abs(gamma - 1.0) < 1e-14:
            raise ValueError("apply_bc_1d: gamma too close to 1; NASG inversion would divide by zero.")
        V = 1.0 / rho
        if (V - b) <= 0.0:
            raise ValueError("apply_bc_1d: inlet state violates (1/rho - b) > 0 for NASG.")

        e = q + (p + gamma * p_c) * (V - b) / (gamma - 1.0)
        E = e + 0.5 * u * u

        U_bc[-1, 0] = rho
        U_bc[-1, 1] = rho * u
        U_bc[-1, 2] = rho * E

    return U_bc