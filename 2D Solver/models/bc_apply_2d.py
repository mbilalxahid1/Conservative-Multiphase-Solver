"""Apply one ghost-cell layer to a 2D Euler state."""
import numpy as np
from models.eos_nasg import primitive_to_conservative_2d


def _spec(cfg, side_key, fallback="outlet"):
    name = str(cfg["mesh"].get(side_key, fallback))
    table = cfg.get("boundary_conditions", {})
    spec = dict(table.get(name, {}))
    spec.setdefault("type", name)
    return spec


def _kind(spec):
    s = str(spec.get("type", "outlet")).strip().lower()
    if s in ("outlet","outflow","zero_gradient","zerogradient","extrapolate"):
        return "outlet"
    if s in ("wall","reflective","slipwall","solidwall"):
        return "wall"
    if s in ("inlet","farfield") or all(k in spec for k in ("rho","u","v","p")):
        return "inlet"
    raise ValueError(f"Unknown boundary condition '{s}'.")


def _fill_side(Ug, matg, side, spec, materials):
    kind = _kind(spec)
    if side == "x0":
        interior = Ug[1:-1,1,:]; dst=(slice(1,-1),0); normal_mom=1
        default_mat = matg[1:-1,1]
    elif side == "xmax":
        interior = Ug[1:-1,-2,:]; dst=(slice(1,-1),-1); normal_mom=1
        default_mat = matg[1:-1,-2]
    elif side == "y0":
        interior = Ug[1,1:-1,:]; dst=(0,slice(1,-1)); normal_mom=2
        default_mat = matg[1,1:-1]
    else:
        interior = Ug[-2,1:-1,:]; dst=(-1,slice(1,-1)); normal_mom=2
        default_mat = matg[-2,1:-1]

    if kind == "outlet":
        Ug[dst] = interior
        matg[dst] = default_mat
    elif kind == "wall":
        Ug[dst] = interior
        Ug[dst][...,normal_mom] *= -1.0
        matg[dst] = default_mat
    else:
        mid = int(spec.get("material_id", int(np.ravel(default_mat)[0])))
        if mid not in materials:
            raise ValueError(f"Boundary material ID {mid} is not defined.")
        state = primitive_to_conservative_2d(float(spec["rho"]), float(spec["u"]),
                                             float(spec["v"]), float(spec["p"]), materials[mid])
        Ug[dst] = state
        matg[dst] = mid


def apply_bc_2d(U, material_id, cfg, materials):
    U = np.asarray(U, dtype=float); mat = np.asarray(material_id, dtype=int)
    if U.ndim != 3 or U.shape[2] != 4 or mat.shape != U.shape[:2]:
        raise ValueError("apply_bc_2d: U must be (ny,nx,4), material_id (ny,nx).")
    ny,nx,_ = U.shape
    Ug = np.zeros((ny+2,nx+2,4)); mg = np.zeros((ny+2,nx+2),dtype=int)
    Ug[1:-1,1:-1,:]=U; mg[1:-1,1:-1]=mat
    _fill_side(Ug,mg,"x0",_spec(cfg,"bc_x0"),materials)
    _fill_side(Ug,mg,"xmax",_spec(cfg,"bc_xmax"),materials)
    _fill_side(Ug,mg,"y0",_spec(cfg,"bc_y0"),materials)
    _fill_side(Ug,mg,"ymax",_spec(cfg,"bc_ymax"),materials)
    # Corners are irrelevant to face fluxes; copy nearest interior ghost value.
    Ug[0,0]=Ug[0,1]; Ug[0,-1]=Ug[0,-2]; Ug[-1,0]=Ug[-1,1]; Ug[-1,-1]=Ug[-1,-2]
    mg[0,0]=mg[0,1]; mg[0,-1]=mg[0,-2]; mg[-1,0]=mg[-1,1]; mg[-1,-1]=mg[-1,-2]
    return Ug, mg
