"""
Noble-Abel Stiffened Gas (NASG) EOS utilities.

This file is the single place that handles thermodynamic conversions for the
NASG equation of state used by the current 2D solver.

What this file provides
-----------------------
1. Pressure from density and internal energy:      p(rho, e)
2. Internal energy from density and pressure:      e(rho, p)
3. Temperature from density and internal energy:   T(rho, e)
4. Sound speed from density and internal energy:   c(rho, e)
5. Primitive -> conservative conversion for 2D Euler
6. Conservative -> primitive conversion for 2D Euler
7. EOS derivatives needed by some existing modules

Reference formulas
------------------
For NASG,
    p = (gamma - 1) * (e - q) / (V - b) - gamma * p_c,   V = 1/rho
    e = (p + gamma*p_c) * (V - b) / (gamma - 1) + q
    T = (e - q - p_c*(V - b)) / cv

The direct sound-speed expression used here is
    c^2 = gamma * V^2 * (p + p_c) / (V - b)
"""

from typing import Dict, Any
import numpy as np


def _get_nasg_params(eos: Dict[str, Any]):
    """
    Extract NASG parameters from either:
      - eos["nasg"] (as in your CONFIG), or
      - eos itself (if the NASG dict is passed directly)
    """
    if "nasg" in eos:
        p = eos["nasg"]
    else:
        p = eos

    gamma = float(p["gamma"])
    p_c = float(p["p_c"])
    b = float(p["b"])
    q = float(p["q"])
    cv = float(p["cv"])
    return gamma, p_c, b, q, cv


def _return_scalar_if_scalar(out, *refs):
    """Return Python float(s) if all references were scalars; else return ndarray."""
    if all(np.isscalar(r) for r in refs):
        return float(np.asarray(out).item())
    return out


def _validate_rho_V(rho_a, V_minus_b, prefix):
    if np.any(rho_a <= 0.0):
        raise ValueError(f"{prefix}: rho must be > 0.")
    if np.any(V_minus_b <= 0.0):
        raise ValueError(f"{prefix}: (1/rho - b) must be > 0. Check rho and b.")


def p_of_rho_e(rho, e, eos: Dict[str, Any]):
    """
    Pressure p(rho, e) for NASG.
    """
    gamma, p_c, b, q, _cv = _get_nasg_params(eos)

    rho_a = np.asarray(rho, dtype=float)
    e_a = np.asarray(e, dtype=float)

    V = 1.0 / rho_a
    V_minus_b = V - b
    _validate_rho_V(rho_a, V_minus_b, "p_of_rho_e")

    p = (gamma - 1.0) * (e_a - q) / V_minus_b - gamma * p_c
    return _return_scalar_if_scalar(p, rho, e)


def e_of_rho_p(rho, p, eos: Dict[str, Any]):
    """
    Internal energy e(rho, p) from the NASG EOS.
    """
    gamma, p_c, b, q, _cv = _get_nasg_params(eos)

    rho_a = np.asarray(rho, dtype=float)
    p_a = np.asarray(p, dtype=float)

    V = 1.0 / rho_a
    V_minus_b = V - b
    _validate_rho_V(rho_a, V_minus_b, "e_of_rho_p")

    e = (p_a + gamma * p_c) * V_minus_b / (gamma - 1.0) + q
    return _return_scalar_if_scalar(e, rho, p)


def T_of_rho_e(rho, e, eos: Dict[str, Any]):
    """
    Temperature T(rho, e) for NASG with constant cv.
    """
    _gamma, p_c, b, q, cv = _get_nasg_params(eos)

    rho_a = np.asarray(rho, dtype=float)
    e_a = np.asarray(e, dtype=float)

    V = 1.0 / rho_a
    V_minus_b = V - b
    _validate_rho_V(rho_a, V_minus_b, "T_of_rho_e")
    if cv <= 0.0:
        raise ValueError("T_of_rho_e: cv must be > 0.")

    T = (e_a - q - p_c * V_minus_b) / cv
    return _return_scalar_if_scalar(T, rho, e)


def c_of_rho_e(rho, e, eos: Dict[str, Any]):
    """
    Sound speed c(rho, e) for NASG.

    Uses the direct NASG formula from the M2C notes:
        c^2 = gamma * V^2 * (p + p_c) / (V - b)
    where p = p(rho, e) and V = 1/rho.
    """
    gamma, p_c, b, _q, _cv = _get_nasg_params(eos)

    rho_a = np.asarray(rho, dtype=float)
    e_a = np.asarray(e, dtype=float)

    V = 1.0 / rho_a
    V_minus_b = V - b
    _validate_rho_V(rho_a, V_minus_b, "c_of_rho_e")

    p = p_of_rho_e(rho_a, e_a, eos)
    c2 = gamma * V * V * (p + p_c) / V_minus_b

    if np.any(c2 < -1.0e-12):
        mn = float(np.min(c2))
        raise ValueError(f"c_of_rho_e: c^2 became negative (min={mn}). Check EOS/state.")

    c2 = np.maximum(c2, 0.0)
    c = np.sqrt(c2)
    return _return_scalar_if_scalar(c, rho, e)


def dpdrho_conste(rho, e, eos: Dict[str, Any]):
    """
    Partial derivative p_rho = (dp/drho)|e for NASG.
    """
    gamma, _p_c, b, q, _cv = _get_nasg_params(eos)

    rho_a = np.asarray(rho, dtype=float)
    e_a = np.asarray(e, dtype=float)

    V = 1.0 / rho_a
    V_minus_b = V - b
    _validate_rho_V(rho_a, V_minus_b, "dpdrho_conste")

    p_plus = (gamma - 1.0) * (e_a - q) / V_minus_b
    p_rho = (V * V) * p_plus / V_minus_b
    return _return_scalar_if_scalar(p_rho, rho, e)


def dpde_constrho(rho, e, eos: Dict[str, Any]):
    """
    Partial derivative p_e = (dp/de)|rho for NASG.
    """
    gamma, _p_c, b, _q, _cv = _get_nasg_params(eos)

    rho_a = np.asarray(rho, dtype=float)
    V = 1.0 / rho_a
    V_minus_b = V - b
    _validate_rho_V(rho_a, V_minus_b, "dpde_constrho")

    p_e = (gamma - 1.0) / V_minus_b
    return _return_scalar_if_scalar(p_e, rho, e)


def primitive_to_conservative_2d(rho, u, v, p, eos):
    """Convert (rho,u,v,p) to [rho,rho*u,rho*v,rho*E]."""
    rho_a = np.asarray(rho, dtype=float); u_a = np.asarray(u, dtype=float)
    v_a = np.asarray(v, dtype=float); p_a = np.asarray(p, dtype=float)
    if not (rho_a.shape == u_a.shape == v_a.shape == p_a.shape):
        raise ValueError("primitive_to_conservative_2d: inputs must have the same shape.")
    if np.any(rho_a <= 0.0):
        raise ValueError("primitive_to_conservative_2d: rho must be > 0.")
    e = e_of_rho_p(rho_a, p_a, eos)
    E = e + 0.5 * (u_a*u_a + v_a*v_a)
    if rho_a.ndim == 0:
        return np.array([float(rho_a), float(rho_a*u_a), float(rho_a*v_a), float(rho_a*E)])
    out = np.zeros(rho_a.shape + (4,), dtype=float)
    out[...,0] = rho_a; out[...,1] = rho_a*u_a
    out[...,2] = rho_a*v_a; out[...,3] = rho_a*E
    return out


def conservative_to_primitive_2d(U, eos):
    """Convert 2D Euler conservative state(s) to rho,u,v,p,e,T."""
    a = np.asarray(U, dtype=float)
    if a.shape[-1] != 4:
        raise ValueError("conservative_to_primitive_2d: last dimension must be 4.")
    rho = a[...,0]
    if np.any(rho <= 0.0):
        raise ValueError("conservative_to_primitive_2d: rho must be > 0.")
    u = a[...,1]/rho; v = a[...,2]/rho
    e = a[...,3]/rho - 0.5*(u*u + v*v)
    p = p_of_rho_e(rho, e, eos); T = T_of_rho_e(rho, e, eos)
    if a.ndim == 1:
        return float(rho), float(u), float(v), float(p), float(e), float(T)
    return rho, u, v, p, e, T
