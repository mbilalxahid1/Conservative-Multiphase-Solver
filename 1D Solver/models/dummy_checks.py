# models/dummy_checks.py
"""
Small sanity tests for Milestone 1 (1D Euler core pieces).

This matches your current variable conventions (see models/state_vars.py):
  U shape (N,3):
    U[:,0] = rho
    U[:,1] = rho*u
    U[:,2] = rho*E  where E = e + 0.5*u^2

Checks included:
  1) EOS positivity/validity (finite p, T, c for a reasonable state)
  2) cons_to_prim(prim_to_cons(...)) round-trip (implemented inline for NASG)
  3) Rusanov flux symmetry (UL==UR gives physical flux) + alpha finite/positive (checked inline)
  4) CFL dt positive and finite

References (internet):
  - Rusanov / local Lax-Friedrichs flux definition:
    https://docs.mfem.org/html/classmfem_1_1RusanovFlux.html
  - Finite volume conservation form motivation:
    https://link.springer.com/content/pdf/10.1007/978-3-540-85056-4_11.pdf
  - CFL condition background:
    https://twister.caps.ou.edu/CFD2003/Chapter3_1-2.pdf
  - LeVeque (free PDF widely available) for conservation laws / monotone fluxes:
    https://tevza.org/home/course/modelling-II_2016/books/Leveque%20-%20Numerical%20Methods%20for%20Conservation%20Laws.pdf

Usage in Jupyter:
  from models.dummy_checks import run_dummy_checks
  run_dummy_checks(eos_liquid, CFL=0.4, verbose=True)

No classes, no __main__ block.
"""

import numpy as np

from models.eos_nasg import p_of_rho_e, T_of_rho_e
from models.sound_speed import sound_speed
from models.flux_rusanov import rusanov_flux
from models.time_step_cfl import compute_dt_cfl


def run_dummy_checks(eos, CFL=0.4, verbose=True):
    """
    Run all sanity checks and return a results dict.

    Parameters
    ----------
    eos : dict
        EOS dict (either a dict containing "nasg" or the nasg dict itself).
        In your CONFIG, this is typically cfg["equations"]["materials"][0].
    CFL : float
        CFL number used for timestep check.
    verbose : bool
        Print pass/fail messages.

    Returns
    -------
    results : dict
        Keys: eos_valid, round_trip, rusanov_symmetry, rusanov_alpha, cfl_dt
    """
    results = {
        "eos_valid": False,
        "round_trip": False,
        "rusanov_symmetry": False,
        "rusanov_alpha": False,
        "cfl_dt": False,
    }

    # ---------------------------
    # Build one "reasonable" test state (NASG)
    # ---------------------------
    # Pick a typical liquid-like state from your case_1.py defaults:
    rho0 = 1.0e-3   # [g/mm^3] in your config
    u0 = 0.0
    p0 = 1.0e5      # [Pa]

    # Extract NASG params (same convention as eos_nasg.py and your CONFIG)
    nasg = eos["nasg"] if (isinstance(eos, dict) and ("nasg" in eos)) else eos
    gamma = float(nasg["gamma"])
    p_c = float(nasg["p_c"])
    b = float(nasg["b"])
    q = float(nasg["q"])

    if not np.isfinite(gamma) or abs(gamma - 1.0) < 1e-14:
        raise ValueError("dummy_checks: invalid gamma in NASG (gamma cannot be ~1).")

    V0 = 1.0 / rho0
    if (V0 - b) <= 0.0:
        raise ValueError("dummy_checks: invalid test state: (1/rho - b) must be > 0.")

    # Invert NASG to get internal energy from (rho,p):
    # p = (gamma-1)*(e-q)/(V-b) - gamma*p_c  =>  e = q + (p + gamma*p_c)*(V-b)/(gamma-1)
    e0 = q + (p0 + gamma * p_c) * (V0 - b) / (gamma - 1.0)
    E0 = e0 + 0.5 * u0 * u0

    U0 = np.array([rho0, rho0 * u0, rho0 * E0], dtype=float)

    # ---------------------------
    # 1) EOS validity (finite p, T, c)
    # ---------------------------
    try:
        p_chk = p_of_rho_e(rho0, e0, eos)
        T_chk = T_of_rho_e(rho0, e0, eos)
        c_chk = sound_speed(rho0, e0, eos)

        if (np.isfinite(p_chk) and np.isfinite(T_chk) and np.isfinite(c_chk) and (c_chk >= 0.0)):
            results["eos_valid"] = True
        else:
            raise ValueError("EOS returned non-finite or invalid values.")
    except Exception as exc:
        if verbose:
            print("[FAIL] EOS validity:", exc)

    if verbose and results["eos_valid"]:
        print("[PASS] EOS validity: p,T,c are finite and c>=0")

    # ---------------------------
    # 2) Round-trip: prim -> cons -> prim (inline)
    # ---------------------------
    try:
        # prim -> cons (already made U0)
        rho_rt = U0[0]
        u_rt = U0[1] / U0[0]
        E_rt = U0[2] / U0[0]
        e_rt = E_rt - 0.5 * u_rt * u_rt
        p_rt = p_of_rho_e(rho_rt, e_rt, eos)

        # Compare to original prim
        # Use relative tolerance for pressure (can be large magnitude in some unit systems).
        rtol_p = 1e-10
        atol_p = 1e-8

        if (abs(rho_rt - rho0) <= 1e-14 * max(1.0, abs(rho0)) and
            abs(u_rt - u0) <= 1e-14 * max(1.0, abs(u0) + 1.0) and
            abs(p_rt - p0) <= (atol_p + rtol_p * max(abs(p0), 1.0))):
            results["round_trip"] = True
        else:
            raise ValueError(f"Round-trip mismatch: rho {rho_rt} vs {rho0}, u {u_rt} vs {u0}, p {p_rt} vs {p0}")
    except Exception as exc:
        if verbose:
            print("[FAIL] Round-trip prim<->cons:", exc)

    if verbose and results["round_trip"]:
        print("[PASS] Round-trip prim->cons->prim (rho,u,p)")

    # ---------------------------
    # 3) Rusanov flux checks:
    #    (a) symmetry/consistency: UL==UR => Fhat == physical flux
    #    (b) alpha finite/positive (checked inline using sound speed)
    # ---------------------------
    try:
        # Consistency check
        Fhat = rusanov_flux(U0, U0, eos)  # returns shape (3,) for single interface
        # Physical flux for state U0:
        rho = U0[0]
        mom = U0[1]
        Et = U0[2]
        u = mom / rho
        E = Et / rho
        e = E - 0.5 * u * u
        p = p_of_rho_e(rho, e, eos)
        Fphys = np.array([mom, mom * u + p, u * (Et + p)], dtype=float)

        if np.all(np.isfinite(Fhat)) and np.max(np.abs(Fhat - Fphys)) <= 1e-10 * max(1.0, np.max(np.abs(Fphys))):
            results["rusanov_symmetry"] = True
        else:
            raise ValueError(f"Rusanov consistency failed: Fhat={Fhat}, Fphys={Fphys}")

        # Alpha check (for a simple left/right pair)
        # Create a small perturbation state on the right:
        rhoR = rho0 * 1.01
        uR = 10.0
        pR = p0 * 1.05
        VR = 1.0 / rhoR
        if (VR - b) <= 0.0:
            raise ValueError("Invalid right test state: (1/rho - b) <= 0.")
        eR = q + (pR + gamma * p_c) * (VR - b) / (gamma - 1.0)
        ER = eR + 0.5 * uR * uR
        UR = np.array([rhoR, rhoR * uR, rhoR * ER], dtype=float)

        cL = sound_speed(rho0, e0, eos)
        cR = sound_speed(rhoR, eR, eos)
        aL = abs(u0) + cL
        aR = abs(uR) + cR
        alpha = max(aL, aR)

        # Ensure alpha is positive and finite
        if np.isfinite(alpha) and alpha > 0.0:
            # Also ensure flux is finite for UL/UR
            Fhat2 = rusanov_flux(U0, UR, eos)
            if np.all(np.isfinite(Fhat2)):
                results["rusanov_alpha"] = True
            else:
                raise ValueError("Rusanov flux produced non-finite values for a perturbed state.")
        else:
            raise ValueError(f"Invalid alpha: {alpha}")
    except Exception as exc:
        if verbose:
            print("[FAIL] Rusanov flux checks:", exc)

    if verbose and results["rusanov_symmetry"]:
        print("[PASS] Rusanov consistency: UL==UR gives physical flux")
    if verbose and results["rusanov_alpha"]:
        print("[PASS] Rusanov alpha: finite and > 0 (and flux finite for UL!=UR)")

    # ---------------------------
    # 4) CFL dt check: positive and finite
    # ---------------------------
    try:
        # small grid of 3 cells with different dx values
        U_test = np.vstack([U0, U0, U0])  # shape (3,3)
        dx_test = np.array([0.10, 0.05, 0.20], dtype=float)  # [mm] (or your consistent length unit)

        dt = compute_dt_cfl(U_test, dx_test, eos, CFL)
        if np.isfinite(dt) and dt > 0.0:
            results["cfl_dt"] = True
        else:
            raise ValueError(f"Computed dt invalid: {dt}")
    except Exception as exc:
        if verbose:
            print("[FAIL] CFL dt check:", exc)

    if verbose and results["cfl_dt"]:
        print("[PASS] CFL dt: dt is positive and finite")

    # Final summary (optional)
    if verbose:
        ok = all(results.values())
        print("Dummy checks summary:", results, "=>", ("ALL PASS" if ok else "SOME FAIL"))

    return results