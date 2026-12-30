"""Conservative 2D two-material Volume method (Parts 1-3 integration).

Extensive cell quantities Q_m = A_m * [rho, rho*u, rho*v, rho*E] are
stored for BOTH materials in every cell (zero where the material is absent).
The interface geometry is reconstructed from the cell-centered level set.

The regular 2D runner and rhs_volume_2d() use this file directly.  The
original single-material/FIVER Euler RHS remains a separate option.

Normal points from material 0 (phi>=0) to material 1 (phi<0).
For every internal segment:  dQ0/dt -= L*G, dQ1/dt += L*G,
G = [0, px*nx, py*ny, px*u*nx + py*v*ny].
Cartesian face fluxes are extensive (already multiplied by face apertures).
"""

from collections import deque
from functools import wraps
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

from models.eos_nasg import p_of_rho_e, c_of_rho_e, primitive_to_conservative_2d
from models.flux_rusanov import (
    exact_star_data_2d, same_material_flux,
)
from models.reconstruction_constant import reconstruct_linear_x, reconstruct_linear_y
from models.interface_reconstruction import (
    FACE_LEFT, FACE_RIGHT, FACE_BOTTOM, FACE_TOP,
    reconstruct_interface_2d, validate_interface_reconstruction_2d,
)
from models.level_set_volume_2d import (
    interface_velocity_segments, volume_normal_mode,
    volume_effective_normal_mode, volume_interface_riemann_method,
)
from models.parallel_numba import numba_enabled_for_size, pack_nasg_materials


def _volume_use_numba(parallel_cfg, shape):
    """Same enabled/threshold rule as the existing Extrapolation kernels."""
    return numba_enabled_for_size(parallel_cfg, shape[0] * shape[1])


def _star_normal_from_riemann_velocity(geometric_normal, star_velocity):
    """Hard-coded velocity direction for extra star-state Riemann solves.

    Orientation is chosen from material 0 toward material 1. For zero
    Riemann velocity only, use the geometric normal (speed remains zero).
    A nonzero tangential velocity STILL defines n_R, as requested.
    """
    speed = float(np.hypot(star_velocity[0], star_velocity[1]))
    if not np.isfinite(speed) or speed <= 1.0e-12:
        return np.array(geometric_normal, dtype=float), True
    nr = np.asarray(star_velocity, dtype=float)/speed
    if float(np.dot(nr, geometric_normal)) < 0.0:
        nr = -nr
    return nr, False


def _numba_nasg_pair(materials):
    gamma, pc, b, q, _cv, valid = pack_nasg_materials(materials)
    if len(valid) < 2 or not valid[0] or not valid[1]:
        raise ValueError("Volume Numba requires material IDs 0 and 1.")
    return gamma[:2], pc[:2], b[:2], q[:2]


class VolumeStateError(ValueError):
    """Volume stage cannot be made physical/conservative at this time step."""


class VolumeDonorlessNewbornError(VolumeStateError):
    """A zero-budget, donorless newborn material region that may be numerical.

    Raised only after the ordinary connected swept-remap finds no donor.
    The RK integrator may remove *microscopic* nodal sign-flip artifacts by
    modifying phi, rebuilding the full geometry, and repeating the remap.
    """
    def __init__(self, message, material, group):
        super().__init__(message)
        self.material = int(material)
        self.group = tuple((int(j), int(i)) for j, i in group)


class VolumeRiemannFailure(VolumeStateError):
    """A non-finite interface Riemann solve, with its failing segment retained.

    Keeping the actual segment avoids parsing debug-log text in the recovery
    path, and works for both the Python and Numba interface solvers.
    """
    def __init__(self, message, index, segment, internal):
        super().__init__(message)
        self.index = int(index)
        self.segment = np.asarray(segment, dtype=float).copy()
        self.cells = _segment_cells(self.segment, bool(internal))


def _raise_zero_area_Q_detail(material, Q, A, geometry):
    """Explain a zero-area material state without discarding any Q.

    Called only on failure, including the Numba state-recovery path. The
    material residual and the RK2 crossing algorithm are left unchanged.
    """
    tol = 1.e-11 * max(float(np.max(np.abs(Q))), 1.0)
    bad = (A <= 0.0) & np.any(np.abs(Q) > tol, axis=-1)
    locations = np.argwhere(bad)
    if len(locations):
        j, i = locations[0]
        # Diagnostic only: inspect the RK states, without modifying any Q.
        # Even if reporting encounters an unexpected shape, preserve the
        # original VolumeStateError below instead of masking the failure.
        try:
            _report_zero_area_rk_stages(material, j, i, Q, geometry, tol)
        except Exception as debug_error:
            print("RK stage diagnostic unavailable:", debug_error, flush=True)
        phi_node = geometry.get("phi_node")
        nearby_phi = (phi_node[j:j + 2, i:i + 2]
                      if phi_node is not None else None)
        raise VolumeStateError(
            f"Material {material} has Q in zero-area cells: "
            f"first cell (i={i}, j={j}), affected={len(locations)}, "
            f"A0={geometry['area_0'][j, i]:.16e}, "
            f"A1={geometry['area_1'][j, i]:.16e}, "
            f"Q={np.array2string(Q[j, i], precision=12)}, "
            f"tol={tol:.4e}, phi_nodes={nearby_phi}")
    raise VolumeStateError(
        f"Material {material} has Q in zero-area cells "
        "(no individual violating cell identified).")



def _report_zero_area_rk_stages(material, j, i, Q_failed, geometry_failed, tol):
    """Diagnostic-only report when a zero-area Q is rejected.

    Read the still-live Python RK frames: neither arrays nor numerical
    settings are modified. In particular, this works with the existing
    compiled Numba Volume kernels because the consistency check is Python.
    """
    import inspect

    targets = {
        "_run_volume", "volume_step_2d", "advance_volume_euler_2d",
        "finish_volume_rk2_2d", "redistribute_volume_crossings_2d",
        "merge_small_volume_cells_2d", "recover_volume_states_2d",
        "_validate_quantities",
    }
    frames = {}
    current = inspect.currentframe()
    try:
        while current is not None:
            name = current.f_code.co_name
            if name in targets and name not in frames:
                # Shallow copy of local *references*, not of the large arrays.
                frames[name] = current.f_locals.copy()
            current = current.f_back
    finally:
        del current

    run = frames.get("volume_step_2d", {})
    driver = frames.get("_run_volume", {})
    rk1 = frames.get("advance_volume_euler_2d", {})
    rk2 = frames.get("finish_volume_rk2_2d", {})
    crossing = frames.get("redistribute_volume_crossings_2d", {})
    merging = frames.get("merge_small_volume_cells_2d", {})

    def stage_phi(geom):
        if geom is run.get("geometry_old"):
            return run.get("phi")
        if geom is run.get("geom_stage"):
            return run.get("phi_stage")
        if geom is run.get("geom_final"):
            return run.get("phi_next")
        if geom is run.get("reinit_geometry"):
            return run.get("phi_reinit")
        return None

    def show(label, q0, q1, geom, phi_field=None):
        if geom is None or q0 is None or q1 is None:
            return
        a0 = float(geom["area_0"][j, i])
        a1 = float(geom["area_1"][j, i])
        q0_cell = np.asarray(q0[j, i])
        q1_cell = np.asarray(q1[j, i])
        print("\n  " + label, flush=True)
        print(f"    A0={a0:.16e}, A1={a1:.16e}", flush=True)
        print("    Q0 [mass, momentum_x, momentum_y, energy] =", np.array2string(
            q0_cell, formatter={"float_kind": lambda v: f"{v:.12e}"}), flush=True)
        print("    Q1 [mass, momentum_x, momentum_y, energy] =", np.array2string(
            q1_cell, formatter={"float_kind": lambda v: f"{v:.12e}"}), flush=True)
        if phi_field is not None:
            print(f"    phi_center={float(phi_field[j, i]):.12e}", flush=True)
        nodes = geom.get("phi_node")
        if nodes is not None:
            print("    phi_nodes (2x2) =", nodes[j:j+2, i:i+2], flush=True)
        if a0 <= 0 and np.any(np.abs(q0_cell) > tol):
            print("    ** MATERIAL 0 Q PRESENT WITH A0=0 **", flush=True)
        if a1 <= 0 and np.any(np.abs(q1_cell) > tol):
            print("    ** MATERIAL 1 Q PRESENT WITH A1=0 **", flush=True)

    print("\n" + "="*75, flush=True)
    print("2D VOLUME RK2 ZERO-AREA Q DIAGNOSTIC", flush=True)
    print(f"Step={run.get('step', '?')}  t^n={driver.get('t', '?')}  "
          f"dt={run.get('delta_t', '?')}  retry={driver.get('retries', '?')}",
          flush=True)
    print(f"Failure: material={material}, cell (i={i}, j={j}), "
          f"Q tolerance={tol:.5e}", flush=True)
    if "x_faces" in run and "y_faces" in run:
        print("Cell center coordinates: x=%.12e, y=%.12e" % (
            0.5*(run["x_faces"][i]+run["x_faces"][i+1]),
            0.5*(run["y_faces"][j]+run["y_faces"][j+1])), flush=True)
    print("Active RK handlers:", ", ".join(name for name in
          ("advance_volume_euler_2d", "finish_volume_rk2_2d",
           "redistribute_volume_crossings_2d", "merge_small_volume_cells_2d")
          if name in frames) or "none (initial/state recovery)", flush=True)

    # The input extensive quantities from the last accepted time step.
    show("[1] INITIAL t^n (accepted)", run.get("Q0"), run.get("Q1"),
         run.get("geometry_old"), run.get("phi"))

    # Raw RK1: use the residual already calculated by the active Euler
    # stage. If that frame has returned, compute the same diagnostic RHS
    # from stored fluxes without modifying the numerical solution.
    if all(k in rk1 for k in ("R0", "R1", "Q0", "Q1", "new_geometry", "delta_t")):
        show("[2] RK1 RAW Euler (before crossing/merging)",
             rk1["Q0"] + rk1["delta_t"]*rk1["R0"],
             rk1["Q1"] + rk1["delta_t"]*rk1["R1"],
             rk1["new_geometry"], run.get("phi_stage"))
    elif all(k in run for k in ("Fx1", "Fy1", "star1", "geom_stage", "geometry_old")):
        try:
            r0, r1 = compute_volume_residual_2d(
                run["geometry_old"], run["Fx1"], run["Fy1"],
                run["star1"], parallel_cfg=run.get("cfg"))
            show("[2] RK1 RAW Euler (before crossing/merging)",
                 run["Q0"] + run["delta_t"]*r0,
                 run["Q1"] + run["delta_t"]*r1,
                 run["geom_stage"], run.get("phi_stage"))
        except Exception as exc:
            print("RK1 raw state unavailable:", exc, flush=True)

    q0_stage = run.get("Q0_stage", rk1.get("new0"))
    q1_stage = run.get("Q1_stage", rk1.get("new1"))
    show("[3] RK1 AFTER crossing/merging", q0_stage, q1_stage,
         run.get("geom_stage"), run.get("phi_stage"))

    if all(k in rk2 for k in ("candidate0", "candidate1", "geometry_new")):
        show("[4] RK2 RAW candidate (before final crossing/merging)",
             rk2["candidate0"], rk2["candidate1"], rk2["geometry_new"],
             run.get("phi_next"))
    elif all(k in run for k in ("Q0_stage", "Q1_stage", "Fx2", "Fy2",
                              "star2", "geom_stage", "geom_final")):
        try:
            r0, r1 = compute_volume_residual_2d(
                run["geom_stage"], run["Fx2"], run["Fy2"],
                run["star2"], parallel_cfg=run.get("cfg"))
            show("[4] RK2 RAW candidate (before final crossing/merging)",
                 0.5*(run["Q0"]+run["Q0_stage"]+run["delta_t"]*r0),
                 0.5*(run["Q1"]+run["Q1_stage"]+run["delta_t"]*r1),
                 run["geom_final"], run.get("phi_next"))
        except Exception as exc:
            print("RK2 raw state unavailable:", exc, flush=True)

    # A failure within crossing/merging has not returned to the main stage.
    # These in-flight arrays show the precise conservative quantities.
    if "Q" in crossing and "new_geometry" in crossing:
        show("[5] IN-FLIGHT crossing redistribution", crossing["Q"][0],
             crossing["Q"][1], crossing["new_geometry"],
             stage_phi(crossing["new_geometry"]))
    if "Q" in merging and "geometry" in merging:
        show("[6] IN-FLIGHT small-cell merging", merging["Q"][0],
             merging["Q"][1], merging["geometry"],
             stage_phi(merging["geometry"]))

    show("[7] RK2 FINAL (if update completed)", run.get("Q0_final"),
         run.get("Q1_final"), run.get("geom_final"), run.get("phi_next"))

    failed = frames.get("recover_volume_states_2d", {})
    if not failed:
        failed = frames.get("_validate_quantities", {})
    show("[8] EXACT ARRAYS CHECKED WHEN FAILURE OCCURRED",
         failed.get("Q0"), failed.get("Q1"), geometry_failed,
         stage_phi(geometry_failed))
    print(f"Offending Q{material} =", np.array2string(
        Q_failed[j, i], precision=12), flush=True)
    print("="*75 + "\n", flush=True)


def _volume_failure_stage_context():
    """Inspect only on failure; find the active RK stage and timestep."""
    import inspect
    frame = inspect.currentframe().f_back
    values = {}
    try:
        while frame is not None:
            if frame.f_code.co_name == "rhs_for_stage":
                values["rk_stage"] = frame.f_locals.get("stage", "unknown")
            elif frame.f_code.co_name == "advance_volume_euler_2d":
                values["rk_stage"] = "RK1 crossing remap"
            elif frame.f_code.co_name == "finish_volume_rk2_2d":
                values["rk_stage"] = "RK2 crossing remap"
            elif frame.f_code.co_name == "volume_step_2d":
                values["step"] = frame.f_locals.get("step", "unknown")
                values["dt"] = frame.f_locals.get("delta_t", "unknown")
            frame = frame.f_back
    finally:
        del frame
    return ", ".join(f"{k}={v}" for k, v in values.items()) or "outside coupled RK2"


def _riemann_debug_primitive(U, pars):
    """NASG primitives computed only while diagnosing a failed interface."""
    gamma, pc, b, q = [float(v) for v in pars]
    rho, mx, my, Et = [float(v) for v in U]
    with np.errstate(all="ignore"):
        u = float(np.divide(mx, rho))
        v = float(np.divide(my, rho))
        e = float(np.divide(Et, rho) - 0.5*(u*u + v*v))
        V = float(np.divide(1.0, rho))
        vb = V - b
        p = float(np.divide((gamma-1.0)*(e-q), vb) - gamma*pc)
        c2 = float(np.divide(gamma*V*V*(p+pc), vb))
        c = float(np.sqrt(c2)) if np.isfinite(c2) and c2 >= 0.0 else float("nan")
    reasons = []
    if not np.all(np.isfinite(U)):
        reasons.append("non-finite conservative component")
    if not rho > 0.0:
        reasons.append("density <= 0")
    if not vb > 0.0:
        reasons.append("1/rho - b <= 0")
    if not p+pc > 0.0:
        reasons.append("p + p_c <= 0")
    if not np.isfinite(c):
        reasons.append("non-finite sound speed")
    return {"rho":rho, "u":u, "v":v, "e":e, "p":p,
            "p_plus_pc":p+pc, "V_minus_b":vb, "c":c, "c2":c2,
            "admissibility": ", ".join(reasons) if reasons else "valid"}


def _save_volume_debug_report(report, cfg, file_key="riemann_debug_file",
                              default_file="volume_riemann_failures.log"):
    """On-failure console + append-only file; never interrupt the solver's error."""
    opts = (cfg or {}).get("multiphase", {}).get("volume_solver", {})
    if opts.get("riemann_debug", True):
        print(report, file=sys.stderr, flush=True)
    outfile = opts.get(file_key, default_file)
    if not outfile:
        return "console only"
    out = Path(str(outfile))
    if not out.is_absolute():
        output = (cfg or {}).get("output", {})
        folder = output.get("folder_name", output.get("prefix", "."))
        out = Path(folder) / out
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as fp:
            fp.write(report + "\n")
    except OSError as exc:
        print(f"Volume debug file not writable: {out}: {exc}", file=sys.stderr, flush=True)
    return str(out)


def _report_invalid_material_state(material, j, i, U, Q, geometry, materials, cfg):
    """Report invalid EOS state, not just the cell index, after Numba recovery."""
    gamma, pc, b, q = _numba_nasg_pair(materials)
    pars = (gamma[material], pc[material], b[material], q[material])
    state = _riemann_debug_primitive(U[j, i], pars)
    a0 = float(geometry['area_0'][j,i])
    a1 = float(geometry['area_1'][j,i])
    A = a0 if material == 0 else a1
    lines = ["", "="*88, "VOLUME INVALID MATERIAL STATE DEBUG (NUMBA STILL ENABLED)",
             f"UTC={datetime.now(timezone.utc).isoformat(timespec='seconds')}",
             f"stage_context: {_volume_failure_stage_context()}",
             f"material={material}, cell=(i={i},j={j}), reason={state['admissibility']}",
             f"A0={a0:.17e}, A1={a1:.17e}, material_area={A:.17e}",
             f"Q={np.array2string(Q[j,i],precision=12,max_line_width=200)}",
             f"U=Q/A={np.array2string(U[j,i],precision=12,max_line_width=200)}",
             f"EOS=(gamma={pars[0]}, p_c={pars[1]}, b={pars[2]}, q={pars[3]})",
             f"rho={state['rho']:.17e}, u={state['u']:.17e}, v={state['v']:.17e}, e={state['e']:.17e}",
             f"p={state['p']:.17e}, p+p_c={state['p_plus_pc']:.17e}, 1/rho-b={state['V_minus_b']:.17e}",
             f"sound_speed={state['c']:.17e}, sound_speed_squared={state['c2']:.17e}"]
    nodal = geometry.get('phi_node')
    if nodal is not None:
        lines.append(f"local_phi_nodes={np.array2string(nodal[j:j+2,i:i+2],precision=10)}")
    lines += ["Keep Q unchanged; investigate previous timestep, tiny areas and redistribution.","="*88, ""]
    path = _save_volume_debug_report("\n".join(lines), cfg)
    return state['admissibility'],path


def _riemann_debug_bracket(left, right, left_params, right_params, axis):
    """Recheck the exact Numba star-pressure bracket for ONE failing segment.

    This is read-only diagnostic work, not a repair or alternate Riemann flux.
    """
    from models.numba_kernels import _riemann_residual, _exact_star4
    L = _riemann_debug_primitive(left, left_params)
    R = _riemann_debug_primitive(right, right_params)
    gl, pcl, bl, ql = [float(v) for v in left_params]
    gr, pcr, br, qr = [float(v) for v in right_params]
    unL, unR = (L["u"], R["u"]) if axis == 0 else (L["v"], R["v"])
    scale = max(abs(L["p"]), abs(R["p"]), abs(pcl), abs(pcr), 1.0)
    vscale = max(abs(unL), abs(unR), L["c"], R["c"], 1.0)
    lines = [f"  Riemann axis={'x' if axis==0 else 'y'}, left-normal-speed={unL:.17e}, right-normal-speed={unR:.17e}, delta_speed={(unR-unL):.17e}",
             f"  pressure_scale={scale:.17e}, velocity_scale={vscale:.17e}"]
    if not all(np.isfinite(v) for v in (scale, vscale, unL, unR, L["p"], R["p"], L["c"], R["c"])):
        return lines + ["  CAUSE: input primitive state or derived wave speed is non-finite."]
    if L["admissibility"] != "valid" or R["admissibility"] != "valid":
        return lines + ["  CAUSE: EOS inadmissible before Riemann solve."]
    if abs(L["p"]-R["p"]) <= 1.e-12*scale and abs(unL-unR) <= 1.e-12*vscale:
        lines.append("  Riemann equal-pressure/equal-velocity shortcut should apply.")
    else:
        floor = max(-pcl, -pcr) + 1.e-11*scale
        lines.append(f"  p_floor={floor:.17e} (strict NASG lower pressure bound)")
        try:
            flo = float(_riemann_residual(
                floor, L["rho"], L["p"], L["c"], gl, pcl, bl,
                R["rho"], R["p"], R["c"], gr, pcr, br, unL, unR))
            lines.append(f"  residual(p_floor)={flo:.17e}")
            if not np.isfinite(flo):
                lines.append("  CAUSE: Riemann residual at pressure floor is NaN/Inf (EOS or numerical evaluation).")
                return lines
            if flo > 0.0:
                lines.append("  CAUSE: NO ADMISSIBLE STAR-PRESSURE ROOT above the pressure floor; possible strong expansion/vacuum criterion.")
                return lines
            pv = 0.5*(L["p"]+R["p"]) - 0.125*(unR-unL)*(L["rho"]+R["rho"])*(L["c"]+R["c"])
            high = max(L["p"], R["p"], pv, floor+scale)
            fhigh = float("nan")
            bracketed = False
            for it in range(100):
                fhigh = float(_riemann_residual(
                    high, L["rho"], L["p"], L["c"], gl, pcl, bl,
                    R["rho"], R["p"], R["c"], gr, pcr, br, unL, unR))
                if fhigh >= 0.0:
                    bracketed = True
                    break
                high = floor + 2.0*(high-floor)
            lines.append(f"  upper_pressure={high:.17e}, residual(upper)={fhigh:.17e}, bracket_attempts={it+1}")
            if not bracketed:
                lines.append("  CAUSE: star-pressure upper bound NOT BRACKETED in 100 expansions (possibly overflow/NaN).")
                return lines
            pstar, speed, starL, starR = _exact_star4(
                left, right, gl, pcl, bl, ql, gr, pcr, br, qr, axis)
            lines.append(f"  Numba replay: p_star={pstar:.17e}, speed_star={speed:.17e}, starL={np.array2string(starL, precision=8)}, starR={np.array2string(starR, precision=8)}")
            if not all(np.all(np.isfinite(a)) for a in (np.asarray([pstar,speed]), starL, starR)):
                lines.append("  CAUSE: pressure was bracketed but bisection, star density or star energy became non-finite.")
            else:
                lines.append("  Individual Numba replay is finite; inspect mismatched execution inputs or post-processing of star arrays.")
        except Exception as exc:
            lines.append(f"  CAUSE: diagnostic replay raised {type(exc).__name__}: {exc}")
    return lines


def _report_riemann_failure(segments, internal_count, U0, U1, Q0, Q1,
                            geometry, phi, materials, cfg, result):
    """Print + save complete input-state diagnostics on failure ONLY.

    The parallel Numba solve has already finished. No parallel thread prints;
    this routine examines failed result rows deterministically in Python.
    """
    opts = (cfg or {}).get("multiphase", {}).get("volume_solver", {})
    velocities, pressures, flux, stars0, stars1, pnormal, snorm, fallback = result
    finite = lambda a: np.all(np.isfinite(a), axis=1) if a.ndim == 2 else np.isfinite(a)
    bad_xy = ~(finite(velocities) & finite(pressures))
    bad_flux = ~finite(flux)
    bad_normal = ~(finite(stars0) & finite(stars1) & finite(pnormal) & finite(snorm))
    bad = bad_xy | bad_flux | bad_normal
    indices = np.flatnonzero(bad)
    max_print = max(1, min(20, int(opts.get("riemann_debug_max_segments", 3))))
    gamma, pc, b, q = _numba_nasg_pair(materials)
    params = [tuple(float(v) for v in row) for row in zip(gamma, pc, b, q)]
    lines = ["", "="*88, "VOLUME RIEMANN FAILURE DEBUG (NUMBA STILL ENABLED)",
             f"UTC: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
             f"stage_context: {_volume_failure_stage_context()}",
             f"segments_total={len(segments)}, failing_segments={len(indices)}, printed={min(max_print,len(indices))}",
             f"bad_xy_count={int(bad_xy.sum())}, bad_G_count={int(bad_flux.sum())}, bad_normal_star_count={int(bad_normal.sum())}",
             f"normal_star_flux_fallback_enabled={_single_pressure_fallback_option(cfg)}",
             f"interface_riemann_method={volume_interface_riemann_method(cfg)}",
             f"normal_mode={volume_effective_normal_mode(cfg)}; "
             + ("HARD-CODED Riemann velocity" if volume_effective_normal_mode(cfg) == "Riemann"
                else "geometric interface normal")
             + " drives rotated star and level-set direction",
             "Arrays are from the SAME Numba kernel call that failed; no states or fluxes have been modified."]
    if len(indices)==0:
        lines.append("WARNING: non-finite result flagged, but no offending segment was identified.")
    for k in indices[:max_print]:
        seg = segments[k]
        c0, c1 = _segment_cells(seg, k < internal_count)
        x_active, y_active = abs(seg[6]) >= 1.e-12, abs(seg[7]) >= 1.e-12
        x_bad = x_active and (not np.isfinite(velocities[k,0]) or not np.isfinite(pressures[k,0]))
        y_bad = y_active and (not np.isfinite(velocities[k,1]) or not np.isfinite(pressures[k,1]))
        which = ",".join(a for a,flag in (("X",x_bad),("Y",y_bad),("G",bad_flux[k]),("NORMAL_STAR",bad_normal[k])) if flag) or "unknown"
        lines += ["-"*88, f"FIRST BAD SEGMENT index={k}, failed_components={which}",
                  f"cell_index=(i={int(seg[0])}, j={int(seg[1])}); type={'internal' if k<internal_count else 'grid_face'}",
                  f"endpoints=({seg[2]:.17e},{seg[3]:.17e}) -> ({seg[4]:.17e},{seg[5]:.17e})",
                  f"interface_normal=(nx={seg[6]:.17e},ny={seg[7]:.17e}), length={seg[8]:.17e}",
                  f"material0_cell=(i={c0[1]},j={c0[0]}), material1_cell=(i={c1[1]},j={c1[0]})",
                  f"x_star_velocity={velocities[k,0]:.17e}, y_star_velocity={velocities[k,1]:.17e}",
                  f"x_star_pressure={pressures[k,0]:.17e}, y_star_pressure={pressures[k,1]:.17e}",
                  f"G_star={np.array2string(flux[k],precision=12,max_line_width=200)}",
                  f"normal_star_direction={np.array2string(snorm[k],precision=12)}, fallback={int(fallback[k])}",
                  f"normal_star_pressure={pnormal[k]:.17e}",
                  f"normal_star_U0={np.array2string(stars0[k],precision=12)}",
                  f"normal_star_U1={np.array2string(stars1[k],precision=12)}"]
        U = [U0[c0], U1[c1]]
        for m, (jj,ii) in enumerate((c0,c1)):
            a0,a1 = float(geometry['area_0'][jj,ii]),float(geometry['area_1'][jj,ii])
            am = a0 if m==0 else a1
            Q = Q0 if m==0 else Q1
            primitive = _riemann_debug_primitive(U[m],params[m])
            lines += [f"  MATERIAL {m} at (i={ii},j={jj})",
                      f"  A0={a0:.17e}, A1={a1:.17e}, material_area={am:.17e}, material_fraction={am/(a0+a1):.17e}",
                      f"  Q{m}={np.array2string(Q[jj,ii],precision=12,max_line_width=200)}",
                      f"  U{m}=Q{m}/A{m}={np.array2string(U[m],precision=12,max_line_width=200)}",
                      f"  phi_cell={phi[jj,ii]:.17e}; phi_3x3_cells={np.array2string(phi[max(jj-1,0):jj+2,max(ii-1,0):ii+2],precision=8)}",
                      f"  EOS=(gamma={params[m][0]},pc={params[m][1]},b={params[m][2]},q={params[m][3]})",
                      f"  primitives={primitive}"]
            nodal = geometry.get("phi_node")
            if nodal is not None:
                lines.append(f"  phi_node_2x2={np.array2string(nodal[jj:jj+2,ii:ii+2],precision=10)}")
        for axis in (0,1):
            if (axis==0 and x_bad) or (axis==1 and y_bad):
                if seg[6+axis] > 0:
                    left,right,lp,rp = U[0],U[1],params[0],params[1]
                    lines.append(f"  {'XY'[axis]}-solve orientation: Material 0 (left) -> Material 1 (right)")
                else:
                    left,right,lp,rp = U[1],U[0],params[1],params[0]
                    lines.append(f"  {'XY'[axis]}-solve orientation: Material 1 (left) -> Material 0 (right)")
                lines.extend(_riemann_debug_bracket(left,right,lp,rp,axis))
        if bad_normal[k] and np.all(np.isfinite(snorm[k])):
            rot0 = _rotate_state(U[0],snorm[k])
            rot1 = _rotate_state(U[1],snorm[k])
            lines.append("  Additional velocity/level-set NORMAL Riemann (rotated x-frame):")
            lines.extend(_riemann_debug_bracket(rot0,rot1,params[0],params[1],0))
    lines += ["-"*88,"Meaning: detailed values above are diagnostics, not a correction.",
              "If pressure-floor residual > 0: no root above the code-imposed pressure floor; a lower-pressure root may exist.",
              "If bracket fails: investigate pressure range, EOS and numerical overflow.",
              "If primitive states fail: investigate previous sub-volume update / tiny area / redistribution.",
              "="*88, ""]
    logpath = _save_volume_debug_report("\n".join(lines), cfg)
    method = volume_interface_riemann_method(cfg)
    failure_kind = ("normal-star" if method == "SingleInterfaceNormal"
                    else "X/Y" if np.any(bad_xy)
                    else "G" if np.any(bad_flux) else "normal-star")
    return int(indices[0]) if len(indices) else -1, failure_kind, logpath



def _single_pressure_fallback_option(cfg):
    """Opt-in normal-star interface flux fallback; legacy off by default."""
    opts = (cfg or {}).get("multiphase", {}).get("volume_solver", {})
    enabled = opts.get("normal_star_flux_fallback", False)
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError("volume_solver.normal_star_flux_fallback must be True or False.")
    return bool(enabled)


def _report_successful_riemann_fallback(segments, mask, raw_velocity,
                                         raw_pressure, result, U0, U1, Q0, Q1,
                                         phi, geometry, materials, cfg):
    """Read-only local record when a failed Cartesian solve was recovered.

    Does not modify the accepted/conservative state. Existing failure reporter
    remains responsible for unrecoverable failures and t^n / RK1 / RK2 snapshots.
    """
    opts = (cfg or {}).get("multiphase", {}).get("volume_solver", {})
    if not opts.get("riemann_fallback_debug", True):
        return
    indices = np.flatnonzero(mask)
    if len(indices) == 0:
        return
    cap = max(1, min(20, int(opts.get("riemann_fallback_debug_max_segments", 2))))
    velocity, pressure, flux, stars0, stars1, pn, selected_n, geometric_fallback = result
    lines = ["", "=" * 92,
             "NORMAL-STAR INTERFACE-FLUX FALLBACK USED (TIMESTEP NOT YET ACCEPTED)",
             f"UTC={datetime.now(timezone.utc).isoformat(timespec='seconds')}",
             f"stage_context: {_volume_failure_stage_context()}",
             f"normal_mode={volume_normal_mode(cfg)}; segments_recovered={len(indices)}",
             "bits: 1=bad X solve; 2=bad Y solve; 4=Riemann velocity normal unavailable -> geometric normal",
             "Mass flux remains zero. Corrected pressure, velocity and pressure work use the same normal-star solve.",
             "This does NOT imply the complete timestep was accepted."]
    gamma, pc, b, q = _numba_nasg_pair(materials)
    params = [tuple(float(x) for x in vals) for vals in zip(gamma, pc, b, q)]
    for k in indices[:cap]:
        seg=segments[k]
        (j0,i0),(j1,i1)=_segment_cells(seg, k < len(geometry['segments']))
        lines.extend([
            "-" * 92,
            f"segment={k}; base_cell=(i={int(seg[0])},j={int(seg[1])}), mask={int(mask[k])}",
            f"material_cells=(i0={i0},j0={j0}; i1={i1},j1={j1})",
            f"geometric_normal={np.array2string(seg[6:8],precision=15)}; selected_normal={np.array2string(selected_n[k],precision=15)}",
            f"raw_XY_pressures={np.array2string(raw_pressure[k],precision=15)}; raw_XY_velocities={np.array2string(raw_velocity[k],precision=15)}",
            f"normal_star_pressure={pn[k]:.17e}; corrected_XY_pressures={np.array2string(pressure[k],precision=15)}",
            f"corrected_velocity={np.array2string(velocity[k],precision=15)}; G_normalstar={np.array2string(flux[k],precision=15)}",
            f"star0={np.array2string(stars0[k],precision=15)}; star1={np.array2string(stars1[k],precision=15)}",
        ])
        # Report the direct inputs and 3x3 context using accepted stage arrays.
        for m, (jj,ii) in enumerate(((j0,i0),(j1,i1))):
            pars=params[m]
            Ur=U0 if m==0 else U1
            Qr=Q0 if m==0 else Q1
            area=geometry[f"area_{m}"]
            lines.extend([
                f"MATERIAL {m}: A={area[jj,ii]:.17e} at (i={ii},j={jj})",
                f"U={np.array2string(Ur[jj,ii],precision=15)}; Q={np.array2string(Qr[jj,ii],precision=15)}",
                f"primitives={_riemann_debug_primitive(Ur[jj,ii],pars)}",
                f"phi_3x3={np.array2string(phi[max(jj-1,0):jj+2,max(ii-1,0):ii+2],precision=12)}",
                f"A{m}_3x3={np.array2string(area[max(jj-1,0):jj+2,max(ii-1,0):ii+2],precision=12)}",
                f"Q{m}_3x3={np.array2string(Qr[max(jj-1,0):jj+2,max(ii-1,0):ii+2],precision=12)}",
            ])
    lines += ["="*92, ""]
    # Keep the fallback log independent of the fatal-failure diagnostic file.
    # Do not allow logging errors to interrupt a conservative flux calculation.
    try:
        _save_volume_debug_report("\n".join(lines), cfg,
                                  file_key="riemann_fallback_debug_file",
                                  default_file="volume_riemann_fallbacks.log")
    except Exception as exc:
        print(f"Nonfatal fallback logging error: {exc}", file=sys.stderr, flush=True)


def _volume_riemann_result(segments, velocity, pressure, flux, star0, star1,
                           normal_pressure, star_normals, star_fallback,
                           flux_fallback_mask, raw_velocity, raw_pressure,
                           mode, method="Directional"):
    return {
        "segments": segments, "velocities": velocity, "pressure": pressure,
        "flux": flux, "star_0": star0, "star_1": star1,
        "normal_pressure": normal_pressure, "star_normals": star_normals,
        "star_normal_fallback": star_fallback, "normal_mode": mode,
        "interface_riemann_method": method,
        "normal_star_flux_fallback_mask": flux_fallback_mask,
        "normal_star_flux_fallback_count": int(np.count_nonzero(flux_fallback_mask)),
        "directional_pressure_raw": raw_pressure,
        "directional_velocities_raw": raw_velocity,
        "interface_velocities": (velocity if mode == "Riemann" else
          np.sum(velocity * segments[:,6:8], axis=1)[:,None] * segments[:,6:8]),
    }

def reconstruct_volume_geometry_2d(phi, x_faces, y_faces, cfg):
    """Reconstruct geometry using exactly the Part-1 interface module."""
    radius = cfg.get("multiphase", {}).get("volume_level_set", {}).get(
        "node_band_radius", 5)
    geometry = reconstruct_interface_2d(
        phi, x_faces, y_faces, node_band_radius=radius)
    validate_interface_reconstruction_2d(geometry, x_faces, y_faces)
    return geometry


def _mesh_area(geometry):
    return geometry["area_0"] + geometry["area_1"]


def _admissible(U, eos):
    """Check a subcell's conservative state without clipping its pressure."""
    U = np.asarray(U, dtype=float)
    if U.shape != (4,) or not np.all(np.isfinite(U)) or U[0] <= 0.0:
        return False
    rho = U[0]
    e = U[3] / rho - 0.5 * ((U[1] / rho)**2 + (U[2] / rho)**2)
    try:
        p = float(p_of_rho_e(rho, e, eos))
        pc = float(eos.get("nasg", eos)["p_c"])
        b = float(eos.get("nasg", eos)["b"])
    except (ValueError, KeyError, FloatingPointError, ZeroDivisionError):
        return False
    return np.isfinite(p) and p + pc > 0.0 and 1.0 - b*rho > 0.0


def _validate_quantities(Q0, Q1, geometry, materials, parallel_cfg=None):
    area = _mesh_area(geometry)
    if _volume_use_numba(parallel_cfg, area.shape):
        # Compiled physical-state validation, including zero-area Q checks.
        recover_volume_states_2d(Q0, Q1, geometry, materials,
                                 parallel_cfg=parallel_cfg)
        return
    for material, Q in enumerate((Q0, Q1)):
        if Q.shape != area.shape + (4,) or not np.all(np.isfinite(Q)):
            raise ValueError("Volume: Q0/Q1 must have finite shape (ny,nx,4).")
        A = geometry[f"area_{material}"]
        absent = A <= 0.0
        if np.any(np.abs(Q[absent]) > 1.e-11 * max(float(np.max(np.abs(Q))), 1.0)):
            _raise_zero_area_Q_detail(material, Q, A, geometry)
        for j, i in np.argwhere(~absent):
            if not _admissible(Q[j, i] / A[j, i], materials[material]):
                raise VolumeStateError(f"Material {material} invalid in cell ({i},{j}).")


def initialize_volume_state_2d(U, material_id, geometry, materials,
                               x_cells=None, y_cells=None):
    """Initialize Q0 and Q1 from the existing single-state Cartesian field.

    A cut cell has a second material not present in its old cell-centered U.
    Its initial state is drawn from the nearest cell center of THAT material
    (without changing the input U). The reference cases should be well
    resolved; otherwise provide initialized Q arrays explicitly.
    """
    U = np.asarray(U, dtype=float)
    ids = np.asarray(material_id, dtype=int)
    A = _mesh_area(geometry)
    if U.shape != A.shape + (4,) or ids.shape != A.shape:
        raise ValueError("Volume initialization: inconsistent U/ID/geometry shapes.")
    if not np.all(np.isin(ids, [0, 1])):
        raise ValueError("Volume initialization: only material IDs 0 and 1 supported.")
    ny, nx = A.shape
    xx = np.arange(nx) if x_cells is None else np.asarray(x_cells, dtype=float)
    yy = np.arange(ny) if y_cells is None else np.asarray(y_cells, dtype=float)
    if xx.shape != (nx,) or yy.shape != (ny,):
        raise ValueError("Volume initialization: invalid cell coordinate shapes.")
    X, Y = np.meshgrid(xx, yy)
    Q = np.zeros((2, ny, nx, 4), dtype=float)
    for m in (0, 1):
        areas = geometry[f"area_{m}"]
        known = np.argwhere(ids == m)
        if not len(known) and np.any(areas > 0):
            raise VolumeStateError(f"Cannot initialize material {m}: no center-state samples.")
        for j, i in np.argwhere(areas > 0):
            if ids[j, i] == m:
                state = U[j, i]
            else:
                dsq = (X[known[:, 0], known[:, 1]] - X[j, i])**2
                dsq += (Y[known[:, 0], known[:, 1]] - Y[j, i])**2
                k = int(np.argmin(dsq))
                state = U[tuple(known[k])]
            if not _admissible(state, materials[m]):
                raise VolumeStateError(f"Initialization: invalid material {m} state.")
            Q[m, j, i] = areas[j, i] * state
    return Q[0], Q[1]


def recover_volume_states_2d(Q0, Q1, geometry, materials, parallel_cfg=None):
    """Return U0/U1 arrays; absent material cells remain zero, not ghost states."""
    area = _mesh_area(geometry)
    if _volume_use_numba(parallel_cfg, area.shape):
        for m, Q in enumerate((Q0, Q1)):
            A = geometry[f"area_{m}"]
            if Q.shape != area.shape + (4,):
                raise ValueError("recover_volume_states_2d: incompatible quantities.")
            if not np.all(np.isfinite(Q)):
                raise VolumeStateError("Non-finite extensive quantity detected.")
            if np.any(np.abs(Q[A <= 0]) > 1.e-11 * max(float(np.max(np.abs(Q))), 1.0)):
                _raise_zero_area_Q_detail(m, Q, A, geometry)
        from models.numba_volume_kernels import volume_recover_kernel
        gamma, pc, b, q = _numba_nasg_pair(materials)
        U0, U1, bad = volume_recover_kernel(
            Q0, Q1, geometry["area_0"], geometry["area_1"], gamma, pc, b, q)
        if np.any(bad):
            m, j, i = np.argwhere(bad)[0]
            reason, logfile = _report_invalid_material_state(
                int(m), int(j), int(i), (U0, U1)[m], (Q0, Q1)[m],
                geometry, materials, parallel_cfg)
            raise VolumeStateError(
                f"Material {m} invalid in cell ({i},{j}); "
                f"{reason}. Detailed log: {logfile}")
        return U0, U1
    result = []
    for m, Q in enumerate((Q0, Q1)):
        A = geometry[f"area_{m}"]
        if Q.shape != area.shape + (4,):
            raise ValueError("recover_volume_states_2d: incompatible quantities.")
        if not np.all(np.isfinite(Q)):
            raise VolumeStateError("Non-finite extensive quantity detected.")
        if np.any(np.abs(Q[A <= 0]) > 1.e-11 * max(float(np.max(np.abs(Q))), 1.0)):
            _raise_zero_area_Q_detail(m, Q, A, geometry)
        U = np.zeros_like(Q)
        mask = A > 0
        U[mask] = Q[mask] / A[mask, None]
        for j, i in np.argwhere(mask):
            if not _admissible(U[j, i], materials[m]):
                raise VolumeStateError(f"Material {m} invalid in cell ({i},{j}).")
        if np.any(~np.isfinite(Q)):
            raise VolumeStateError("Non-finite extensive quantity detected.")
        result.append(U)
    return tuple(result)


def representative_volume_state_2d(U0, U1, geometry, material_id=None):
    """Auxiliary legacy U field; Q0 and Q1 remain the authoritative states."""
    if material_id is None:
        use_one = geometry["area_1"] > geometry["area_0"]
    else:
        use_one = np.asarray(material_id) == 1
    return np.where(use_one[..., None], U1, U0)


def _segment_cells(segment, internal):
    """Cells on the material-0 and material-1 sides of one oriented segment."""
    i, j = int(segment[0]), int(segment[1])
    if internal:
        return (j, i), (j, i)
    x1, y1, x2, y2, nx, ny = segment[2:8]
    if abs(x1 - x2) < 1.e-13 * max(1.0, abs(x1), abs(x2)):
        left, right = (j, i), (j, i + 1)
        return (left, right) if nx > 0 else (right, left)
    if abs(y1 - y2) < 1.e-13 * max(1.0, abs(y1), abs(y2)):
        bottom, top = (j, i), (j + 1, i)
        return (bottom, top) if ny > 0 else (top, bottom)
    raise VolumeStateError("An interface-on-grid-face segment must be axis aligned.")


def _rotate_state(U, normal, inverse=False):
    """Rotate 2D momentum into the (normal,tangent) frame or back."""
    nx, ny = normal
    out = np.asarray(U, dtype=float).copy()
    if inverse:
        out[1], out[2] = nx*U[1] - ny*U[2], ny*U[1] + nx*U[2]
    else:
        out[1], out[2] = nx*U[1] + ny*U[2], -ny*U[1] + nx*U[2]
    return out


def compute_segment_riemann_2d(Q0, Q1, phi, geometry, x_faces,
                               y_faces, materials, segments=None, parallel_cfg=None):
    """Star data and moving G on internal and face-aligned interfaces.

    SingleInterfaceNormal uses ONLY the level-set geometric normal for one
    exact Riemann solve, then G=[0,p*n_x,p*n_y,p*u_n].

    In Directional mode, the geometric normal ALWAYS determines pressure-force projections and
    segment areas. The selected mode determines the extra rotated Riemann
    solve and level-set velocity. With optional normal_star_flux_fallback,
    nonfinite Cartesian X/Y stars are replaced by a *single* admissible
    normal-star pressure/velocity before the timestep-retry mechanism fires.
    If the velocity-derived Riemann normal itself is undefined, this emergency
    path uses the geometric normal instead (recorded in a diagnostic bitmask).
    """
    if segments is None:
        segments = interface_velocity_segments(phi, geometry, x_faces, y_faces)
    segments = np.asarray(segments, dtype=float)
    if segments.ndim != 2 or segments.shape[1] != 9:
        raise ValueError("Segment data must have shape (N,9).")
    method = volume_interface_riemann_method(parallel_cfg)
    mode = volume_effective_normal_mode(parallel_cfg)
    single_interface = (method == "SingleInterfaceNormal")
    enable_fallback = _single_pressure_fallback_option(parallel_cfg)
    internal_count = len(geometry["segments"])
    if len(segments) < internal_count:
        raise ValueError("Riemann segments omit reconstructed internal segments.")
    U0, U1 = recover_volume_states_2d(
        Q0, Q1, geometry, materials, parallel_cfg=parallel_cfg)
    nseg = len(segments)
    if _volume_use_numba(parallel_cfg, Q0.shape[:2]):
        from models.numba_volume_kernels import volume_segment_kernel
        if (not np.all(np.isfinite(segments)) or
                np.any(abs(np.linalg.norm(segments[:, 6:8], axis=1)-1.0) > 1.e-9)):
            raise VolumeStateError("Interface segment has invalid geometry or normal.")
        # The compiled loop trusts the same valid cell indices/topology that
        # the serial _segment_cells() checks. Validate before indexing U.
        ny_cells, nx_cells = Q0.shape[:2]
        for k, seg in enumerate(segments):
            c0, c1 = _segment_cells(seg, k < internal_count)
            if any(not (0 <= c[0] < ny_cells and 0 <= c[1] < nx_cells)
                   for c in (c0, c1)):
                raise VolumeStateError("Interface segment refers outside the grid.")
        gamma, pc, b, q = _numba_nasg_pair(materials)
        (velocity, pressure, flux, star0, star1, normal_pressure,
         star_normals, star_fallback, flux_fallback_mask,
         raw_velocity, raw_pressure) = volume_segment_kernel(
            segments, internal_count, U0, U1, gamma, pc, b, q,
            0 if mode == "Riemann" else 1, enable_fallback, single_interface)
        result = (velocity, pressure, flux, star0, star1, normal_pressure,
                  star_normals, star_fallback)
        if not all(np.all(np.isfinite(v)) for v in result[:-1]):
            first, which, logpath = _report_riemann_failure(
                segments, internal_count, U0, U1, Q0, Q1,
                geometry, phi, materials, parallel_cfg, result)
            if single_interface and first >= 0:
                raise VolumeRiemannFailure(
                    f"Non-finite Numba {which} interface Riemann result: "
                    f"first segment={first}. Detailed log: {logpath}",
                    first, segments[first], first < internal_count)
            raise VolumeStateError(
                f"Non-finite Numba {which} interface Riemann result: "
                f"first segment={first}. Detailed log: {logpath}")
        if np.any(flux_fallback_mask):
            _report_successful_riemann_fallback(
                segments, flux_fallback_mask, raw_velocity, raw_pressure,
                result, U0, U1, Q0, Q1, phi, geometry, materials, parallel_cfg)
        return _volume_riemann_result(
            segments, velocity, pressure, flux, star0, star1, normal_pressure,
            star_normals, star_fallback, flux_fallback_mask,
            raw_velocity, raw_pressure, mode, method)
    velocity = np.zeros((nseg, 2))
    pressure = np.zeros((nseg, 2))
    flux = np.zeros((nseg, 4))
    star0 = np.zeros((nseg, 4))
    star1 = np.zeros((nseg, 4))
    normal_pressure = np.zeros(nseg)
    star_normals = np.zeros((nseg, 2))
    star_fallback = np.zeros(nseg, dtype=np.uint8)
    flux_fallback_mask = np.zeros(nseg, dtype=np.uint8)
    raw_velocity = np.zeros((nseg, 2))
    raw_pressure = np.zeros((nseg, 2))
    for k, segment in enumerate(segments):
        normal = segment[6:8]
        if not np.isclose(np.linalg.norm(normal), 1.0, atol=1.e-9):
            raise VolumeStateError(f"Interface segment {k} has invalid normal.")
        c0, c1 = _segment_cells(segment, k < internal_count)
        try:
            UL, UR = U0[c0], U1[c1]
        except IndexError as exc:
            raise VolumeStateError("Interface segment refers outside the grid.") from exc
        if not _admissible(UL, materials[0]) or not _admissible(UR, materials[1]):
            raise VolumeStateError(f"Missing material state for interface segment {k}.")

        if single_interface:
            # ONE exact Riemann solve along the level-set geometric normal.
            # Both momentum components and pressure work use the same p*, u_n*.
            # No X/Y directional Riemann call is performed in this method.
            Lrot = _rotate_state(UL, normal)
            Rrot = _rotate_state(UR, normal)
            try:
                pn, vn, s0, s1 = exact_star_data_2d(
                    Lrot, Rrot, materials[0], materials[1], "x")
            except (ValueError, RuntimeError) as exc:
                if ("no Riemann solution" not in str(exc) and
                        "failed to bracket p_star" not in str(exc)):
                    raise
                pn, vn = np.nan, np.nan
                s0 = s1 = np.full(4, np.nan)
            nx, ny = float(normal[0]), float(normal[1])
            normal_pressure[k] = pn
            star_normals[k] = normal
            star0[k] = _rotate_state(s0, normal, inverse=True)
            star1[k] = _rotate_state(s1, normal, inverse=True)
            velocity[k] = [vn*nx, vn*ny]
            pressure[k] = [pn, pn]
            flux[k] = [0.0, pn*nx, pn*ny, pn*vn]
            # These are NOT calculated in the single-normal method.
            raw_velocity[k] = np.nan
            raw_pressure[k] = np.nan
            continue

        # Directional Riemann states must be ordered in positive x or y,
        # not always in numerical material-ID order.
        for axis, direction in enumerate(("x", "y")):
            if abs(normal[axis]) < 1.e-12:
                velocity[k, axis] = 0.0  # tangential speed is immaterial here
                continue
            if normal[axis] > 0:
                left, right, eL, eR = UL, UR, materials[0], materials[1]
            else:
                left, right, eL, eR = UR, UL, materials[1], materials[0]
            if enable_fallback:
                try:
                    p, un, _, _ = exact_star_data_2d(left, right, eL, eR, direction)
                except (ValueError, RuntimeError) as exc:
                    # Only rescue failure to find/bracket an exact pressure;
                    # never hide an invalid NASG input-state exception.
                    if "no Riemann solution" not in str(exc) and "failed to bracket p_star" not in str(exc):
                        raise
                    p, un = np.nan, np.nan
            else:
                p, un, _, _ = exact_star_data_2d(left, right, eL, eR, direction)
            pressure[k, axis] = p
            velocity[k, axis] = un
        if abs(normal[0]) < 1.e-12:
            pressure[k, 0] = pressure[k, 1]
        if abs(normal[1]) < 1.e-12:
            pressure[k, 1] = pressure[k, 0]
        raw_pressure[k] = pressure[k]
        raw_velocity[k] = velocity[k]
        failed_axes = ((1 if not np.isfinite(pressure[k,0]) or not np.isfinite(velocity[k,0]) else 0)
                       | (2 if not np.isfinite(pressure[k,1]) or not np.isfinite(velocity[k,1]) else 0))
        px, py = pressure[k]
        ux, vy = velocity[k]
        nx, ny = normal
        # Use selected interface motion consistently for pressure work and
        # level-set displacement; physical segment orientation stays geometric.
        if mode == "Riemann":
            u_interface, v_interface = ux, vy
            n_r, fell_back = _star_normal_from_riemann_velocity(
                normal, velocity[k])
        else:
            un = ux*nx + vy*ny
            u_interface, v_interface = un*nx, un*ny
            n_r, fell_back = np.array(normal, dtype=float), False
        flux[k] = [0.0, px*nx, py*ny,
                   px*u_interface*nx + py*v_interface*ny]
        star_normals[k] = n_r
        star_fallback[k] = int(fell_back)
        Lrot = _rotate_state(UL, n_r)
        Rrot = _rotate_state(UR, n_r)
        if enable_fallback and failed_axes:
            try:
                pn, vn, s0, s1 = exact_star_data_2d(
                    Lrot, Rrot, materials[0], materials[1], "x")
            except (ValueError, RuntimeError) as exc:
                if "no Riemann solution" not in str(exc) and "failed to bracket p_star" not in str(exc):
                    raise
                pn, vn = np.nan, np.nan
                s0 = s1 = np.full(4, np.nan)
        else:
            pn, vn, s0, s1 = exact_star_data_2d(
                Lrot, Rrot, materials[0], materials[1], "x")
        star0[k] = _rotate_state(s0, n_r, inverse=True)
        star1[k] = _rotate_state(s1, n_r, inverse=True)
        normal_pressure[k] = pn
        if enable_fallback and failed_axes:
            valid = (np.isfinite(pn) and np.isfinite(vn) and
                     pn + float(materials[0].get("nasg", materials[0])["p_c"]) > 0.0 and
                     pn + float(materials[1].get("nasg", materials[1])["p_c"]) > 0.0 and
                     np.all(np.isfinite(star0[k])) and np.all(np.isfinite(star1[k])))
            if valid:
                mask = failed_axes
                if mode == "Riemann" and fell_back:
                    mask |= 4
                flux_fallback_mask[k] = mask
                velocity[k] = vn*n_r
                pressure[k] = pn
                flux[k] = [0.0, pn*nx, pn*ny, pn*vn*np.dot(n_r, normal)]
    result = (velocity, pressure, flux, star0, star1, normal_pressure,
              star_normals, star_fallback)
    if not all(np.all(np.isfinite(v)) for v in result[:-1]):
        first, which, logpath = _report_riemann_failure(
            segments, internal_count, U0, U1, Q0, Q1, geometry, phi,
            materials, parallel_cfg, result)
        if single_interface and first >= 0:
            raise VolumeRiemannFailure(
                f"Non-finite Python {which} interface Riemann result: "
                f"first segment={first}. Detailed log: {logpath}",
                first, segments[first], first < internal_count)
        raise VolumeStateError(
            f"Non-finite Python {which} interface Riemann result: "
            f"first segment={first}. Detailed log: {logpath}")
    if np.any(flux_fallback_mask):
        _report_successful_riemann_fallback(
            segments, flux_fallback_mask, raw_velocity, raw_pressure,
            result, U0, U1, Q0, Q1, phi, geometry, materials, parallel_cfg)
    return _volume_riemann_result(
        segments, velocity, pressure, flux, star0, star1, normal_pressure,
        star_normals, star_fallback, flux_fallback_mask,
        raw_velocity, raw_pressure, mode, method)


def make_volume_level_set_provider_2d(Q0, Q1, Q0_stage, Q1_stage,
                                      x_faces, y_faces, materials, cfg):
    """Connect actual Volume Riemann velocities to the existing Part-2 API.

    Stage quantities must be supplied independently; never silently freeze
    the RK1 states for RK2 after the interface has moved.
    """
    def provider(phi_stage, segments, stage):
        if stage == 1:
            q0, q1 = Q0, Q1
        elif stage == 2:
            q0, q1 = Q0_stage, Q1_stage
        else:
            raise ValueError("Only SSP-RK2 stages 1 and 2 are supported.")
        geometry = reconstruct_volume_geometry_2d(
            phi_stage, x_faces, y_faces, cfg)
        result = compute_segment_riemann_2d(
            q0, q1, phi_stage, geometry, x_faces, y_faces,
            materials, segments=segments, parallel_cfg=cfg)
        return result["velocities"]
    return provider


def _boundary_ghost(U, material, side, materials, cfg):
    """Use existing boundary-condition specifications, without editing Euler."""
    from models.bc_apply_2d import _spec, _kind
    name = {"L": "bc_x0", "R": "bc_xmax",
            "B": "bc_y0", "T": "bc_ymax"}[side]
    spec = _spec(cfg, name)
    kind = _kind(spec)
    if kind == "outlet":
        return U.copy()
    if kind == "wall":
        out = U.copy()
        out[1 if side in ("L", "R") else 2] *= -1
        return out
    mid = int(spec.get("material_id", material))
    if mid != material:
        raise NotImplementedError("Inlet with different material requires Volume boundary coupling.")
    return primitive_to_conservative_2d(
        spec["rho"], spec["u"], spec["v"], spec["p"], materials[material])


def compute_volume_face_fluxes_2d(Q0, Q1, geometry, materials, cfg):
    """Shared extensive same-material selected fluxes on all Cartesian faces.

    Fx: (2,ny,nx+1,4), Fy: (2,ny+1,nx,4), oriented in +x/+y.
    Fluxes on exact material-interface-aligned faces are ZERO: their pressure
    interaction is accounted for once in the oriented interface segment sum.
    Boundary faces use the project's existing outlet/wall/inlet definitions.
    """
    U = recover_volume_states_2d(
        Q0, Q1, geometry, materials, parallel_cfg=cfg)
    ny, nx = geometry["area_0"].shape
    navier = cfg.get("space", {}).get("navier_stokes", {})
    flux_method = navier.get("flux", "Rusanov")
    flux_name = str(flux_method).strip().lower()
    if flux_name not in ("rusanov", "llf", "roe"):
        raise ValueError("Volume flux must be Rusanov or Roe.")
    flux_code = 1 if flux_name == "roe" else 0
    reconstruction_cfg = navier.get("reconstruction", {"type": "Constant"})
    from models.rhs_euler_2d import _reconstruction_type
    reconstruction = _reconstruction_type(reconstruction_cfg)
    if reconstruction not in ("constant", "linear"):
        raise ValueError("Volume reconstruction must be Constant or Linear.")

    # In Volume mode, reconstruct the material's *own* recovered state,
    # never the mixed representative state. Keep cut cells and neighbors
    # first order, just as in the 1D Volume reconstruction.
    x_minus = x_plus = y_minus = y_plus = None
    if reconstruction == "linear":
        cell_area = geometry["area_0"] + geometry["area_1"]
        x_minus, x_plus, y_minus, y_plus = [], [], [], []
        # Rectangular face lengths store exact local widths for nonuniform meshes.
        dx = geometry["face_total_length"][0, :, FACE_BOTTOM]
        dy = geometry["face_total_length"][:, 0, FACE_LEFT]
        for m in (0, 1):
            full = np.isclose(geometry[f"area_{m}"], cell_area,
                              rtol=1.e-12, atol=0.0)
            ids = np.full((ny, nx), m, dtype=int)
            UL, UR = reconstruct_linear_x(
                U[m], dx, materials, ids, reconstruction_cfg, active_mask=full)
            UB, UT = reconstruct_linear_y(
                U[m], dy, materials, ids, reconstruction_cfg, active_mask=full)
            x_minus.append(UL); x_plus.append(UR)
            y_minus.append(UB); y_plus.append(UT)
        x_minus, x_plus = np.asarray(x_minus), np.asarray(x_plus)
        y_minus, y_plus = np.asarray(y_minus), np.asarray(y_plus)
    if _volume_use_numba(cfg, (ny, nx)):
        from models.numba_volume_kernels import volume_face_kernel
        f0, f1 = geometry["face_length_0"], geometry["face_length_1"]
        for face in (f0, f1):
            if (not np.allclose(face[:, :-1, FACE_RIGHT], face[:, 1:, FACE_LEFT],
                                rtol=1.e-9, atol=1.e-12)
                    or not np.allclose(face[:-1, :, FACE_TOP], face[1:, :, FACE_BOTTOM],
                                       rtol=1.e-9, atol=1.e-12)):
                raise VolumeStateError("Inconsistent material aperture on face.")
        gamma, pc, b, q = _numba_nasg_pair(materials)
        Fx, Fy = volume_face_kernel(
            U[0], U[1], f0, f1, gamma, pc, b, q, flux_code,
            x_minus, x_plus, y_minus, y_plus)
        # Reuse the original Python boundary-condition logic, which includes
        # outlet, wall and same-material inlet specifications.
        for m, face in enumerate((f0, f1)):
            for j in range(ny):
                if face[j, 0, FACE_LEFT] > 0:
                    ghost = _boundary_ghost(U[m][j, 0], m, "L", materials, cfg)
                    Fx[m, j, 0] = face[j, 0, FACE_LEFT] * same_material_flux(
                        ghost, U[m][j, 0], materials[m], "x", flux_method)
                if face[j, nx-1, FACE_RIGHT] > 0:
                    ghost = _boundary_ghost(U[m][j, nx-1], m, "R", materials, cfg)
                    Fx[m, j, nx] = face[j, nx-1, FACE_RIGHT] * same_material_flux(
                        U[m][j, nx-1], ghost, materials[m], "x", flux_method)
            for i in range(nx):
                if face[0, i, FACE_BOTTOM] > 0:
                    ghost = _boundary_ghost(U[m][0, i], m, "B", materials, cfg)
                    Fy[m, 0, i] = face[0, i, FACE_BOTTOM] * same_material_flux(
                        ghost, U[m][0, i], materials[m], "y", flux_method)
                if face[ny-1, i, FACE_TOP] > 0:
                    ghost = _boundary_ghost(U[m][ny-1, i], m, "T", materials, cfg)
                    Fy[m, ny, i] = face[ny-1, i, FACE_TOP] * same_material_flux(
                        U[m][ny-1, i], ghost, materials[m], "y", flux_method)
        return Fx, Fy
    Fx = np.zeros((2, ny, nx + 1, 4))
    Fy = np.zeros((2, ny + 1, nx, 4))
    for m in (0, 1):
        face = geometry[f"face_length_{m}"]
        for j in range(ny):
            for i in range(nx + 1):
                if i == 0:
                    aperture = face[j, 0, FACE_LEFT]
                    if aperture > 0:
                        inside = U[m][j, 0]
                        ghost = _boundary_ghost(inside, m, "L", materials, cfg)
                        Fx[m, j, i] = aperture * same_material_flux(
                            ghost, inside, materials[m], "x", flux_method)
                elif i == nx:
                    aperture = face[j, nx-1, FACE_RIGHT]
                    if aperture > 0:
                        inside = U[m][j, nx-1]
                        ghost = _boundary_ghost(inside, m, "R", materials, cfg)
                        Fx[m, j, i] = aperture * same_material_flux(
                            inside, ghost, materials[m], "x", flux_method)
                else:
                    a, b = face[j, i-1, FACE_RIGHT], face[j, i, FACE_LEFT]
                    if not np.isclose(a, b, rtol=1.e-9, atol=1.e-12):
                        raise VolumeStateError("Inconsistent material aperture on x-face.")
                    if a > 0:
                        Fx[m, j, i] = a * same_material_flux(
                            (x_minus[m,j,i] if x_minus is not None else U[m][j,i-1]),
                            (x_plus[m,j,i] if x_plus is not None else U[m][j,i]),
                            materials[m], "x", flux_method)
        for j in range(ny + 1):
            for i in range(nx):
                if j == 0:
                    aperture = face[0, i, FACE_BOTTOM]
                    if aperture > 0:
                        inside = U[m][0, i]
                        ghost = _boundary_ghost(inside, m, "B", materials, cfg)
                        Fy[m, j, i] = aperture * same_material_flux(
                            ghost, inside, materials[m], "y", flux_method)
                elif j == ny:
                    aperture = face[ny-1, i, FACE_TOP]
                    if aperture > 0:
                        inside = U[m][ny-1, i]
                        ghost = _boundary_ghost(inside, m, "T", materials, cfg)
                        Fy[m, j, i] = aperture * same_material_flux(
                            inside, ghost, materials[m], "y", flux_method)
                else:
                    a, b = face[j-1, i, FACE_TOP], face[j, i, FACE_BOTTOM]
                    if not np.isclose(a, b, rtol=1.e-9, atol=1.e-12):
                        raise VolumeStateError("Inconsistent material aperture on y-face.")
                    if a > 0:
                        Fy[m, j, i] = a * same_material_flux(
                            (y_minus[m,j,i] if y_minus is not None else U[m][j-1,i]),
                            (y_plus[m,j,i] if y_plus is not None else U[m][j,i]),
                            materials[m], "y", flux_method)
    return Fx, Fy


def compute_volume_residual_2d(geometry, flux_x, flux_y, star_data, parallel_cfg=None):
    """Extensive dQ/dt. All interior contributions cancel across materials."""
    ny, nx = geometry["area_0"].shape
    Fx = np.asarray(flux_x, dtype=float)
    Fy = np.asarray(flux_y, dtype=float)
    if Fx.shape != (2, ny, nx+1, 4) or Fy.shape != (2, ny+1, nx, 4):
        raise ValueError("Volume RHS needs extensive x/y flux arrays of correct shapes.")
    if not np.all(np.isfinite(Fx)) or not np.all(np.isfinite(Fy)):
        raise VolumeStateError("Volume fixed-face fluxes are not finite.")
    residual = Fx[:, :, :-1] - Fx[:, :, 1:]
    residual += Fy[:, :-1] - Fy[:, 1:]
    segments = star_data["segments"]
    G = star_data["flux"]
    if G.shape != (len(segments), 4):
        raise ValueError("Invalid moving-interface flux array shape.")
    if not np.all(np.isfinite(G)) or np.any(G[:, 0] != 0):
        raise VolumeStateError("Moving interface has nonfinite flux or mass transfer.")
    internal_count = len(geometry["segments"])
    if _volume_use_numba(parallel_cfg, (ny, nx)):
        from models.numba_volume_kernels import volume_residual_kernel
        return volume_residual_kernel(Fx, Fy, segments, G, internal_count)
    for k, seg in enumerate(segments):
        c0, c1 = _segment_cells(seg, k < internal_count)
        contribution = seg[8] * G[k]
        residual[0, c0[0], c0[1]] -= contribution
        residual[1, c1[0], c1[1]] += contribution
    return residual[0], residual[1]


def _material_neighbors(j, i, old_area, new_area, old_face, new_face,
                        stage_area=None, stage_face=None):
    """4-connected same-material paths across the supplied RK geometries.

    The optional stage geometry keeps paths through a sub-volume that exists
    only at RK1. Without it, retain the original old/new connectivity used
    by RK1 crossings and small-cell merging.
    """
    ny, nx = old_area.shape
    candidates = ((j, i-1, FACE_LEFT, FACE_RIGHT),
                  (j, i+1, FACE_RIGHT, FACE_LEFT),
                  (j-1, i, FACE_BOTTOM, FACE_TOP),
                  (j+1, i, FACE_TOP, FACE_BOTTOM))
    for jj, ii, first, last in candidates:
        if not (0 <= jj < ny and 0 <= ii < nx):
            continue
        if (old_area[jj, ii] <= 0 and new_area[jj, ii] <= 0
                and (stage_area is None or stage_area[jj, ii] <= 0)):
            continue
        if stage_face is None:
            # Preserve the existing two-geometry search for RK1/reinit.
            shared = max(old_face[j, i, first], new_face[j, i, first],
                         old_face[jj, ii, last], new_face[jj, ii, last])
        else:
            # For RK2, a crossing path must be open on BOTH sides of
            # the shared face in the SAME geometry. In particular, a
            # stage-only sliver cannot cross an unrelated old/final edge.
            shared = max(
                min(old_face[j, i, first], old_face[jj, ii, last]),
                min(stage_face[j, i, first], stage_face[jj, ii, last]),
                min(new_face[j, i, first], new_face[jj, ii, last]),
            )
        if shared > 0:
            yield jj, ii, shared


def _star_for_new_region(j, i, material, new_area, star_data, Q_donor, donor_area,
                         x_cells, y_cells):
    """Riemann-normal star estimate when nearby; otherwise donor state."""
    segs = star_data["segments"]
    if len(segs):
        midx = 0.5*(segs[:, 2] + segs[:, 4])
        midy = 0.5*(segs[:, 3] + segs[:, 5])
        dist2 = (midx - x_cells[i])**2 + (midy - y_cells[j])**2
        k = int(np.argmin(dist2))
        # Restrict seeding to the same *local* interface neighborhood.
        spacing = max(float(np.max(np.diff(x_cells))) if len(x_cells) > 1 else 0,
                      float(np.max(np.diff(y_cells))) if len(y_cells) > 1 else 0)
        if dist2[k] <= (3*spacing)**2:
            return star_data[f"star_{material}"][k]
    return Q_donor / donor_area


def _swept_face_neighbors(j, i, old_face, new_face, stage_face=None):
    """Only physically open, four-connected, same-material face paths.

    The two apertures MUST be positive in the same geometry. This avoids
    joining unrelated slivers from different RK stages across a closed face.
    An old-time path can carry disappearing material, and a new-time path
    can carry entering material. Intermediate RK1 paths are also supported.
    """
    ny, nx = old_face.shape[:2]
    for jj, ii, side, other in (
        (j, i-1, FACE_LEFT, FACE_RIGHT),
        (j, i+1, FACE_RIGHT, FACE_LEFT),
        (j-1, i, FACE_BOTTOM, FACE_TOP),
        (j+1, i, FACE_TOP, FACE_BOTTOM),
    ):
        if jj < 0 or jj >= ny or ii < 0 or ii >= nx:
            continue
        old_open = min(old_face[j, i, side], old_face[jj, ii, other])
        new_open = min(new_face[j, i, side], new_face[jj, ii, other])
        middle_open = (0.0 if stage_face is None else min(
            stage_face[j, i, side], stage_face[jj, ii, other]))
        opening = max(old_open, new_open, middle_open)
        if opening > 0.0:
            yield (jj, ii, opening)


def _swept_components(affected, persistent, old_face, new_face, stage_face=None):
    """Connected crossing groups: all swept cells plus boundary source cells.

    A persistent source can join TWO neighboring swept groups into one pool.
    We deliberately do not walk from source cell to source cell, which would
    remap an entire large material region for a single cell crossing.
    This is different from repeated independent, radius-limited donor searches.
    """
    allowed = affected | persistent
    visited = np.zeros(affected.shape, dtype=bool)
    for seed in np.argwhere(affected):
        sj, si = [int(x) for x in seed]
        if visited[sj, si]:
            continue
        queue = deque([(sj, si)])
        visited[sj, si] = True
        group = []
        sources = []
        swept = []
        while queue:
            j, i = queue.popleft()
            group.append((j, i))
            if affected[j, i]:
                swept.append((j, i))
            else:
                sources.append((j, i))
            # Persisting source cells only connect to directly adjacent swept
            # cells; they cannot create an arbitrarily large chain of donors.
            for jj, ii, _opening in _swept_face_neighbors(
                    j, i, old_face, new_face, stage_face):
                if not allowed[jj, ii] or visited[jj, ii]:
                    continue
                if persistent[j, i] and persistent[jj, ii]:
                    continue
                visited[jj, ii] = True
                queue.append((jj, ii))
        yield group, swept, sources


def _report_swept_region_failure(reason, material, seed, group, sources,
                                 Qmaterial, old_geometry, new_geometry,
                                 stage_geometry, affected, persistent,
                                 star_data, x_cells, y_cells, cfg,
                                 Qbudget=None, candidate=None):
    """Detailed on-failure report, never modifying conserved quantities.

    Prints/slurm-logs a neighborhood of old/RK1/final areas, material face
    connectivity, Q, and nearby star states. Appends an identical copy to
    the configured result directory, using the existing failure-log helper.
    """
    j, i = seed
    oldA = old_geometry[f"area_{material}"]
    newA = new_geometry[f"area_{material}"]
    stageA = None if stage_geometry is None else stage_geometry[f"area_{material}"]
    oldF = old_geometry[f"face_length_{material}"]
    newF = new_geometry[f"face_length_{material}"]
    stageF = None if stage_geometry is None else stage_geometry[f"face_length_{material}"]
    opts = (cfg or {}).get("multiphase", {}).get("volume_solver", {})
    lines = ["", "="*100, "VOLUME CONNECTED SWEPT-REGION FAILURE DEBUG (NUMBA PRESERVED)",
             f"UTC={datetime.now(timezone.utc).isoformat(timespec='seconds')}",
             f"stage_context: {_volume_failure_stage_context()}",
             f"material={material}, target=(i={i},j={j})", f"CAUSE: {reason}",
             "The original per-material flux budgets have NOT been modified by this failed attempt.",
             f"swept_group_cells={len(group)}, persistent_source_cells={len(sources)}",
             f"A_old={oldA[j,i]:.17e}, A_final={newA[j,i]:.17e}, "
             f"A_RK1={float(stageA[j,i]):.17e}" if stageA is not None else
             f"A_old={oldA[j,i]:.17e}, A_final={newA[j,i]:.17e}",
             f"Q_unmodified_at_target={np.array2string(Qmaterial[j,i],precision=12)}"]
    if Qbudget is not None:
        lines.append("raw_flux_updated_Q_budget=[mass,mom_x,mom_y,energy]=" +
                     np.array2string(Qbudget, precision=16))
    if candidate is not None:
        lines.append("proposed_Q_in_group=" + np.array2string(
            np.asarray(candidate), precision=10, max_line_width=250))
    lines.append("Codes: S=swept/reappearing/disappearing cell, P=persistent source, -=neither")
    ny, nx = oldA.shape
    for jj in range(max(0,j-3), min(ny,j+4)):
        cell_descriptions = []
        for ii in range(max(0,i-3), min(nx,i+4)):
            code = 'S' if affected[jj,ii] else 'P' if persistent[jj,ii] else '-'
            aa = "" if stageA is None else f"/{stageA[jj,ii]:.3e}"
            cell_descriptions.append(
                f"({ii},{jj}){code}:A={oldA[jj,ii]:.3e}{aa}/{newA[jj,ii]:.3e},Qm={Qmaterial[jj,ii,0]:.3e}")
        lines.append(" | ".join(cell_descriptions))
    lines.append("Connectivity of TARGET (face lengths in old/stage/final; all in mesh units):")
    for label, jj, ii, f, opp in (
        ('left',j,i-1,FACE_LEFT,FACE_RIGHT),('right',j,i+1,FACE_RIGHT,FACE_LEFT),
        ('bottom',j-1,i,FACE_BOTTOM,FACE_TOP),('top',j+1,i,FACE_TOP,FACE_BOTTOM)):
        if not (0 <= jj < ny and 0 <= ii < nx):
            continue
        opens = [(str(name),min(face[j,i,f],face[jj,ii,opp])) for name,face in
                 (("old",oldF),("RK1",stageF),("final",newF)) if face is not None]
        lines.append(f"  {label}: neighbor=({ii},{jj}) " +
                     ", ".join(f"{name}={value:.12e}" for name,value in opens))
    if group:
        maximum = max(1, int(opts.get("swept_debug_max_cells", 80)))
        lines.append(f"Group members (first {maximum}):")
        for jj, ii in group[:maximum]:
            status = "PERSISTENT SOURCE" if (jj,ii) in sources else "SWEPT"
            A_stage = "" if stageA is None else f" RK1={stageA[jj,ii]:.12e}"
            lines.append(f"  ({ii},{jj}) {status} A_old={oldA[jj,ii]:.12e}"
                         f"{A_stage} A_final={newA[jj,ii]:.12e} "
                         f"Q={np.array2string(Qmaterial[jj,ii], precision=8)}")
    for name,geom in (("old",old_geometry),("RK1",stage_geometry),
                      ("final",new_geometry)):
        if geom is not None and geom.get("phi_node") is not None:
            nd = geom["phi_node"]
            lines.append(f"{name} phi_nodes local 4x4 = " +
                         np.array2string(nd[max(0,j-1):j+3,max(0,i-1):i+3],precision=9))
    if star_data is not None and len(star_data.get("segments",[])):
        seg = star_data["segments"]
        dist = (0.5*(seg[:,2]+seg[:,4])-x_cells[i])**2 + (
                0.5*(seg[:,3]+seg[:,5])-y_cells[j])**2
        k = int(np.argmin(dist))
        lines += [f"nearest_riemann_segment={k}, squared_distance={dist[k]:.16e}",
                  f"segment_data={np.array2string(seg[k],precision=12)}",
                  f"Riemann_star_U{material}={np.array2string(star_data[f'star_{material}'][k],precision=12)}"]
    lines += ["Suggested checks: old/RK1/final face apertures, geometry continuity,",
              "material Q pool admissibility, and whether the interface crossed multiple cells.",
              "="*100, ""]
    report = "\n".join(lines)
    path = _save_volume_debug_report(report, cfg, file_key="swept_debug_file",
                                     default_file="volume_swept_failures.log")
    return path


# Internal geometric tolerance, deliberately NOT an input-file option.
# This is much smaller than the historical 0.1% small-cell merge threshold.
_NEWBORN_ORPHAN_MAX_AREA_FRACTION = 1.e-6
_NEWBORN_ORPHAN_MAX_PHI_SHIFT_FRACTION = 1.e-3
_NEWBORN_ORPHAN_MAX_REPAIRS_PER_STAGE = 8


def suppress_donorless_newborn_sliver_2d(phi_candidate, old_geometry,
                                         new_geometry, failure, x_faces,
                                         y_faces, cfg):
    """Remove a microscopic donorless *zero-Q* birth by correcting phi.

    The remapper is the authority on donor connectivity and the zero budget:
    only a VolumeDonorlessNewbornError reaches here. Locate a single interior
    node that has changed sign since the accepted/reference geometry and that
    is common to all of the newborn cells. Restore a small sign margin by
    shifting its four underlying cell-centered phi values equally (exact at
    a uniform-mesh interior node). Reconstruct *all* areas, shared apertures
    and segments from the corrected phi; never patch a geometry array alone.

    Return None if the event is not demonstrably an isolated tiny nodal
    artifact. A genuine donorless birth must still fail the timestep.
    """
    material = failure.material
    group = failure.group
    ny, nx = phi_candidate.shape
    if not group or len(group) > 4:
        return None
    oldA = old_geometry[f"area_{material}"]
    newA = new_geometry[f"area_{material}"]
    cellA = _mesh_area(new_geometry)
    for j, i in group:
        if not (oldA[j, i] == 0.0 and newA[j, i] > 0.0 and
                newA[j, i] <= _NEWBORN_ORPHAN_MAX_AREA_FRACTION*cellA[j, i]):
            return None

    nodes = None
    for j, i in group:
        local = {(j, i), (j + 1, i), (j, i + 1), (j + 1, i + 1)}
        nodes = local if nodes is None else nodes & local
    old_nodes = old_geometry.get("phi_node")
    new_nodes = new_geometry.get("phi_node")
    if old_nodes is None or new_nodes is None:
        return None
    x_faces = np.asarray(x_faces, dtype=float)
    y_faces = np.asarray(y_faces, dtype=float)
    h_min = min(float(np.min(np.diff(x_faces))),
                float(np.min(np.diff(y_faces))))
    orientation = 1.0 if material == 0 else -1.0
    group_mask = np.zeros((ny, nx), dtype=bool)
    for j, i in group:
        group_mask[j, i] = True

    for j_node, i_node in sorted(nodes):
        if not (0 < j_node < ny and 0 < i_node < nx):
            continue
        old_value = float(old_nodes[j_node, i_node])
        new_value = float(new_nodes[j_node, i_node])
        if not (np.isfinite(old_value) and np.isfinite(new_value) and
                orientation*old_value < -1.e-12 and
                orientation*new_value > 1.e-12):
            continue
        # Do not repair large motions or true interface creation.
        if abs(new_value) > _NEWBORN_ORPHAN_MAX_PHI_SHIFT_FRACTION*h_min:
            continue
        goal = -orientation*max(0.5*abs(old_value), 16.e-12)
        shift = goal - new_value
        if abs(shift) > _NEWBORN_ORPHAN_MAX_PHI_SHIFT_FRACTION*h_min:
            continue
        corrected_phi = np.array(phi_candidate, copy=True)
        patch = np.s_[j_node-1:j_node+1, i_node-1:i_node+1]
        corrected_phi[patch] += shift
        # Do not change the cell-centered material IDs while eliminating a
        # spurious interpolated nodal topology change.
        if np.any(np.signbit(corrected_phi[patch]) !=
                  np.signbit(phi_candidate[patch])):
            continue
        corrected = reconstruct_volume_geometry_2d(
            corrected_phi, x_faces, y_faces, cfg)
        if any(corrected[f"area_{material}"][j, i] != 0.0
               for j, i in group):
            continue
        # Moving the four cell-center values also perturbs adjacent nodes.
        # Never permit it to create a new occupied material region elsewhere.
        if any(np.any((new_geometry[f"area_{m}"] == 0.0) &
                      (corrected[f"area_{m}"] > 0.0) & ~group_mask)
               for m in (0, 1)):
            continue
        # Require that changes outside the deleted sliver are tiny as well.
        change = np.abs(corrected["area_0"] - new_geometry["area_0"])
        if np.any(change > 5.e-6*cellA):
            continue
        return corrected_phi, corrected, {
            "material": material,
            "cells": tuple((i, j) for j, i in group),
            "node": (i_node, j_node),
            "old_nodal_phi": old_value,
            "raw_nodal_phi": new_value,
            "corrected_nodal_phi": float(corrected["phi_node"][j_node, i_node]),
            "suppressed_area": float(sum(newA[j, i] for j, i in group)),
            "maximum_area_fraction": float(max(newA[j, i]/cellA[j, i]
                                               for j, i in group)),
        }
    return None


def redistribute_volume_crossings_2d(Q0, Q1, old_geometry, new_geometry,
                                     materials, star_data, x_cells, y_cells,
                                     max_hops=2, validate=True,
                                     parallel_cfg=None, stage_geometry=None,
                                     allow_newborn_repair=False):
    """1D-style conservative FLUX-BUDGET remap over connected swept groups.

    Q0/Q1 are *already* advanced with the finite-volume Cartesian face fluxes
    and equal/opposite moving-interface Riemann fluxes. Therefore each
    connected group starts with its EXISTING flux-updated Q budget; there is
    no extra transport flux and no creation of material. The only exception
    is a donorless, *fully disappeared* material component: following M2C's
    orphan-node philosophy, any stranded Q is discarded rather than failing
    the timestep. Its precise mass, momentum, and energy loss is reported.

    Group together ALL adjacent newly occupied/disappearing subcells and
    their boundary persistent material source cells. Set the newly occupied
    Q approximately to A_new * U_star and subtract the aggregate difference
    from the persistent source Q, as in the original 1D crossing method.
    If a star estimate would create an inadmissible donor, use the largest
    admissible conservative blend toward the common pool state. A group with
    new material but no source, or no admissible conservative pool, is still
    rejected and logged. Orphan cleanup has no user-facing configuration.

    The legacy max_hops argument is retained for API compatibility ONLY; it
    does not constrain crossing groups. Numba remains active for Riemann,
    face fluxes, residuals, and state recovery; this small topology-dependent
    swept-region remap executes in Python, as the former donor remap did.
    """
    old_area = _mesh_area(old_geometry)
    new_area = _mesh_area(new_geometry)
    if old_area.shape != new_area.shape:
        raise ValueError("Volume swept redistribution: geometry shapes differ.")
    if stage_geometry is not None and _mesh_area(stage_geometry).shape != old_area.shape:
        raise ValueError("Volume swept redistribution: RK1 geometry shape differs.")
    Q = np.stack((Q0, Q1)).copy()
    before = np.sum(Q, axis=(1, 2))
    counts = {"entered": 0, "left": 0,
              "stage_only_left": 0, "stage_reentered": 0,
              "swept_groups": 0, "swept_max_cells": 0,
              "swept_blended_groups": 0, "swept_min_blend": 1.0,
              "orphan_discarded_groups": 0, "orphan_discarded_cells": 0,
              "orphan_discarded_Q": np.zeros((2, 4), dtype=float),
              "orphan_discarded_abs_Q": np.zeros((2, 4), dtype=float),
              "orphan_discarded_details": []}
    for m in (0, 1):
        oldA = old_geometry[f"area_{m}"]
        newA = new_geometry[f"area_{m}"]
        oldF = old_geometry[f"face_length_{m}"]
        newF = new_geometry[f"face_length_{m}"]
        stageA = None if stage_geometry is None else stage_geometry[f"area_{m}"]
        stageF = None if stage_geometry is None else stage_geometry[f"face_length_{m}"]
        if (np.any(oldA < 0) or np.any(newA < 0) or
                (stageA is not None and np.any(stageA < 0))):
            raise VolumeStateError("Negative reconstructed material area.")

        appeared = (oldA == 0.0) & (newA > 0.0)
        stage_reentered = np.zeros_like(appeared)
        stage_only_left = np.zeros_like(appeared)
        if stageA is not None:
            stage_reentered = (oldA > 0) & (stageA == 0) & (newA > 0)
            stage_only_left = (oldA == 0) & (stageA > 0) & (newA == 0)
        recipients = appeared | stage_reentered
        disappeared = ((newA == 0) & (oldA > 0)) | stage_only_left
        # Only an actual Q residue needs a donor/remap. Old and RK1 material
        # can disappear with EXACTLY zero raw Q (e.g. a stage-only sliver);
        # that is already conservative and must not trigger a source search.
        # This also catches (+ -> 0 -> 0) RK2 orphan quantities.
        orphan_Q = (newA == 0) & np.any(Q[m] != 0.0, axis=-1)
        disappeared |= orphan_Q
        affected = recipients | orphan_Q
        persistent = (oldA > 0) & (newA > 0) & ~recipients
        if stageA is not None:
            persistent &= (stageA > 0)
        counts["entered"] += int(np.count_nonzero(recipients))
        counts["left"] += int(np.count_nonzero(disappeared))
        counts["stage_only_left"] += int(np.count_nonzero(stage_only_left))
        counts["stage_reentered"] += int(np.count_nonzero(stage_reentered))
        if not np.any(affected):
            continue

        for group, swept, sources in _swept_components(
                affected, persistent, oldF, newF, stageF):
            if not swept:
                continue
            seed = swept[0]
            counts["swept_groups"] += 1
            counts["swept_max_cells"] = max(counts["swept_max_cells"], len(group))

            def reject(reason, Qbudget=None, proposed=None):
                path = _report_swept_region_failure(
                    reason, m, seed, group, sources, Q[m],
                    old_geometry, new_geometry, stage_geometry,
                    affected, persistent, star_data, x_cells, y_cells,
                    parallel_cfg, Qbudget=Qbudget, candidate=proposed)
                raise VolumeStateError(
                    f"Material {m} swept-region donor/source failure at "
                    f"(i={seed[1]},j={seed[0]}): {reason}; full diagnostic: {path}")

            if not sources:
                # M2C assigns default material ID 0 to swept orphan nodes
                # that cannot inherit a material from their neighbors.
                # Here the equivalent Volume event is a component whose
                # final geometry contains NONE of this material, but whose
                # flux-updated Q has not vanished. There is no physically
                # open same-material receiver. Do not invent a new donor,
                # populate a zero-area subcell, or reject indefinitely:
                # discard only the stranded, final-absent material Q.
                # A newly appearing (A_new>0) donorless material is NOT an
                # orphan disappearance and must still fail explicitly.
                index = np.asarray(group, dtype=np.intp)
                jj, ii = index[:, 0], index[:, 1]
                if np.all(newA[jj, ii] == 0.0) and not np.any(recipients[jj, ii]):
                    orphan_q = Q[m, jj, ii]
                    if not np.all(np.isfinite(orphan_q)):
                        reject("orphan component has non-finite conserved quantities")
                    discarded = np.sum(orphan_q, axis=0)
                    discarded_abs = np.sum(np.abs(orphan_q), axis=0)
                    if (not np.all(np.isfinite(discarded)) or
                            not np.all(np.isfinite(discarded_abs))):
                        reject("orphan component totals overflowed during cleanup")
                    Q[m, jj, ii] = 0.0
                    counts["orphan_discarded_groups"] += 1
                    counts["orphan_discarded_cells"] += len(group)
                    counts["orphan_discarded_Q"][m] += discarded
                    counts["orphan_discarded_abs_Q"][m] += discarded_abs
                    counts["orphan_discarded_details"].append({
                        "material": m, "first_cell": (int(seed[1]), int(seed[0])),
                        "cells": len(group), "discarded_Q": discarded.copy(),
                        "discarded_abs_Q": discarded_abs.copy(),
                    })
                    continue
                # Do not invent mass to populate a microscopic material birth.
                # Let the RK integrator remove the nodal sign-flip artifact
                # *only* if this entire donorless newborn group has exactly
                # zero already-updated Q. Other failures keep old behavior.
                if (allow_newborn_repair and
                        np.all(oldA[jj, ii] == 0.0) and
                        np.all(newA[jj, ii] > 0.0) and
                        np.all(Q[m, jj, ii] == 0.0)):
                    # Internal signal to the RK integrator; do not print
                    # a false fatal-error report if geometry repair succeeds.
                    raise VolumeDonorlessNewbornError(
                        f"Material {m} zero-budget donorless newborn at "
                        f"(i={seed[1]},j={seed[0]})", m, group)
                reject("no connected persistent material source for this entire swept group")
            source_area = sum(float(newA[j,i]) for j,i in sources)
            if source_area <= 0.0:
                reject("persistent source cells have no final material area")
            index = np.asarray(group, dtype=np.int64)
            lookup = {pos:k for k,pos in enumerate(group)}
            jj, ii = index[:,0], index[:,1]
            Qbudget = np.sum(Q[m,jj,ii], axis=0)
            final_area = np.asarray(newA[jj,ii], dtype=float)
            positive = final_area > 0.0
            total_final_area = float(np.sum(final_area))
            if not np.all(np.isfinite(Qbudget)) or not total_final_area > 0.0:
                reject("group budget is nonfinite or has no final material area", Qbudget)
            Ubar = Qbudget / total_final_area
            if not _admissible(Ubar, materials[m]):
                reject("conservative group-average Q/area is EOS inadmissible; "
                       "no positivity-preserving redistribution is possible in this group",Qbudget)

            candidate = np.asarray(Q[m,jj,ii], dtype=float).copy()
            candidate[~positive] = 0.0
            default_source = max(sources, key=lambda pos: newA[pos[0],pos[1]])
            dj, di = default_source
            fallback_state = Q[m,dj,di] / newA[dj,di]
            for k,(j,i) in enumerate(group):
                if not recipients[j,i]:
                    continue
                star = _star_for_new_region(
                    j, i, m, newA[j,i], star_data,
                    Q[m,dj,di], newA[dj,di], x_cells, y_cells)
                if not _admissible(star,materials[m]):
                    star = fallback_state if _admissible(fallback_state,materials[m]) else Ubar
                candidate[k] = newA[j,i] * star

            # The ONLY change to persistent cells is the residue left after
            # placing all star states and clearing disappeared subcells.
            # Split it by their new material areas to avoid overloading one
            # arbitrary donor when several sources border the swept region.
            correction = Qbudget - np.sum(candidate, axis=0)
            for j,i in sources:
                k = lookup[(j,i)]
                candidate[k] += (newA[j,i] / source_area) * correction
            # Exact last-anchor correction removes floating point remainder.
            k_last = lookup[sources[-1]]
            candidate[k_last] += Qbudget - np.sum(candidate,axis=0)

            def valid_subset(states):
                for k in np.flatnonzero(positive):
                    if not _admissible(states[k] / final_area[k], materials[m]):
                        return False
                return (np.all(np.isfinite(states)) and
                        np.all(states[~positive] == 0))

            theta = 1.0
            if not valid_subset(candidate):
                # The uniform group state is conservative and admissible by
                # construction. Convexly blend in extensive variables with
                # the same per-cell final areas: all four Q components are
                # preserved, including total energy and both momenta.
                pooled = final_area[:,None]*Ubar[None,:]
                lo, hi = 0.0, 1.0
                for _ in range(36):
                    mid = 0.5*(lo+hi)
                    trial = mid*candidate + (1-mid)*pooled
                    if valid_subset(trial):
                        lo = mid
                    else:
                        hi = mid
                theta = lo
                candidate = theta*candidate + (1-theta)*pooled
                if not valid_subset(candidate):
                    # Roundoff at the positivity boundary: prefer a very
                    # small inward move rather than a negative pressure.
                    theta = max(0.0,theta-1.e-9)
                    candidate = theta*candidate + (1-theta)*pooled
                if not valid_subset(candidate):
                    reject("conservative pooled state valid, but blended group "
                           "states could not be made EOS admissible",Qbudget,candidate)
                counts["swept_blended_groups"] += 1
                counts["swept_min_blend"] = min(counts["swept_min_blend"],theta)
            Q[m,jj,ii] = candidate

    after = np.sum(Q, axis=(1,2))
    expected = before - counts["orphan_discarded_Q"]
    if not np.allclose(expected, after, rtol=1.e-12, atol=1.e-12):
        raise VolumeStateError(
            "Swept-region redistribution violated material Q conservation "
            "after accounting for orphan discards.")
    if validate:
        _validate_quantities(Q[0], Q[1], new_geometry, materials,
                             parallel_cfg=parallel_cfg)
    return Q[0], Q[1], counts



def _smallcut_primitive(Qcell, area, eos):
    """Scalar conservative-state diagnostics (also safe for invalid states)."""
    if area <= 0.0:
        return {"rho": float("nan"), "p": float("nan"),
                "p_plus_pc": float("nan"), "e": float("nan"),
                "u": float("nan"), "v": float("nan")}
    pars = eos.get("nasg", eos)
    gamma = float(pars["gamma"])
    pc = float(pars["p_c"])
    b = float(pars["b"])
    q = float(pars["q"])
    rho, mx, my, et = [float(v) / area for v in Qcell]
    with np.errstate(all="ignore"):
        u, v = float(np.divide(mx, rho)), float(np.divide(my, rho))
        e = float(np.divide(et, rho) - 0.5*(u*u + v*v))
        p = float(np.divide((gamma-1.0)*(e-q), 1.0/rho-b) - gamma*pc)
    return {"rho": rho, "u": u, "v": v, "e": e,
            "p": p, "p_plus_pc": p+pc}


def _smallcut_is_safe(Qcell, area, eos, pressure_margin=0.0):
    """EOS admissibility PLUS a local relative margin for donor pressure."""
    if area <= 0 or not np.all(np.isfinite(Qcell)):
        return False
    state = Qcell / area
    if not _admissible(state, eos):
        return False
    thermo = _smallcut_primitive(Qcell, area, eos)
    return np.isfinite(thermo["p_plus_pc"]) and thermo["p_plus_pc"] > pressure_margin


def _smallcut_connected_sources(j, i, area, apertures, cell_area,
                                threshold, max_hops):
    """Search same-material *open-face* paths, never diagonals or through water.

    Small subcells may be traversed for connectivity, but only subcells at
    least threshold in size may supply/receive the Q correction. No artificial
    source is created from material that is absent at the final geometry.
    """
    ny, nx = area.shape
    seen = {(int(j), int(i))}
    queue = deque([(int(j), int(i), 0)])
    sources = []
    while queue:
        cy, cx, hops = queue.popleft()
        if hops >= max_hops:
            continue
        for yy, xx, side, other in (
            (cy, cx-1, FACE_LEFT, FACE_RIGHT),
            (cy, cx+1, FACE_RIGHT, FACE_LEFT),
            (cy-1, cx, FACE_BOTTOM, FACE_TOP),
            (cy+1, cx, FACE_TOP, FACE_BOTTOM),
        ):
            if not (0 <= yy < ny and 0 <= xx < nx):
                continue
            key = (yy, xx)
            if key in seen or area[yy, xx] <= 0:
                continue
            aperture = min(apertures[cy, cx, side], apertures[yy, xx, other])
            if aperture <= 0.0:
                continue
            seen.add(key)
            queue.append((yy, xx, hops+1))
            if area[yy, xx] / cell_area[yy, xx] >= threshold:
                sources.append((yy, xx, hops+1, float(aperture)))
    return sources


def _smallcut_report(reason, material, j, i, Q, geometry, materials,
                     star_data, cfg, threshold, sources=None,
                     star_k=None, delta=None, pressure_margin=None,
                     theta=None, stage="", candidates=None):
    """Full reproducible local conservative-budget diagnostic on failure."""
    A = geometry[f"area_{material}"]
    F = geometry[f"face_length_{material}"]
    cell_area = _mesh_area(geometry)
    lines = ["", "="*102,
             "VOLUME SMALL-CUT STAR STABILIZATION FAILURE (NUMBA PRESERVED)",
             f"UTC={datetime.now(timezone.utc).isoformat(timespec='seconds')}",
             f"stage={stage}; context={_volume_failure_stage_context()}",
             f"CAUSE={reason}",
             f"material={material}, target=(i={i},j={j}), "
             f"fraction={A[j,i]/cell_area[j,i]:.16e}, "
             f"threshold={threshold:.16e}",
             f"target_area={A[j,i]:.16e}, "
             f"target_Q={np.array2string(Q[j,i],precision=16)}",
             f"target_primitive={_smallcut_primitive(Q[j,i],A[j,i],materials[material])}",
             f"target_faces [left,right,bottom,top]={np.array2string(F[j,i],precision=14)}",
             f"star_index={star_k}, theta={theta}, pressure_margin={pressure_margin}",
             f"desired_delta_Q={None if delta is None else np.array2string(delta,precision=16)}"]
    if star_k is not None:
        lines.extend([
            f"star_segment={np.array2string(star_data['segments'][star_k],precision=14)}",
            f"star_Q_density_U={np.array2string(star_data[f'star_{material}'][star_k],precision=16)}",
            f"star_normal={np.array2string(star_data.get('star_normals',np.zeros((len(star_data['segments']),2)))[star_k],precision=14)}",
            f"star_primitive={_smallcut_primitive(star_data[f'star_{material}'][star_k],1.0,materials[material])}",
        ])
    lines.append(f"connected_sources_count={len(sources or [])}; (j,i,hops,shared_aperture)")
    for item in sources or []:
        jj,ii,hop,aperture = item
        lines.append(f" source=(i={ii},j={jj}), hops={hop}, aperture={aperture:.16e}, "
                     f"fraction={A[jj,ii]/cell_area[jj,ii]:.16e}, "
                     f"area={A[jj,ii]:.16e}, Q={np.array2string(Q[jj,ii],precision=16)}, "
                     f"primitive={_smallcut_primitive(Q[jj,ii],A[jj,ii],materials[material])}")
    if candidates is not None:
        for key, val in candidates.items():
            lines.append(f"candidate_{key}={val}")
    lines.append("Neighborhood (i,j,alpha,area,Q,rho,p,e,face_apertures):")
    ny,nx = A.shape
    for jj in range(max(0,j-3),min(ny,j+4)):
        for ii in range(max(0,i-3),min(nx,i+4)):
            if A[jj,ii] <= 0:
                continue
            metrics = _smallcut_primitive(Q[jj,ii],A[jj,ii],materials[material])
            lines.append(f" ({ii},{jj}) alpha={A[jj,ii]/cell_area[jj,ii]:.8e} "
                         f"A={A[jj,ii]:.12e} Q={np.array2string(Q[jj,ii],precision=10)} "
                         f"rho={metrics['rho']:.10e} p={metrics['p']:.10e} "
                         f"e={metrics['e']:.10e} "
                         f"faces={np.array2string(F[jj,ii],precision=8)}")
    node = geometry.get("phi_node")
    if node is not None:
        lines.append(f"phi_nodes_near_target={np.array2string(node[max(0,j-2):j+4,max(0,i-2):i+4],precision=12)}")
    lines.extend(["No Q was discarded or created. The failed trial must be rejected or retried.","="*102, ""])
    return _save_volume_debug_report(
        "\n".join(lines), cfg, file_key="small_cell_debug_file",
        default_file="volume_smallcell_stabilization.log")


def stabilize_small_volume_cells_2d(Q0, Q1, geometry, materials, star_data,
                                   x_cells, y_cells, threshold=0.01,
                                   max_hops=3, pressure_margin_ratio=1.e-6,
                                   parallel_cfg=None, stage=""):
    """Conservatively reconstruct small cut-cell states from interface stars.

    Target: Q_new = A_new U_Riemann. With delta=Q_target-Q_cell,
      Q_cell <- Q_cell + theta*delta
      Q_donor <- Q_donor - theta*w_donor*delta (sum weights == 1).
    Full-star state theta=1 is preferred. If donors would violate the EOS,
    select the largest EOS-admissible theta in [0,1] by bounded search.
    Donors are ONLY face-connected same-material cells above the threshold.
    This is an in-place conservative REMAP, not an extra transport flux.
    The existing compiled Numba face/Riemann/level-set kernels are untouched.
    """
    if not (0 <= threshold < 1):
        raise ValueError("small_cell_fraction must be within [0,1).")
    if not (0 <= pressure_margin_ratio < 1) or max_hops < 1:
        raise ValueError("small_cell_pressure_margin_ratio must be in [0,1); small_cell_max_hops >=1.")
    counts = {"small_cell_candidates": 0, "small_cell_stabilized": 0,
              "small_cell_full_star": 0, "small_cell_limited": 0,
              "small_cell_skipped": 0, "small_cell_already_star": 0,
              "small_cell_min_theta": 1.0,
              "small_cell_max_fraction": 0.0}
    if threshold <= 0:
        return Q0, Q1, counts
    Q = [Q0.copy(), Q1.copy()]
    cell_area = _mesh_area(geometry)
    segments = np.asarray(star_data.get("segments", np.empty((0,9))))
    opts = (parallel_cfg or {}).get("multiphase", {}).get("volume_solver", {})
    verbose = bool(opts.get("small_cell_debug_success", False))
    # Cache geometric star midpoints once, rather than per small cut cell.
    midx = 0.5*(segments[:,2]+segments[:,4]) if len(segments) else np.array([])
    midy = 0.5*(segments[:,3]+segments[:,5]) if len(segments) else np.array([])
    local_dx = max(float(np.max(np.diff(x_cells))) if len(x_cells)>1 else 0.0,
                   float(np.max(np.diff(y_cells))) if len(y_cells)>1 else 0.0)
    radius2 = (3.0*local_dx)**2
    for m in (0,1):
        A = geometry[f"area_{m}"]
        F = geometry[f"face_length_{m}"]
        eos = materials[m]
        frac = np.divide(A, cell_area, out=np.zeros_like(A), where=cell_area>0)
        small = np.argwhere((A>0) & (frac<threshold))
        # Stabilize smaller cut cells FIRST, so larger ones can act as donors.
        order = sorted((tuple(int(v) for v in row) for row in small),
                       key=lambda pos: frac[pos])
        for j,i in order:
            counts["small_cell_candidates"] += 1
            alpha = float(frac[j,i])
            counts["small_cell_max_fraction"] = max(counts["small_cell_max_fraction"],alpha)
            def fail(reason, **kwargs):
                path = _smallcut_report(reason,m,j,i,Q[m],geometry,materials,
                                        star_data,parallel_cfg,threshold,stage=stage,**kwargs)
                raise VolumeStateError(f"Material {m} small-cut star stabilization "
                                       f"at (i={i},j={j}) failed: {reason}; details: {path}")
            if len(segments)==0:
                if not _smallcut_is_safe(Q[m][j,i],A[j,i],eos):
                    fail("invalid small-cut state, but no Riemann interface segment is available")
                counts["small_cell_skipped"] += 1
                continue
            d2=(midx-x_cells[i])**2+(midy-y_cells[j])**2
            star_k=int(np.argmin(d2))
            if d2[star_k]>radius2 or not _admissible(star_data[f"star_{m}"][star_k],eos):
                if not _smallcut_is_safe(Q[m][j,i],A[j,i],eos):
                    fail("invalid small-cut state and no nearby EOS-admissible Riemann star",star_k=star_k)
                counts["small_cell_skipped"] += 1
                continue
            target=A[j,i]*np.asarray(star_data[f"star_{m}"][star_k],dtype=float)
            delta=target-Q[m][j,i]
            if not np.all(np.isfinite(delta)):
                fail("non-finite star-state quantity difference",star_k=star_k,delta=delta)
            if np.all(delta==0.0):
                counts["small_cell_already_star"] += 1
                continue
            sources=_smallcut_connected_sources(j,i,A,F,cell_area,threshold,max_hops)
            if not sources:
                if not _smallcut_is_safe(Q[m][j,i],A[j,i],eos):
                    fail("no connected, sufficiently large same-material donors",star_k=star_k,delta=delta,sources=sources)
                counts["small_cell_skipped"] += 1
                continue
            # Use a pressure safety margin relative to the LOCAL admissible
            # source/star pressures; not a new global EOS pressure floor.
            reference=max(0.0,_smallcut_primitive(target,A[j,i],eos)["p_plus_pc"])
            source_pressure=[]
            for jj,ii,_h,_ap in sources:
                state=_smallcut_primitive(Q[m][jj,ii],A[jj,ii],eos)
                if not np.isfinite(state["p_plus_pc"]):
                    fail("non-finite pressure in a proposed same-material donor",star_k=star_k,delta=delta,sources=sources)
                reference=max(reference,state["p_plus_pc"])
                source_pressure.append(state["p_plus_pc"])
            margin=pressure_margin_ratio*reference
            # Do not require exhausted or already under-pressure donors to
            # donate again. Their original pressure margin was possibly
            # reached while repairing another nearby sliver this RK stage.
            eligible=[(item,pavail) for item,pavail in zip(sources,source_pressure)
                      if pavail>margin*(1.0+1.e-10) and
                      _smallcut_is_safe(Q[m][item[0],item[1]],A[item[0],item[1]],eos,margin)]
            if not eligible:
                if not _smallcut_is_safe(Q[m][j,i],A[j,i],eos):
                    fail("all connected same-material donors already exhausted their EOS safety margin",
                         star_k=star_k,delta=delta,sources=sources,pressure_margin=margin)
                counts["small_cell_skipped"]+=1
                continue
            sources=[item for item,pavail in eligible]
            source_indices=[(jj,ii) for jj,ii,_h,_ap in sources]
            # Energy-reserve weighting minimizes the pressure loss in donor
            # cells that have already had significant Q removed.
            weights=np.asarray([A[jj,ii]*max(0.0,pavail-margin)
                                for (jj,ii,_h,_ap),pavail in eligible],dtype=float)
            weights /= np.sum(weights)
            qtarget_old=Q[m][j,i].copy()
            qsource_old=np.asarray([Q[m][jj,ii].copy() for jj,ii in source_indices])
            def assess(theta):
                qsmall=qtarget_old+theta*delta
                if not _smallcut_is_safe(qsmall,A[j,i],eos):
                    return False
                for k,(jj,ii) in enumerate(source_indices):
                    subtraction=(theta*delta)*weights[k] if k<len(sources)-1 else theta*delta*(1.0-np.sum(weights[:-1]))
                    if not _smallcut_is_safe(qsource_old[k]-subtraction,A[jj,ii],eos,margin):
                        return False
                return True
            def explain(theta):
                """Only used on failure: identify whether the target or donors
                run out of internal energy at this tentative transfer fraction.
                """
                report={"theta": float(theta),
                        "target_after": _smallcut_primitive(qtarget_old+theta*delta,A[j,i],eos),
                        "target_admissible": bool(_smallcut_is_safe(qtarget_old+theta*delta,A[j,i],eos)),
                        "donors": []}
                for k,(jj,ii) in enumerate(source_indices):
                    amount=theta*delta*weights[k]
                    qafter=qsource_old[k]-amount
                    report["donors"].append({
                        "cell":(int(ii),int(jj)),"weight":float(weights[k]),
                        "Q_after":qafter.tolist(),
                        "primitive_after":_smallcut_primitive(qafter,A[jj,ii],eos),
                        "margin_satisfied":bool(_smallcut_is_safe(qafter,A[jj,ii],eos,margin))})
                return report
            theta=1.0
            if not assess(1.0):
                # Existing state can be near the EOS boundary, so theta=0
                # is not always a valid starting point. Scan first to locate
                # a valid interval, then bisect toward the largest theta.
                feasible=None
                steps=64
                for kk in range(steps,-1,-1):
                    trial=kk/steps
                    if assess(trial):
                        feasible=trial
                        break
                upper=min(1.0,feasible+1.0/steps) if feasible is not None else None
                if feasible is None:
                    # A very cold/invalid small cell may need only 1e-6 of
                    # the star correction, while even 1/64 would exhaust a
                    # donor. Sample dyadically before declaring no solution.
                    for exponent in range(1,45):
                        trial=2.0**(-exponent)
                        if assess(trial):
                            feasible=trial
                            upper=min(1.0,2.0*trial)
                            break
                if feasible is None:
                    if not _smallcut_is_safe(qtarget_old,A[j,i],eos):
                        fail("no EOS-admissible conservative transfer factor between 0 and 1",
                             star_k=star_k,delta=delta,sources=sources,pressure_margin=margin,
                             candidates={"theta_0":explain(0.0),
                                         "theta_0p01":explain(0.01),
                                         "theta_1":explain(1.0)})
                    counts["small_cell_skipped"] += 1
                    continue
                lo,hi=feasible,upper
                for _ in range(36):
                    mid=(lo+hi)*0.5
                    if assess(mid):
                        lo=mid
                    else:
                        hi=mid
                theta=lo
            if theta<=0.0:
                counts["small_cell_skipped"] += 1
                continue
            change=theta*delta
            # Transfer the whole 4-vector. The last donor receives the
            # floating-point remainder, preserving the sum to roundoff.
            Q[m][j,i]+=change
            used=np.zeros(4)
            for k,(jj,ii) in enumerate(source_indices):
                amount=change*weights[k] if k<len(source_indices)-1 else change-used
                Q[m][jj,ii]-=amount
                used+=amount
            if not _smallcut_is_safe(Q[m][j,i],A[j,i],eos):
                fail("post-transfer recipient lost EOS admissibility",star_k=star_k,delta=delta,sources=sources,theta=theta)
            for jj,ii in source_indices:
                if not _smallcut_is_safe(Q[m][jj,ii],A[jj,ii],eos,margin):
                    fail("post-transfer donor lost EOS pressure safety margin",star_k=star_k,delta=delta,sources=sources,theta=theta,pressure_margin=margin)
            counts["small_cell_stabilized"]+=1
            counts["small_cell_min_theta"]=min(counts["small_cell_min_theta"],theta)
            if theta>=1-1.e-12:
                counts["small_cell_full_star"]+=1
            else:
                counts["small_cell_limited"]+=1
            if verbose:
                before=_smallcut_primitive(qtarget_old,A[j,i],eos)
                after=_smallcut_primitive(Q[m][j,i],A[j,i],eos)
                lines=["", "VOLUME SMALL-CUT STAR TRANSFER (CONSERVATIVE)",
                       f"stage={stage}; context={_volume_failure_stage_context()}",
                       f"material={m}, cell=(i={i},j={j}), alpha={alpha:.16e}, "
                       f"threshold={threshold}, theta={theta:.16e}, star_index={star_k}",
                       f"source_indices={source_indices}, source_weights={weights}",
                       f"Q_before={np.array2string(qtarget_old,precision=16)}",
                       f"Q_target={np.array2string(target,precision=16)}",
                       f"Q_after={np.array2string(Q[m][j,i],precision=16)}",
                       f"delta_transferred={np.array2string(change,precision=16)}",
                       f"primitive_before={before}",f"primitive_after={after}",
                       f"donor_pressure_margin={margin:.16e}",
                       "Each source loses its weighted share of the full Q vector."]
                _save_volume_debug_report("\n".join(lines),parallel_cfg,
                                          file_key="small_cell_debug_file",
                                          default_file="volume_smallcell_stabilization.log")
    for m in (0,1):
        if not np.allclose(np.sum(Q[m],axis=(0,1)),np.sum((Q0,Q1)[m],axis=(0,1)),
                           atol=1.e-12,rtol=1.e-12):
            raise VolumeStateError("Small-cut stabilization violated per-material Q conservation.")
    _validate_quantities(Q[0],Q[1],geometry,materials,parallel_cfg=parallel_cfg)
    return Q[0],Q[1],counts


def _report_small_cell_merge_failure(reason, material, j, i, Q, geometry,
                                     materials, cfg, chosen=None,
                                     adaptive_max_cells=2, adaptive_examined=0):
    """Detailed file + stderr report when small-cut-cell merging fails."""
    A = geometry[f"area_{material}"]
    F = geometry[f"face_length_{material}"]
    eos = materials[material]
    pars_dict = eos.get("nasg", eos)
    pars = tuple(float(pars_dict[k]) for k in ("gamma", "p_c", "b", "q"))
    ny,nx = A.shape
    lines = ["", "="*100,
             "VOLUME SMALL-CELL MERGE FAILURE DEBUG (NUMBA PRESERVED)",
             f"UTC={datetime.now(timezone.utc).isoformat(timespec='seconds')}",
             f"stage_context: {_volume_failure_stage_context()}",
             f"CAUSE: {reason}", f"material={material}, cell=(i={i},j={j})",
             f"cell_area={A[j,i]:.17e}, Q={np.array2string(Q[j,i],precision=14)}",
             f"cell_face_apertures [left,right,bottom,top]={np.array2string(F[j,i],precision=12)}"]
    if A[j,i]>0:
        U=Q[j,i]/A[j,i]
        lines += [f"U=Q/A={np.array2string(U,precision=14)}",
                  f"NASG_primitives={_riemann_debug_primitive(U,pars)}"]
    if chosen is not None:
        jj,ii=chosen
        total_area=A[j,i]+A[jj,ii]
        totalQ=Q[j,i]+Q[jj,ii]
        lines += [f"chosen_neighbor=(i={ii},j={jj})",f"combined_A={total_area:.17e}",
                  f"combined_Q={np.array2string(totalQ,precision=14)}",
                  f"combined_U={np.array2string(totalQ/total_area,precision=14)}",
                  f"combined_primitives={_riemann_debug_primitive(totalQ/total_area,pars)}"]
    if adaptive_max_cells > 2:
        lines += [f"adaptive_merge_max_cells={adaptive_max_cells}",
                  f"adaptive_connected_groups_tested={adaptive_examined}",
                  "No EOS-admissible connected group was found; conserved Q was retained."]
    lines.append("Neighborhood: index, material area, Qmass, face apertures, admissibility")
    for jj in range(max(0,j-2),min(ny,j+3)):
        for ii in range(max(0,i-2),min(nx,i+3)):
            raw=Q[jj,ii]
            phys="absent" if A[jj,ii]<=0 else (
                "valid" if _admissible(raw/A[jj,ii],eos) else "EOS INVALID")
            lines.append(f"  ({ii},{jj}) A={A[jj,ii]:.15e} Q={np.array2string(raw,precision=10)} "
                         f"F={np.array2string(F[jj,ii],precision=9)} {phys}")
    lines += ["Conservation requires an admissible same-material cell group; Q was not discarded.",
              "="*100, ""]
    return _save_volume_debug_report("\n".join(lines),cfg,
                                     file_key="swept_debug_file",
                                     default_file="volume_swept_failures.log")


def _connected_volume_merge_groups(j, i, A, F, max_cells):
    """Yield face-connected groups of 2..max_cells, smallest group first.

    Groups of the same size are sorted by decreasing total material area.
    Both face apertures must be open and every cell must contain material.
    Reused by post-RK adaptive merging and pre-Riemann recovery.
    """
    frontier = [frozenset(((int(j), int(i)),))]
    for _size in range(2, max_cells + 1):
        candidates = set()
        for group in frontier:
            for jj, ii in group:
                for jnext, inext, _ in _swept_face_neighbors(jj, ii, F, F):
                    neighbor = (jnext, inext)
                    if A[neighbor] > 0.0 and neighbor not in group:
                        candidates.add(group | {neighbor})
        if not candidates:
            break
        frontier = sorted(candidates, key=lambda group: (
            -sum(float(A[pos]) for pos in group), tuple(sorted(group))))
        for group in frontier:
            yield sorted(group)


def _adaptive_small_cell_merge_group(j, i, A, F, Q, eos, max_cells):
    """Smallest admissible connected group for legacy post-RK merging."""
    examined = 0
    for cells in _connected_volume_merge_groups(j, i, A, F, max_cells):
        examined += 1
        total_area = sum(float(A[pos]) for pos in cells)
        total_Q = np.sum(np.array([Q[pos] for pos in cells]), axis=0)
        if _admissible(total_Q / total_area, eos):
            return cells, examined
    return None, examined


def _normal_riemann_is_solvable(U0, U1, normal, materials):
    """Test the exact geometric-normal problem using the existing NASG EOS."""
    if not _admissible(U0, materials[0]) or not _admissible(U1, materials[1]):
        return False
    try:
        pstar, unstar, star0, star1 = exact_star_data_2d(
            _rotate_state(U0, normal), _rotate_state(U1, normal),
            materials[0], materials[1], "x")
    except (ValueError, RuntimeError, FloatingPointError, OverflowError, ZeroDivisionError):
        return False
    return (np.isfinite(pstar) and np.isfinite(unstar)
            and _admissible(star0, materials[0])
            and _admissible(star1, materials[1]))


def conservative_pre_riemann_merge_2d(Q0, Q1, geometry, materials,
                                      failure, max_cells=5, excluded=None):
    """Try same-material conservative pooling ONLY after a failed Riemann solve.

    No area-fraction threshold. For both sides of the failed segment, search
    connected groups of 2..max_cells cells and test the resulting *actual*
    normal Riemann problem. Return copies; never change the accepted input Q.
    All participating subcells receive their common state; both materials'
    four global conserved totals remain unchanged. No geometric change.

    Caller must recompute the complete stage's Riemann and Cartesian fluxes
    before continuing (and may still reject and halve the time step).
    """
    if not isinstance(failure, VolumeRiemannFailure):
        raise TypeError("Pre-Riemann recovery needs a failed geometric-normal segment.")
    if not isinstance(max_cells, (int, np.integer)) or not 2 <= max_cells <= 5:
        raise ValueError("pre_riemann_merge_max_cells must be an integer from 2 to 5.")
    if excluded is None:
        excluded = set()
    c0, c1 = failure.cells
    normal = failure.segment[6:8]
    A = (geometry["area_0"], geometry["area_1"])
    Q = (Q0, Q1)
    F = (geometry["face_length_0"], geometry["face_length_1"])
    if not all(A[m][cell] > 0.0 for m, cell in enumerate((c0, c1))):
        raise VolumeStateError("Pre-Riemann recovery has a zero-area interface state.")
    base_u = (Q0[c0] / A[0][c0], Q1[c1] / A[1][c1])
    # First try the minority material, but do not exclude a larger failed side.
    # The absolute fraction never restricts eligibility.
    sides = sorted((0, 1), key=lambda m: (
        A[m][(c0, c1)[m]] / sum(A[x][(c0, c1)[m]] for x in (0, 1)), m))
    tested = 0
    for m in sides:
        cell = (c0, c1)[m]
        for cells in _connected_volume_merge_groups(
                cell[0], cell[1], A[m], F[m], max_cells):
            key = (m, tuple(cells))
            if key in excluded:
                continue
            tested += 1
            total_area = sum(float(A[m][pos]) for pos in cells)
            total_Q = np.sum(np.array([Q[m][pos] for pos in cells]), axis=0)
            pooled = total_Q / total_area
            if not _admissible(pooled, materials[m]):
                continue
            trial_u = (pooled, base_u[1]) if m == 0 else (base_u[0], pooled)
            if not _normal_riemann_is_solvable(*trial_u, normal, materials):
                continue
            out = [Q0.copy(), Q1.copy()]
            for pos in cells:
                out[m][pos] = float(A[m][pos]) * pooled
            return out[0], out[1], {
                "material": m, "segment": failure.index,
                "cell": (cell[1], cell[0]), "group": tuple(cells),
                "group_cells": len(cells), "groups_tested": tested,
            }
    raise VolumeStateError(
        f"Pre-Riemann conservative merge cannot repair segment "
        f"{failure.index} with at most {max_cells} connected cells "
        f"(examined {tested} groups).")


def merge_small_volume_cells_2d(Q0, Q1, geometry, materials,
                                area_fraction=1.e-3, parallel_cfg=None,
                                adaptive_max_cells=2, merge_stats=None,
                                defer_invalid_to_extrapolation=False):
    """Conservative same-material merge; optional bounded adaptive fallback.

    Keep the original preferred two-cell merge on every normal attempt.
    After the driver enables fallback, search up to five connected cells
    only if the original two-cell combination is EOS-inadmissible or absent.
    """
    if not isinstance(adaptive_max_cells, (int, np.integer)) or not 2 <= adaptive_max_cells <= 5:
        raise ValueError("adaptive_max_cells must be an integer between 2 and 5.")
    if merge_stats is not None:
        merge_stats.update({"adaptive_merge_groups": 0,
                            "adaptive_merge_max_group_cells": 0,
                            "adaptive_merge_groups_tested": 0,
                            "deferred_invalid_merges": 0})
    Q = np.stack((Q0, Q1)).copy()
    area = _mesh_area(geometry)
    merges = 0
    for m in (0, 1):
        A = geometry[f"area_{m}"]
        F = geometry[f"face_length_{m}"]
        # A negative or inadmissible state can arise in a small cut cell even
        # when its area is slightly larger than the nominal merge threshold.
        # Follow the 1D code: merge those *small* invalid regions, too.
        bad = np.zeros(A.shape, dtype=bool)
        for j, i in np.argwhere((A > 0) & (A < 0.1*area)):
            bad[j, i] = not _admissible(Q[m, j, i] / A[j, i], materials[m])
        selected = (A > 0) & ((A < area_fraction*area) | bad)
        adaptive_covered = set()
        for j, i in np.argwhere(selected):
            if (j, i) in adaptive_covered:
                # A previously pooled connected group is already repaired.
                # Do not immediately merge one of its other selected cells.
                continue
            neighbors = []
            for jj, ii, aperture in _material_neighbors(j, i, A, A, F, F):
                if A[jj, ii] > A[j, i]:
                    neighbors.append((aperture, A[jj, ii], jj, ii))
            chosen = None
            if neighbors:
                _, _, jj, ii = max(neighbors)
                chosen = (jj, ii)
                totalA = A[j, i] + A[jj, ii]
                totalQ = Q[m, j, i] + Q[m, jj, ii]
                if _admissible(totalQ / totalA, materials[m]):
                    # Unchanged legacy conservative two-cell operation.
                    Q[m, j, i] = totalQ * (A[j, i] / totalA)
                    Q[m, jj, ii] = totalQ * (A[jj, ii] / totalA)
                    merges += 1
                    continue

            # Use a larger group only when the ordinary two-cell merge
            # failed. The driver enables this after three failed attempts;
            # a stand-alone call can also explicitly enable it.
            examined = 0
            if adaptive_max_cells > 2:
                group, examined = _adaptive_small_cell_merge_group(
                    j, i, A, F, Q[m], materials[m], adaptive_max_cells)
                if merge_stats is not None:
                    merge_stats["adaptive_merge_groups_tested"] += examined
                if group is not None:
                    totalA = sum(float(A[pos]) for pos in group)
                    totalQ = np.sum(np.array([Q[m][pos] for pos in group]),axis=0)
                    pooled = totalQ / totalA
                    if not _admissible(pooled, materials[m]):
                        raise VolumeStateError("Adaptive merge pooled state is inadmissible.")
                    for pos in group:
                        Q[m][pos] = float(A[pos])*pooled
                    adaptive_covered.update(group)
                    merges += 1
                    if merge_stats is not None:
                        merge_stats["adaptive_merge_groups"] += 1
                        merge_stats["adaptive_merge_max_group_cells"] = max(
                            merge_stats["adaptive_merge_max_group_cells"], len(group))
                    continue

            reason = ("combined same-material Q/A violates NASG admissibility"
                      if chosen is not None else
                      "no face-connected neighboring material subcell with greater area")
            if (defer_invalid_to_extrapolation and
                    not _admissible(Q[m, j, i] / A[j, i], materials[m])):
                # The later conservative extrapolation pass may repair this
                # invalid subcell together with several valid donors. Keep
                # its raw Q untouched until that pass; never drop its budget.
                if merge_stats is not None:
                    merge_stats["deferred_invalid_merges"] += 1
                continue
            log = _report_small_cell_merge_failure(
                reason, m, j, i, Q[m], geometry, materials, parallel_cfg,
                chosen=chosen, adaptive_max_cells=adaptive_max_cells,
                adaptive_examined=examined)
            if chosen is None:
                raise VolumeStateError(
                    f"Small cut subcell has no connected material donor at ({i},{j}); "
                    f"diagnostic: {log}")
            raise VolumeStateError(
                f"Small-cell conservative merge is inadmissible at ({i},{j}); "
                f"diagnostic: {log}")
    if not defer_invalid_to_extrapolation:
        _validate_quantities(Q[0], Q[1], geometry, materials,
                             parallel_cfg=parallel_cfg)
    return Q[0], Q[1], merges


def _invalid_extrapolation_targets(Q, A, eos):
    """Vectorized NASG screening; confirm each candidate with the scalar EOS.

    This runs only after the configured retries, so the normal Volume stages
    retain their original compiled state validation and performance.
    """
    present = A > 0.0
    pars = eos.get("nasg", eos)
    gamma = float(pars["gamma"])
    pc = float(pars["p_c"])
    b = float(pars["b"])
    q = float(pars["q"])
    with np.errstate(all="ignore"):
        rho = Q[..., 0] / A
        u = Q[..., 1] / Q[..., 0]
        v = Q[..., 2] / Q[..., 0]
        e = Q[..., 3] / Q[..., 0] - 0.5*(u*u + v*v)
        v_minus_b = 1.0/rho - b
        p = (gamma-1.0)*(e-q)/v_minus_b - gamma*pc
        p_plus_pc = p + pc
    suspect = present & (
        ~np.all(np.isfinite(Q), axis=-1) | ~np.isfinite(p_plus_pc) |
        (rho <= 0.0) | (v_minus_b <= 0.0) | (p_plus_pc <= 0.0))
    return [(int(j), int(i)) for j, i in np.argwhere(suspect)
            if not _admissible(Q[j, i] / A[j, i], eos)]


def _extrapolation_donors(j, i, A, F, Q, eos, x_cells, y_cells,
                          max_hops, pressure_margin):
    """Nearby valid, same-material cells connected by open shared faces.

    Each intermediate cell on a path must also be a valid donor; this avoids
    borrowing quantities across a disconnected material pocket or an invalid
    bridge. The search is limited to max_hops mesh faces.
    """
    seen = {(j, i)}
    queue = deque([(j, i, 0)])
    candidates = []
    while queue:
        cy, cx, hops = queue.popleft()
        if hops >= max_hops:
            continue
        for yy, xx, _ in _swept_face_neighbors(cy, cx, F, F):
            pos = (yy, xx)
            if pos in seen or A[pos] <= 0.0:
                continue
            seen.add(pos)
            if not _smallcut_is_safe(Q[pos], A[pos], eos, pressure_margin):
                continue
            next_hops = hops + 1
            queue.append((yy, xx, next_hops))
            distance = float(np.hypot(x_cells[xx]-x_cells[i],
                                      y_cells[yy]-y_cells[j]))
            if distance > 0.0:
                candidates.append((next_hops, distance, -float(A[pos]), yy, xx))
    candidates.sort()
    return [(yy, xx, distance) for _, distance, _, yy, xx in candidates]


def conservative_extrapolate_invalid_cells_2d(
        Q0, Q1, geometry, materials, x_cells, y_cells,
        max_hops=3, max_donors=8, pressure_margin_ratio=1.e-6,
        parallel_cfg=None, stage=""):
    """Last-resort conservative donor extrapolation for invalid subcells.

    Unlike small-cell merging, this repairs an invalid material subcell of
    ANY positive area fraction. Inverse-distance donor averages propose a
    target conservative state. Its Q correction is charged to same-material
    donor cells. If needed, convexly blend the group towards the EOS-valid
    uniform conservative pool while preserving every Q component.

    If the target-plus-donors budget has no admissible common state, refuse
    repair and let the existing driver halve dt. No positivity floors, mass
    injection, cross-interface transfers, or geometry changes are allowed.
    """
    if not isinstance(max_hops, (int, np.integer)) or max_hops < 1:
        raise ValueError("Conservative extrapolation max_hops must be >= 1.")
    if not isinstance(max_donors, (int, np.integer)) or not 1 <= max_donors <= 16:
        raise ValueError("Conservative extrapolation max_donors must be 1..16.")
    if not np.isfinite(pressure_margin_ratio) or not 0 <= pressure_margin_ratio < 1:
        raise ValueError("Conservative extrapolation pressure margin must be in [0,1).")
    Q = np.stack((Q0, Q1)).copy()
    before = np.sum(Q, axis=(1, 2))
    events = {"extrapolation_repaired": 0, "extrapolation_max_donors_used": 0,
              "extrapolation_min_blend": 1.0,
              "extrapolation_cells": []}
    for m in (0, 1):
        A = geometry[f"area_{m}"]
        F = geometry[f"face_length_{m}"]
        eos = materials[m]
        pc = float(eos.get("nasg", eos)["p_c"])
        margin = pressure_margin_ratio*max(abs(pc), 1.0)
        for j, i in _invalid_extrapolation_targets(Q[m], A, eos):
            # A previous target's correction may have fixed this cell.
            if _admissible(Q[m, j, i]/A[j, i], eos):
                continue
            candidates = _extrapolation_donors(
                j, i, A, F, Q[m], eos, x_cells, y_cells, max_hops, margin)
            if not candidates:
                raise VolumeStateError(
                    f"Conservative extrapolation {stage}: material {m} "
                    f"cell ({i},{j}) has no admissible open-face donors.")
            last_reason = "conservative pooled state is inadmissible"
            repaired = False
            for count in range(1, min(max_donors, len(candidates)) + 1):
                subset = candidates[:count]
                group = [(j, i)] + [(yy, xx) for yy, xx, _ in subset]
                total_area = sum(float(A[pos]) for pos in group)
                original = np.array([Q[m][pos] for pos in group], dtype=float)
                total_Q = np.sum(original, axis=0)
                pooled_state = total_Q/total_area
                if not _smallcut_is_safe(total_Q, total_area, eos, margin):
                    continue

                # First-order inverse-distance extrapolation from physically
                # admissible neighboring conservative states. Use donor area
                # in the weights to avoid amplifying extremely small cells.
                weights = np.array([float(A[yy, xx])/distance
                                    for yy, xx, distance in subset])
                weights /= np.sum(weights)
                estimate = np.sum(np.array([
                    Q[m, yy, xx]/A[yy, xx] for yy, xx, _ in subset]) *
                    weights[:, None], axis=0)
                if not _smallcut_is_safe(estimate, 1.0, eos, margin):
                    last_reason = "extrapolated state violates EOS margin"
                    continue

                proposal = original.copy()
                proposal[0] = A[j, i]*estimate
                correction = proposal[0] - original[0]
                # Larger donor areas carry more of the compensating Q change.
                donor_area = np.array([A[yy, xx] for yy, xx, _ in subset])
                donor_weights = donor_area/np.sum(donor_area)
                proposal[1:] -= donor_weights[:, None]*correction[None, :]

                pooled = np.array([A[pos]*pooled_state for pos in group])

                def valid(states):
                    return all(_smallcut_is_safe(states[k], A[pos], eos, margin)
                               for k, pos in enumerate(group))

                if valid(proposal):
                    theta = 1.0
                    repaired_Q = proposal
                else:
                    # The common pool is conservative and admissible. Move
                    # towards donor-based extrapolation as far as positivity
                    # allows; never accept a bad donor to fix one target.
                    lo, hi = 0.0, 1.0
                    for _ in range(48):
                        mid = 0.5*(lo+hi)
                        trial = (1.0-mid)*pooled + mid*proposal
                        if valid(trial):
                            lo = mid
                        else:
                            hi = mid
                    theta = lo
                    repaired_Q = (1.0-theta)*pooled + theta*proposal
                    if not valid(repaired_Q):
                        theta = max(0.0, theta-1.e-9)
                        repaired_Q = (1.0-theta)*pooled + theta*proposal

                # Remove the floating-point remainder without changing the
                # target's extrapolated estimate or discarding any quantity.
                repaired_Q[-1] += total_Q - np.sum(repaired_Q, axis=0)
                if not valid(repaired_Q):
                    last_reason = "roundoff correction violates EOS margin"
                    continue
                for k, pos in enumerate(group):
                    Q[m][pos] = repaired_Q[k]
                events["extrapolation_repaired"] += 1
                events["extrapolation_max_donors_used"] = max(
                    events["extrapolation_max_donors_used"], count)
                events["extrapolation_min_blend"] = min(
                    events["extrapolation_min_blend"], theta)
                events["extrapolation_cells"].append((m, i, j, count))
                repaired = True
                break
            if not repaired:
                raise VolumeStateError(
                    f"Conservative extrapolation {stage}: material {m} "
                    f"cell ({i},{j}) could not be repaired with at most "
                    f"{max_donors} donors ({last_reason}).")

    after = np.sum(Q, axis=(1, 2))
    if not np.allclose(before, after, rtol=1.e-12, atol=1.e-12):
        raise VolumeStateError("Conservative extrapolation violated material Q conservation.")
    _validate_quantities(Q[0], Q[1], geometry, materials,
                         parallel_cfg=parallel_cfg)
    return Q[0], Q[1], events


def advance_volume_euler_2d(Q0, Q1, old_geometry, new_geometry,
                            flux_x, flux_y, star_data, delta_t, materials,
                            x_cells, y_cells, max_hops=2,
                            merge_area_fraction=1.e-3, parallel_cfg=None,
                            small_cell_fraction=0.0,
                            small_cell_max_hops=3,
                            small_cell_pressure_margin_ratio=1.e-6,
                            adaptive_merge_max_cells=2,
                            conservative_extrapolation_enabled=False,
                            extrapolation_max_hops=3,
                            extrapolation_max_donors=8,
                            extrapolation_pressure_margin_ratio=1.e-6):
    """One conservative Euler sub-volume stage + 1D-inspired crossing handling."""
    if not np.isfinite(delta_t) or delta_t < 0:
        raise ValueError("Volume stage delta_t must be nonnegative and finite.")
    R0, R1 = compute_volume_residual_2d(
        old_geometry, flux_x, flux_y, star_data, parallel_cfg=parallel_cfg)
    new0, new1, report = redistribute_volume_crossings_2d(
        Q0 + delta_t*R0, Q1 + delta_t*R1,
        old_geometry, new_geometry, materials, star_data,
        x_cells, y_cells, max_hops=max_hops,
        validate=(merge_area_fraction <= 0 and
                  not conservative_extrapolation_enabled), parallel_cfg=parallel_cfg,
        allow_newborn_repair=True)
    if merge_area_fraction > 0:
        merge_stats = {}
        new0, new1, report["merged"] = merge_small_volume_cells_2d(
            new0, new1, new_geometry, materials, merge_area_fraction,
            parallel_cfg=parallel_cfg,
            adaptive_max_cells=adaptive_merge_max_cells,
            merge_stats=merge_stats,
            defer_invalid_to_extrapolation=conservative_extrapolation_enabled)
        report.update(merge_stats)
    if conservative_extrapolation_enabled:
        new0, new1, extrap_report = conservative_extrapolate_invalid_cells_2d(
            new0, new1, new_geometry, materials, x_cells, y_cells,
            max_hops=extrapolation_max_hops, max_donors=extrapolation_max_donors,
            pressure_margin_ratio=extrapolation_pressure_margin_ratio,
            parallel_cfg=parallel_cfg, stage="RK1")
        report.update(extrap_report)
    if small_cell_fraction > 0 and delta_t > 0:
        new0, new1, small_report = stabilize_small_volume_cells_2d(
            new0,new1,new_geometry,materials,star_data,x_cells,y_cells,
            threshold=small_cell_fraction,max_hops=small_cell_max_hops,
            pressure_margin_ratio=small_cell_pressure_margin_ratio,
            parallel_cfg=parallel_cfg,stage="RK1")
        report.update(small_report)
    return new0, new1, report


def finish_volume_rk2_2d(Q0_old, Q1_old, Q0_stage, Q1_stage,
                         geometry_old, geometry_stage, geometry_new,
                         flux_x_rk2, flux_y_rk2, stars_rk2,
                         delta_t, materials, x_cells, y_cells,
                         max_hops=2, merge_area_fraction=1.e-3,
                         parallel_cfg=None, small_cell_fraction=0.0,
                         small_cell_max_hops=3,
                         small_cell_pressure_margin_ratio=1.e-6,
                         adaptive_merge_max_cells=2,
                         conservative_extrapolation_enabled=False,
                         extrapolation_max_hops=3,
                         extrapolation_max_donors=8,
                         extrapolation_pressure_margin_ratio=1.e-6):
    """SSP-RK2 conservative Q combination, followed by crossing redistribution.

    RK1/2 fluxes, stage geometry and moving level-set must be computed outside
    this helper. No invocation of legacy Euler RHS happens in this Part 3.
    """
    if delta_t < 0 or not np.isfinite(delta_t):
        raise ValueError("Volume RK2 delta_t must be nonnegative and finite.")
    R0, R1 = compute_volume_residual_2d(
        geometry_stage, flux_x_rk2, flux_y_rk2, stars_rk2,
        parallel_cfg=parallel_cfg)
    candidate0 = 0.5*(Q0_old + Q0_stage + delta_t*R0)
    candidate1 = 0.5*(Q1_old + Q1_stage + delta_t*R1)
    out0, out1, report = redistribute_volume_crossings_2d(
        candidate0, candidate1, geometry_old, geometry_new,
        materials, stars_rk2, x_cells, y_cells, max_hops=max_hops,
        validate=(merge_area_fraction <= 0 and
                  not conservative_extrapolation_enabled), parallel_cfg=parallel_cfg,
        stage_geometry=geometry_stage, allow_newborn_repair=True)
    if merge_area_fraction > 0:
        merge_stats = {}
        out0, out1, report["merged"] = merge_small_volume_cells_2d(
            out0, out1, geometry_new, materials, merge_area_fraction,
            parallel_cfg=parallel_cfg,
            adaptive_max_cells=adaptive_merge_max_cells,
            merge_stats=merge_stats,
            defer_invalid_to_extrapolation=conservative_extrapolation_enabled)
        report.update(merge_stats)
    if conservative_extrapolation_enabled:
        out0, out1, extrap_report = conservative_extrapolate_invalid_cells_2d(
            out0, out1, geometry_new, materials, x_cells, y_cells,
            max_hops=extrapolation_max_hops, max_donors=extrapolation_max_donors,
            pressure_margin_ratio=extrapolation_pressure_margin_ratio,
            parallel_cfg=parallel_cfg, stage="RK2")
        report.update(extrap_report)
    if small_cell_fraction > 0 and delta_t > 0:
        out0,out1,small_report = stabilize_small_volume_cells_2d(
            out0,out1,geometry_new,materials,stars_rk2,x_cells,y_cells,
            threshold=small_cell_fraction,max_hops=small_cell_max_hops,
            pressure_margin_ratio=small_cell_pressure_margin_ratio,
            parallel_cfg=parallel_cfg,stage="RK2")
        report.update(small_report)
    return out0, out1, report


def compute_volume_dt_cfl_2d(Q0, Q1, geometry, dx, dy, materials, CFL,
                             parallel_cfg=None):
    """CFL based on BOTH material states, including minority cut-cell states."""
    U0, U1 = recover_volume_states_2d(
        Q0, Q1, geometry, materials, parallel_cfg=parallel_cfg)
    dx = np.asarray(dx, dtype=float)
    dy = np.asarray(dy, dtype=float)
    if dx.shape != (Q0.shape[1],) or dy.shape != (Q0.shape[0],):
        raise ValueError("Volume CFL: invalid cell widths.")
    if not np.isfinite(CFL) or CFL <= 0 or np.any(dx <= 0) or np.any(dy <= 0):
        raise ValueError("Volume CFL: CFL and cell widths must be positive.")
    largest = 0.0
    for m, U in enumerate((U0, U1)):
        present = geometry[f"area_{m}"] > 0
        if not np.any(present):
            continue
        rho = U[..., 0][present]
        u = U[..., 1][present]/rho
        v = U[..., 2][present]/rho
        e = U[..., 3][present]/rho - 0.5*(u*u+v*v)
        sound = np.asarray(c_of_rho_e(rho, e, materials[m]))
        rate = ((abs(u)+sound)/np.broadcast_to(dx[None, :], present.shape)[present]
                + (abs(v)+sound)/np.broadcast_to(dy[:, None], present.shape)[present])
        largest = max(largest, float(np.max(rate)))
    if largest <= 0 or not np.isfinite(largest):
        raise VolumeStateError("Volume CFL: invalid wave speeds.")
    return float(CFL)/largest


def volume_boundary_flux_2d(flux_x, flux_y):
    """Global outward boundary flux rate for each material, shape (2,4)."""
    return (flux_x[:, :, -1].sum(axis=1)-flux_x[:, :, 0].sum(axis=1)
            + flux_y[:, -1].sum(axis=1)-flux_y[:, 0].sum(axis=1))


def _volume_failure_diagnostics(function):
    """Always report rejected Volume stage errors, independent of Numba.

    A decorator keeps the original Volume step's RK variables and traceback
    intact. Only the failed path walks those frames, prints a full (i,j)
    neighborhood, and appends it to the configured failure log. No stage
    state/flux is modified. In particular a failed pre-RK1 Riemann solve
    cannot provide a fictitious t^(n+1) state: that absence is explicit.
    """
    @wraps(function)
    def with_failure_report(Q0, Q1, phi, x_faces, y_faces, cfg,
                            delta_t, *args, **kwargs):
        try:
            return function(Q0, Q1, phi, x_faces, y_faces, cfg,
                            delta_t, *args, **kwargs)
        except Exception as exc:
            opts = (cfg or {}).get("multiphase", {}).get("volume_solver", {})
            if opts.get("failure_diagnostics", True):
                try:
                    from models.volume_failure_neighborhood import build_failure_neighborhood_report
                    # Preserve the raised exception's entire original traceback.
                    import inspect
                    call_frame = inspect.currentframe()
                    runner_context = {}
                    try:
                        parent = call_frame.f_back
                        while parent is not None:
                            if parent.f_code.co_name == "_run_volume":
                                runner_context = {
                                    "t": parent.f_locals.get("t"),
                                    "retries": parent.f_locals.get("retries")}
                                break
                            parent = parent.f_back
                    finally:
                        del call_frame
                    report = build_failure_neighborhood_report(
                        exc, exc.__traceback__, (Q0,Q1,phi,x_faces,y_faces),
                        cfg, delta_t,
                        kwargs.get("step", args[0] if args else 1),
                        runner_context=runner_context)
                    if opts.get("failure_debug_print", True):
                        print(report, file=sys.stderr, flush=True)
                    _write_failure_neighborhood_log(report, cfg)
                except Exception as debug_exc:
                    print(f"Volume failure neighborhood diagnostic itself failed: "
                          f"{type(debug_exc).__name__}: {debug_exc}",
                          file=sys.stderr, flush=True)
            raise
    return with_failure_report


def _write_failure_neighborhood_log(report, cfg):
    """Append failure report to a file without a second console print."""
    opts = (cfg or {}).get("multiphase", {}).get("volume_solver", {})
    target = opts.get("failure_debug_file", "volume_failure_neighborhood.log")
    if not target:
        return
    file_path = Path(str(target))
    if not file_path.is_absolute():
        out = cfg.get("output", {})
        file_path = Path(out.get("folder_name", out.get("prefix", ".")))/file_path
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open("a", encoding="utf-8") as handle:
            handle.write(report+"\n")
    except OSError as err:
        print(f"Failure neighborhood file unavailable: {err}", file=sys.stderr, flush=True)


@_volume_failure_diagnostics
def volume_step_2d(Q0, Q1, phi, x_faces, y_faces, cfg, delta_t,
                   step=1, max_hops=None, merge_area_fraction=None,
                   max_interface_cfl=None, adaptive_merge_max_cells=2,
                   conservative_extrapolation_enabled=False,
                   pre_riemann_merge_enabled=False,
                   pre_riemann_merge_max_cells=5):
    """One independent, coupled 2D Volume / level-set SSP-RK2 step.

    Called both by the regular Volume runner and by standalone tests.
    It uses the case-selected reconstruction/flux on fixed faces, the NASG
    Riemann solver, and the Part-2 normal-speed level-set extension.

    Returns Q0_new, Q1_new, phi_new, material_id_new, diagnostics.
    Optional signed-distance reinitialization conserves Q totals by a
    same-material remap; it does NOT guarantee exact area conservation.
    """
    from models.level_set_volume_2d import compute_level_set_rhs_volume_2d
    from models.level_set_solution import _read_level_set_settings
    from models.rhs_euler_2d import rhs_volume_2d

    options = cfg.get("multiphase", {}).get("volume_solver", {})
    selected_normal_mode = volume_effective_normal_mode(cfg)  # validate once per step
    selected_riemann_method = volume_interface_riemann_method(cfg)
    if max_hops is None:
        max_hops = int(options.get("max_hops", 2))
    if merge_area_fraction is None:
        merge_area_fraction = float(options.get("merge_area_fraction", 1.e-3))
    if max_interface_cfl is None:
        max_interface_cfl = float(options.get("max_interface_cfl", 0.5))
    # Replace the old post-RK 1% star stabilization with failure-triggered
    # pre-Riemann pooling in cases that select the new method. The historical
    # implementation remains available to legacy configurations only.
    small_fraction = (0.0 if options.get("pre_riemann_merge_enabled", False)
                      else float(options.get("small_cell_fraction", 0.01)))
    small_hops = int(options.get("small_cell_max_hops", 3))
    small_margin = float(options.get("small_cell_pressure_margin_ratio", 1.e-6))
    extrap_hops = options.get("conservative_extrapolation_max_hops", 3)
    extrap_donors = options.get("conservative_extrapolation_max_donors", 8)
    extrap_margin = float(options.get("conservative_extrapolation_pressure_margin_ratio", 1.e-6))
    if max_hops < 1 or not 0 <= merge_area_fraction < 1 or max_interface_cfl <= 0:
        raise ValueError("Volume options: max_hops>=1, 0<=merge_fraction<1, interface_cfl>0.")
    if not 0 <= small_fraction < 1 or small_hops < 1 or not 0 <= small_margin < 1:
        raise ValueError("Volume small-cell fraction, donor search hops, or pressure margin invalid.")
    if delta_t < 0 or not np.isfinite(delta_t):
        raise ValueError("Volume step requires a nonnegative finite delta_t.")
    if not isinstance(adaptive_merge_max_cells, (int, np.integer)) or not 2 <= adaptive_merge_max_cells <= 5:
        raise ValueError("adaptive_merge_max_cells must be an integer between 2 and 5.")
    if not isinstance(pre_riemann_merge_max_cells, (int, np.integer)) or not 2 <= pre_riemann_merge_max_cells <= 5:
        raise ValueError("pre_riemann_merge_max_cells must be an integer between 2 and 5.")
    if pre_riemann_merge_enabled and selected_riemann_method != "SingleInterfaceNormal":
        raise ValueError("Pre-Riemann recovery requires SingleInterfaceNormal.")
    max_pre_riemann_events = int(options.get("pre_riemann_merge_max_events_per_stage", 8))
    if max_pre_riemann_events < 1:
        raise ValueError("pre_riemann_merge_max_events_per_stage must be >= 1.")
    if (not isinstance(extrap_hops, (int, np.integer)) or extrap_hops < 1 or
            not isinstance(extrap_donors, (int, np.integer)) or not 1 <= extrap_donors <= 16 or
            not np.isfinite(extrap_margin) or not 0 <= extrap_margin < 1):
        raise ValueError("Volume conservative extrapolation options are invalid.")

    background, inside, reinit_cfg = _read_level_set_settings(cfg)
    if (background, inside) != (0, 1):
        raise NotImplementedError("2D Volume currently requires background=0, level-set material=1.")
    frequency = int(reinit_cfg.get("frequency", 0))
    # Reinitialization is applied after the RK2 sub-volume update, with a
    # conservative same-material remap if its geometry changes.
    dx = np.diff(x_faces)
    dy = np.diff(y_faces)
    x = 0.5*(x_faces[:-1] + x_faces[1:])
    y = 0.5*(y_faces[:-1] + y_faces[1:])
    materials = cfg["equations"]["materials"]
    geometry_old = reconstruct_volume_geometry_2d(phi, x_faces, y_faces, cfg)
    _validate_quantities(Q0, Q1, geometry_old, materials, parallel_cfg=cfg)

    def rhs_for_stage(phi_stage, geom, q0, q1, stage):
        # Always try the original Riemann input first. Only on its failure,
        # and only when explicitly enabled by the runner's third retry,
        # conservatively pool 2..5 same-material cells and repeat the ENTIRE
        # RHS (interface Riemann + same-material face fluxes).
        corrections = []
        excluded = set()
        for _event in range(max_pre_riemann_events + 1):
            try:
                _, _, Fx, Fy, star = rhs_volume_2d(
                    q0, q1, phi_stage, geom, x_faces, y_faces, materials, cfg)
                break
            except VolumeRiemannFailure as failure:
                if not pre_riemann_merge_enabled or _event >= max_pre_riemann_events:
                    raise
                q0, q1, correction = conservative_pre_riemann_merge_2d(
                    q0, q1, geom, materials, failure,
                    max_cells=pre_riemann_merge_max_cells, excluded=excluded)
                excluded.add((correction["material"], correction["group"]))
                corrections.append(correction)
                _validate_quantities(q0, q1, geom, materials, parallel_cfg=cfg)
        # The CFL limit must use the velocity which ACTUALLY advects phi:
        # full Cartesian Riemann velocity or geometric-normal projection.
        if len(star["segments"]):
            ix = star["segments"][:, 0].astype(int)
            iy = star["segments"][:, 1].astype(int)
            interface_cfl = np.maximum(
                np.abs(star["interface_velocities"][:, 0])*delta_t/dx[ix],
                np.abs(star["interface_velocities"][:, 1])*delta_t/dy[iy])
            if np.max(interface_cfl) > max_interface_cfl:
                raise VolumeStateError(
                    "Interface moved too far in one RK stage; reduce delta_t.")
        U0, U1 = recover_volume_states_2d(
            q0, q1, geom, materials, parallel_cfg=cfg)
        auxiliary = representative_volume_state_2d(U0, U1, geom)
        def prescribed_stars(_phi, segments, _stage):
            if not np.allclose(segments, star["segments"], atol=1.e-12, rtol=1.e-12):
                raise VolumeStateError("Level-set and Volume interface segment ordering differ.")
            return star["velocities"]
        phi_rhs = compute_level_set_rhs_volume_2d(
            auxiliary, phi_stage, x, y, dx, dy,
            prescribed_stars, cfg, stage=stage,
            interface_segments=star["segments"],
            interface_normals=star["star_normals"])
        return phi_rhs, Fx, Fy, star, q0, q1, corrections

    rphi1, Fx1, Fy1, star1, Q0, Q1, pre_riemann_rk1 = rhs_for_stage(
        phi, geometry_old, Q0, Q1, 1)
    phi_stage = phi + delta_t*rphi1
    geom_stage = reconstruct_volume_geometry_2d(
        phi_stage, x_faces, y_faces, cfg)
    newborn_rk1 = []
    for _ in range(_NEWBORN_ORPHAN_MAX_REPAIRS_PER_STAGE + 1):
        try:
            Q0_stage, Q1_stage, report1 = advance_volume_euler_2d(
                Q0, Q1, geometry_old, geom_stage, Fx1, Fy1, star1,
                delta_t, materials, x, y,
                max_hops=max_hops, merge_area_fraction=merge_area_fraction,
                parallel_cfg=cfg, small_cell_fraction=small_fraction,
                small_cell_max_hops=small_hops,
                small_cell_pressure_margin_ratio=small_margin,
                adaptive_merge_max_cells=adaptive_merge_max_cells,
                conservative_extrapolation_enabled=conservative_extrapolation_enabled,
                extrapolation_max_hops=extrap_hops,
                extrapolation_max_donors=extrap_donors,
                extrapolation_pressure_margin_ratio=extrap_margin)
            break
        except VolumeDonorlessNewbornError as failure:
            if len(newborn_rk1) >= _NEWBORN_ORPHAN_MAX_REPAIRS_PER_STAGE:
                raise
            repair = suppress_donorless_newborn_sliver_2d(
                phi_stage, geometry_old, geom_stage, failure,
                x_faces, y_faces, cfg)
            if repair is None:
                raise
            phi_stage, geom_stage, detail = repair
            newborn_rk1.append(detail)

    rphi2, Fx2, Fy2, star2, Q0_stage, Q1_stage, pre_riemann_rk2 = rhs_for_stage(
        phi_stage, geom_stage, Q0_stage, Q1_stage, 2)
    phi_next = 0.5*(phi + phi_stage + delta_t*rphi2)
    geom_final = reconstruct_volume_geometry_2d(
        phi_next, x_faces, y_faces, cfg)
    newborn_rk2 = []
    for _ in range(_NEWBORN_ORPHAN_MAX_REPAIRS_PER_STAGE + 1):
        try:
            Q0_final, Q1_final, report2 = finish_volume_rk2_2d(
                Q0, Q1, Q0_stage, Q1_stage,
                geometry_old, geom_stage, geom_final,
                Fx2, Fy2, star2, delta_t, materials, x, y,
                max_hops=max_hops, merge_area_fraction=merge_area_fraction,
                parallel_cfg=cfg, small_cell_fraction=small_fraction,
                small_cell_max_hops=small_hops,
                small_cell_pressure_margin_ratio=small_margin,
                adaptive_merge_max_cells=adaptive_merge_max_cells,
                conservative_extrapolation_enabled=conservative_extrapolation_enabled,
                extrapolation_max_hops=extrap_hops,
                extrapolation_max_donors=extrap_donors,
                extrapolation_pressure_margin_ratio=extrap_margin)
            break
        except VolumeDonorlessNewbornError as failure:
            if len(newborn_rk2) >= _NEWBORN_ORPHAN_MAX_REPAIRS_PER_STAGE:
                raise
            repair = suppress_donorless_newborn_sliver_2d(
                phi_next, geometry_old, geom_final, failure,
                x_faces, y_faces, cfg)
            if repair is None:
                raise
            phi_next, geom_final, detail = repair
            newborn_rk2.append(detail)

    # Optional reinitialization: Q totals are unchanged. If reinitialization
    # changes material occupancy, redistribute only within the same material.
    reinitialized = False
    reinit_events = {"entered": 0, "left": 0, "merged": 0}
    newborn_reinit = []
    if frequency > 0 and step > 0 and step % frequency == 0:
        from models.level_set_solution import reinitialize_level_set_2d
        phi_reinit = reinitialize_level_set_2d(
            x, y, dx, dy, phi_next, reinit_cfg, cfg.get("parallel", {}))
        reinit_geometry = reconstruct_volume_geometry_2d(
            phi_reinit, x_faces, y_faces, cfg)
        for _ in range(_NEWBORN_ORPHAN_MAX_REPAIRS_PER_STAGE + 1):
            try:
                Q0_final, Q1_final, reinit_events = redistribute_volume_crossings_2d(
                    Q0_final, Q1_final, geom_final, reinit_geometry, materials,
                    star2, x, y, max_hops=max_hops,
                    validate=(merge_area_fraction <= 0 and
                              not conservative_extrapolation_enabled), parallel_cfg=cfg,
                    allow_newborn_repair=True)
                break
            except VolumeDonorlessNewbornError as failure:
                if len(newborn_reinit) >= _NEWBORN_ORPHAN_MAX_REPAIRS_PER_STAGE:
                    raise
                repair = suppress_donorless_newborn_sliver_2d(
                    phi_reinit, geom_final, reinit_geometry, failure,
                    x_faces, y_faces, cfg)
                if repair is None:
                    raise
                phi_reinit, reinit_geometry, detail = repair
                newborn_reinit.append(detail)
        if merge_area_fraction > 0:
            merge_stats = {}
            Q0_final, Q1_final, reinit_events["merged"] = merge_small_volume_cells_2d(
                Q0_final, Q1_final, reinit_geometry, materials,
                merge_area_fraction, parallel_cfg=cfg,
                adaptive_max_cells=adaptive_merge_max_cells,
                merge_stats=merge_stats,
                defer_invalid_to_extrapolation=conservative_extrapolation_enabled)
            reinit_events.update(merge_stats)
        if conservative_extrapolation_enabled:
            Q0_final, Q1_final, extrap_report = conservative_extrapolate_invalid_cells_2d(
                Q0_final, Q1_final, reinit_geometry, materials, x, y,
                max_hops=extrap_hops, max_donors=extrap_donors,
                pressure_margin_ratio=extrap_margin,
                parallel_cfg=cfg, stage="Reinitialization")
            reinit_events.update(extrap_report)
        phi_next = phi_reinit
        geom_final = reinit_geometry
        if small_fraction > 0:
            Q0_final,Q1_final,small_reinit = stabilize_small_volume_cells_2d(
                Q0_final,Q1_final,geom_final,materials,star2,x,y,
                threshold=small_fraction,max_hops=small_hops,
                pressure_margin_ratio=small_margin,
                parallel_cfg=cfg,stage="Reinitialization")
            reinit_events.update(small_reinit)
        reinitialized = True

    R01, R11 = compute_volume_residual_2d(
        geometry_old, Fx1, Fy1, star1, parallel_cfg=cfg)
    R02, R12 = compute_volume_residual_2d(
        geom_stage, Fx2, Fy2, star2, parallel_cfg=cfg)
    budget = 0.5*delta_t*(
        np.stack((R01, R11)).sum(axis=(1, 2))
        + np.stack((R02, R12)).sum(axis=(1, 2)))
    actual = np.stack((Q0_final-Q0, Q1_final-Q1)).sum(axis=(1, 2))
    # SSP-RK2 averages the stage-1 extensive state with weight 1/2.
    # Stage-2 and reinitialization discards act directly on the final Q.
    # Account explicitly for these intentional losses; do not disguise
    # them as conservative fluxes or hide them from the global mass history.
    orphan_loss = (0.5 * report1["orphan_discarded_Q"]
                   + report2["orphan_discarded_Q"]
                   + reinit_events.get("orphan_discarded_Q", np.zeros((2, 4))))
    orphan_absolute = (0.5 * report1["orphan_discarded_abs_Q"]
                       + report2["orphan_discarded_abs_Q"]
                       + reinit_events.get("orphan_discarded_abs_Q", np.zeros((2, 4))))
    error = actual - (budget - orphan_loss)
    tolerance = 5.e-10 * max(1.0, float(np.max(abs(np.stack((Q0, Q1)).sum(axis=(1, 2))))))
    if np.max(abs(error)) > tolerance:
        diagnostic = "\n".join((
            "", "="*90, "VOLUME RK2 GLOBAL CONSERVATION BUDGET FAILURE",
            f"step={step}, dt={delta_t:.17e}",
            f"expected_integrated_residual={np.array2string(budget,precision=16)}",
            f"expected_orphan_discard={np.array2string(orphan_loss,precision=16)}",
            f"actual_Q_change={np.array2string(actual,precision=16)}",
            f"difference={np.array2string(error,precision=16)}",
            f"tolerance={tolerance:.17e}",
            f"rk1_events={report1}", f"rk2_events={report2}", "="*90, ""))
        path = _save_volume_debug_report(
            diagnostic,cfg,file_key="swept_debug_file",
            default_file="volume_swept_failures.log")
        raise VolumeStateError(
            f"Volume RK2 stage conservation budget failed; details: {path}")
    outward_flux = 0.5*delta_t*(
        volume_boundary_flux_2d(Fx1, Fy1)+volume_boundary_flux_2d(Fx2, Fy2))
    return Q0_final, Q1_final, phi_next, (phi_next < 0).astype(int), {
        "conservation_error": error,
        "newborn_slivers_suppressed_rk1": newborn_rk1,
        "newborn_slivers_suppressed_rk2": newborn_rk2,
        "newborn_slivers_suppressed_reinit": newborn_reinit,
        "newborn_slivers_suppressed_total": (
            len(newborn_rk1) + len(newborn_rk2) + len(newborn_reinit)),
        "orphan_discarded_Q": orphan_loss,
        "orphan_discarded_abs_Q": orphan_absolute,
        "orphan_discarded_groups": sum(int(ev.get("orphan_discarded_groups", 0))
                                         for ev in (report1, report2, reinit_events)),
        "orphan_discarded_cells": sum(int(ev.get("orphan_discarded_cells", 0))
                                        for ev in (report1, report2, reinit_events)),
        "boundary_flux_integrated": outward_flux,
        "reinitialized": reinitialized,
        "reinit_events": reinit_events,
        "material_area": np.array([geom_final["area_0"].sum(), geom_final["area_1"].sum()]),
        "mass_error": error[:, 0],
        "rk1_events": report1, "rk2_events": report2,
        "normal_mode": selected_normal_mode,
        "interface_riemann_method": selected_riemann_method,
        "adaptive_merge_max_cells": adaptive_merge_max_cells,
        "conservative_extrapolation_enabled": conservative_extrapolation_enabled,
        "pre_riemann_merge_enabled": pre_riemann_merge_enabled,
        "pre_riemann_merge_events_rk1": pre_riemann_rk1,
        "pre_riemann_merge_events_rk2": pre_riemann_rk2,
        "pre_riemann_merge_total": len(pre_riemann_rk1) + len(pre_riemann_rk2),
        "normal_star_flux_fallback_enabled": _single_pressure_fallback_option(cfg),
        "normal_star_flux_fallback_rk1": star1["normal_star_flux_fallback_count"],
        "normal_star_flux_fallback_rk2": star2["normal_star_flux_fallback_count"],
        "normal_star_flux_fallback_total": (
            star1["normal_star_flux_fallback_count"] +
            star2["normal_star_flux_fallback_count"]),
        "max_pressure_difference": max(
            float(np.max(abs(star1["pressure"][:, 0]-star1["pressure"][:, 1])))
            if len(star1["segments"]) else 0.0,
            float(np.max(abs(star2["pressure"][:, 0]-star2["pressure"][:, 1])))
            if len(star2["segments"]) else 0.0),
    }