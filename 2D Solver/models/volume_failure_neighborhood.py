"""Read-only, full-precision Volume failure snapshots.

Only invoked when the coupled Volume/RK2 step raises. Reports the original
accepted t^n state, every available tentative RK stage, and the attempted
t^(n+1) state (if built), plus all 8 immediate neighbors and the center.
Never repairs, modifies, or silently invents a candidate state. Safe with Numba
because reporting happens in Python after the compiled kernel returns/raises.
"""

from datetime import datetime, timezone
import re
import traceback

import numpy as np


def _formatted(arr):
    return np.array2string(np.asarray(arr), precision=16, separator=",",
                           max_line_width=240, threshold=10000,
                           formatter={"float_kind": lambda value: f"{value:.16e}"})


def _fit_shape(arr, shape):
    return isinstance(arr, np.ndarray) and arr.shape[:2] == shape


def _primitive(q, area, eos):
    if area <= 0:
        return "absent (A=0)" if np.all(q == 0) else "INVALID: Q exists but A=0"
    raw = q/area
    gamma, pc, b, qref = (float(eos.get("nasg", eos)[key])
                          for key in ("gamma", "p_c", "b", "q"))
    rho, mx, my, energy = raw
    with np.errstate(all="ignore"):
        u = float(np.divide(mx, rho))
        v = float(np.divide(my, rho))
        specific_total = float(np.divide(energy, rho))
        specific_internal = specific_total - 0.5*(u*u+v*v)
        p = (gamma-1.0)*rho*(specific_internal-qref)/(1.0-b*rho)-gamma*pc
        c2 = gamma*(p+pc)/(rho*(1.0-b*rho))
        c = float(np.sqrt(c2)) if c2 >= 0 and np.isfinite(c2) else float("nan")
    valid = (np.isfinite(rho) and rho > 0 and np.isfinite(p) and p+pc > 0
             and 1.0-b*rho > 0 and np.isfinite(c))
    return (f"U=[rho={rho:.16e},rho_u={mx:.16e},rho_v={my:.16e},rho_E={energy:.16e}] "
            f"rho={rho:.16e} u={u:.16e} v={v:.16e} E={specific_total:.16e} "
            f"e={specific_internal:.16e} p={p:.16e} p_plus_pc={p+pc:.16e} "
            f"c={c:.16e} c2={c2:.16e} state={'valid' if valid else 'INVALID'}")


def _find_error_cells(exc, frames, shape, max_cells):
    ny,nx=shape
    found=[]
    def add(j,i,reason):
        try:
            j,i=int(j),int(i)
        except (ValueError,TypeError,OverflowError):
            return
        if 0<=j<ny and 0<=i<nx and (j,i) not in [(a,b) for a,b,_ in found]:
            found.append((j,i,reason))
    msg=str(exc)
    for match in re.finditer(r"\bi\s*=\s*(\d+)\s*[,;]\s*j\s*=\s*(\d+)", msg):
        add(match.group(2),match.group(1),"location in exception")
    for match in re.finditer(r"(?:cell|at|target)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", msg, re.I):
        add(match.group(2),match.group(1),"position in exception (i,j)")
    for name,local in reversed(frames):
        if name == "compute_segment_riemann_2d":
            seg=local.get("segments")
            if isinstance(seg,np.ndarray):
                k=local.get("first")
                if isinstance(k,(int,np.integer)) and 0<=k<len(seg):
                    add(int(seg[k,1]),int(seg[k,0]),f"first failed Riemann segment {k}")
                elif "k" in local and 0<=int(local["k"])<len(seg):
                    k=int(local["k"])
                    add(int(seg[k,1]),int(seg[k,0]),f"active Riemann segment {k}")
        if name in ("_report_swept_region_failure", "redistribute_volume_crossings_2d"):
            seed=local.get("seed")
            if isinstance(seed,(tuple,list)) and len(seed)==2:
                add(seed[0],seed[1],"swept remap target")
        if name in ("_validate_quantities", "recover_volume_states_2d", "_raise_zero_area_Q_detail",
                    "merge_small_volume_cells_2d", "stabilize_small_volume_cells_2d"):
            if "j" in local and "i" in local:
                add(local["j"],local["i"],f"{name} cell")
        if len(found)>=max_cells:
            break
    if not found:
        for name,local in reversed(frames):
            for key in ("phi", "phi_stage", "phi_next", "Q0", "Q1"):
                arr=local.get(key)
                if _fit_shape(arr,shape):
                    bad=np.argwhere(~np.isfinite(arr))
                    if len(bad):
                        add(bad[0,0],bad[0,1],f"first nonfinite {key}")
                        break
            if found:
                break
    if not found:
        # No reliable cell index from a global/topological failure.
        add(ny//2,nx//2,"representative grid center (failure has no localized index)")
    return found[:max_cells]


def _snap_line(lines, label, phi, geom, q0, q1, jj, ii, materials, extra=None,
               baseline=None, x_faces=None, y_faces=None):
    lines.append(f"  ----- {label}: CELL (i={ii}, j={jj}) -----")
    if x_faces is not None and y_faces is not None:
        lines.append(f"  x_center={.5*(x_faces[ii]+x_faces[ii+1]):.16e} "
                     f"y_center={.5*(y_faces[jj]+y_faces[jj+1]):.16e}")
    if _fit_shape(phi, q0.shape[:2] if isinstance(q0,np.ndarray) else phi.shape):
        lines.append(f"  phi_center={phi[jj,ii]:.16e} "
                     f"cell_center_material_id={int(phi[jj,ii]<0)}")
    if geom is None:
        lines.append("  geometry unavailable at this stage")
    else:
        a0,a1=(float(geom[f"area_{m}"][jj,ii]) for m in (0,1))
        total=a0+a1
        lines.append(f"  A0={a0:.16e} A1={a1:.16e} Acell={total:.16e} "
                     f"alpha0={a0/total if total>0 else np.nan:.16e} "
                     f"alpha1={a1/total if total>0 else np.nan:.16e}")
        nodes=geom.get("phi_node")
        if isinstance(nodes,np.ndarray):
            lines.append(f"  phi_nodes[j:j+2,i:i+2]={_formatted(nodes[jj:jj+2,ii:ii+2])}")
        for m in (0,1):
            face=geom.get(f"face_length_{m}")
            if face is not None:
                lines.append(f"  material{m} face_apertures[L,R,B,T]={_formatted(face[jj,ii])}")
        face_inter=geom.get("face_interface_length")
        if face_inter is not None:
            lines.append(f"  face_interface_length[L,R,B,T]={_formatted(face_inter[jj,ii])}")
        if baseline is not None:
            oldgeom=baseline[1]
            if oldgeom is not None:
                lines.append(f"  dA0_from_tn={a0-float(oldgeom['area_0'][jj,ii]):.16e} "
                             f"dA1_from_tn={a1-float(oldgeom['area_1'][jj,ii]):.16e}")
    for m, q in enumerate((q0,q1)):
        if not _fit_shape(q,phi.shape):
            lines.append(f"  Material {m} Q unavailable")
            continue
        cell=q[jj,ii]
        lines.append(f"  Q{m} [mass,momentum_x,momentum_y,total_energy]={_formatted(cell)}")
        if geom is not None:
            area=float(geom[f"area_{m}"][jj,ii])
            lines.append(f"  material{m} {_primitive(cell,area,materials[m])}")
        if baseline is not None and isinstance(baseline[0],(tuple,list)):
            oldq=baseline[0][m]
            lines.append(f"  material{m} dQ_from_tn={_formatted(cell-oldq[jj,ii])}")
    if extra:
        for field, array in extra.items():
            if _fit_shape(array,phi.shape):
                lines.append(f"  {field}={_formatted(array[jj,ii])}")


def _segment_detail(lines, star, j, i, name, max_segments=8):
    if not isinstance(star,dict):
        return
    seg=star.get("segments")
    if not isinstance(seg,np.ndarray) or seg.ndim!=2 or len(seg)==0:
        return
    mask=(np.abs(seg[:,0]-i)<=1)&(np.abs(seg[:,1]-j)<=1)
    indices=np.flatnonzero(mask)[:max_segments]
    if len(indices)==0:
        return
    lines.append(f"  {name} nearby interface segments (up to {max_segments}):")
    for k in indices:
        geomnormal=seg[k,6:8]
        selected=star.get("star_normals")
        selected=selected[k] if isinstance(selected,np.ndarray) else np.full(2,np.nan)
        vel=star.get("velocities")
        vel=vel[k] if isinstance(vel,np.ndarray) else np.full(2,np.nan)
        moved=star.get("interface_velocities")
        moved=moved[k] if isinstance(moved,np.ndarray) else np.full(2,np.nan)
        lines.append(f"    segment={k} cell=(i={int(seg[k,0])},j={int(seg[k,1])}) "
                     f"length={seg[k,8]:.16e} geometric_n={_formatted(geomnormal)} "
                     f"selected_n={_formatted(selected)} dot_n={np.dot(geomnormal,selected):.16e} "
                     f"Riemann_vel={_formatted(vel)} interface_motion_vel={_formatted(moved)} "
                     f"normal_speed={np.dot(vel,geomnormal):.16e}")
        for key in ("pressure", "directional_pressure_raw", "directional_velocities_raw",
                    "normal_star_flux_fallback_mask", "normal_pressure",
                    "flux", "star_0", "star_1"):
            val=star.get(key)
            if isinstance(val,np.ndarray):
                lines.append(f"    {key}={_formatted(val[k])}")


def build_failure_neighborhood_report(exc, tb, inputs, cfg, dt, step,
                                      runner_context=None):
    """Produce reproducible diagnostics without altering the rejected states."""
    frames=[]
    for frame, lineno in traceback.walk_tb(tb):
        frames.append((frame.f_code.co_name,frame.f_locals.copy()))
    # The stage implementation is the authoritative record of completed
    # temporaries. The runner is needed only for the absolute physical time.
    state=next((local for name,local in frames if name=="volume_step_2d" and
                "geometry_old" in local),{})
    if not state:
        state=next((local for name,local in frames if name=="volume_step_2d"),{})
    runner=runner_context or next((local for name,local in frames if name=="_run_volume"),{})
    Q0,Q1,phi,x_faces,y_faces=inputs
    shape=phi.shape
    opts=cfg.get("multiphase",{}).get("volume_solver",{})
    max_cells=max(1,min(10,int(opts.get("failure_debug_max_centers",3))))
    radius=max(1,min(3,int(opts.get("failure_debug_radius",1))))
    errors=_find_error_cells(exc,frames,shape,max_cells)
    stage_names=[name for name,_ in frames if name in
                 ("rhs_for_stage","compute_segment_riemann_2d","advance_volume_euler_2d",
                  "finish_volume_rk2_2d","redistribute_volume_crossings_2d",
                  "reconstruct_interface_2d","reinitialize_level_set_2d")]
    # If a frame exited with an exception during an operation, it may contain
    # a partially assembled candidate. Only completed arrays are shown.
    oldgeom=state.get("geometry_old")
    stages=[("t^n ACCEPTED (unchanged)",phi,oldgeom,Q0,Q1,"star1")]
    q0s,q1s=state.get("Q0_stage"),state.get("Q1_stage")
    rk1=next((local for name,local in frames if name=="advance_volume_euler_2d"),{})
    rk2=next((local for name,local in frames if name=="finish_volume_rk2_2d"),{})
    if (_fit_shape(state.get("phi_stage"),shape) and
            _fit_shape(rk1.get("R0"),shape) and _fit_shape(rk1.get("R1"),shape)):
        stages.append(("RK1 RAW FLUX t^n+dt (before remapping)",
                       state["phi_stage"],state.get("geom_stage"),
                       Q0+dt*rk1["R0"],Q1+dt*rk1["R1"],"star1"))
    if _fit_shape(state.get("phi_stage"),shape):
        stages.append(("RK1 attempted t^n+dt (after remapping, if available)",
                       state["phi_stage"],state.get("geom_stage"),
                       q0s,q1s,"star2"))
    if (_fit_shape(state.get("phi_next"),shape) and
            _fit_shape(rk2.get("candidate0"),shape) and
            _fit_shape(rk2.get("candidate1"),shape)):
        stages.append(("RK2 RAW FLUX t^(n+1) (before remapping)",
                       state["phi_next"],state.get("geom_final"),
                       rk2["candidate0"],rk2["candidate1"],"star2"))
    if _fit_shape(state.get("phi_next"),shape):
        stages.append(("attempted t^(n+1) level set",state["phi_next"],state.get("geom_final"),
                       state.get("Q0_final"),state.get("Q1_final"),"star2"))
    final_available=(_fit_shape(state.get("phi_next"),shape) and
                     _fit_shape(state.get("Q0_final"),shape) and
                     _fit_shape(state.get("Q1_final"),shape))
    lines=["", "="*112,"VOLUME COUPLED FAILURE: t^n / t^(n+1) COMPLETE NEIGHBORHOOD DIAGNOSTIC",
           "UTC="+datetime.now(timezone.utc).isoformat(timespec="seconds"),
           f"failure_class={type(exc).__name__} failure_message={str(exc)}",
           f"step_attempted={step}, t^n={runner.get('t','unknown (standalone)')}, "
           f"dt={dt:.16e}, physical_t^(n+1)="+
              (f"{float(runner['t'])+dt:.16e}" if "t" in runner else "unknown (standalone)"),
           f"retry={runner.get('retries','standalone')}, normal_mode="+
              str(opts.get("normal_mode","Riemann")),
           f"level_set_reconstruction="+
             str(cfg.get('space',{}).get('level_set',[{}])[0].get('reconstruction',{}).get('type','unspecified')),
           f"failure_call_chain={stage_names}",
           f"target_cells={errors}",
           "Cells are reported in (i,j) order. Each material Q is extensive [mass,momx,momy,energy].",
           "A, phi_nodes and geometric normals are ALWAYS reconstructed from the actual level-set zero contour.",
           "Important: an attempted full t^(n+1) state is unavailable if the failure happened before it was computed.",
           "No numerical arrays were changed by this diagnostic."]
    if not final_available:
        lines.append("t^(n+1) COMPLETE STATE NOT AVAILABLE: exception occurred before full RK2 update finished. "
                     "Available raw candidates/RK1 states are listed without inventing missing data.")
    for center_j,center_i,reason in errors:
        lines.extend(["-"*112,f"PRIMARY TARGET (i={center_i},j={center_j}); reason={reason}"])
        for label,p,g,q0,q1,star_name in stages:
            lines.append("="*90+"  "+label)
            ext={}
            for key in ("rphi1","rphi2"):
                if _fit_shape(state.get(key),shape):
                    ext[key]=state[key]
            # State-specific face flux arrays (the face index convention is
            # Fx[:,j,i] at left, Fx[:,j,i+1] at right, similarly Fy).
            for jj in range(max(0,center_j-radius), min(shape[0],center_j+radius+1)):
                for ii in range(max(0,center_i-radius), min(shape[1],center_i+radius+1)):
                    _snap_line(lines,label,p,g,q0,q1,jj,ii,cfg["equations"]["materials"],
                               extra=ext,baseline=((Q0,Q1),oldgeom) if label!="t^n ACCEPTED (unchanged)" else None,
                               x_faces=x_faces,y_faces=y_faces)
                    fx=state.get("Fx1" if label=="t^n ACCEPTED (unchanged)" else "Fx2")
                    fy=state.get("Fy1" if label=="t^n ACCEPTED (unchanged)" else "Fy2")
                    if isinstance(fx,np.ndarray) and fx.shape[1:3]==(shape[0],shape[1]+1):
                        lines.append("  face_flux_Fx[:,left,right,:]="+_formatted(fx[:,jj,ii:ii+2]))
                    if isinstance(fy,np.ndarray) and fy.shape[1:3]==(shape[0]+1,shape[1]):
                        lines.append("  face_flux_Fy[:,bottom,top,:]="+_formatted(fy[:,jj:jj+2,ii]))
            _segment_detail(lines,state.get(star_name),center_j,center_i,star_name)
        if len(stages)==1:
            lines.append("Only t^n is available: failure preceded completion of RK1 states/geometry.")
    lines.append("="*112)
    lines.append("FULL ORIGINAL PYTHON TRACEBACK (diagnostics generated on failed attempt):")
    lines.extend(line.rstrip("\n") for line in traceback.format_exception(type(exc),exc,tb))
    lines.extend(["="*112,""])
    return "\n".join(lines)
