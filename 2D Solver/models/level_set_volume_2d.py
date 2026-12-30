"""Volume level-set transport with configurable interface-motion direction.

multiphase.volume_solver.normal_mode = 'Riemann' (default) or 'Interface'.
Optional interface_riemann_method='SingleInterfaceNormal' instead performs
one geometric-normal Riemann solve and always uses geometric-normal motion.
Riemann mode extends the complete Cartesian Riemann velocity (u*,v*).
Interface mode extends its projection onto each geometric interface normal.
The same selected normal is used for the additional rotated Riemann star solve.
The level set determines geometry and area through its reconstructed zero set;
polygon geometry always uses the geometric normal, not a velocity direction.
"""

import numpy as np

from models.interface_reconstruction import (
    FACE_RIGHT, FACE_TOP, reconstruct_interface_2d,
)
from models.parallel_numba import numba_enabled_for_size
from models.level_set_solution import (
    _read_level_set_settings, _upwind_derivative_line,
    has_interface, reinitialize_level_set_2d,
    update_material_id_from_phi,
)


def volume_interface_riemann_method(cfg):
    """Choose the interface Riemann/flux algorithm independently of old normal_mode.

    Directional (legacy): solve Cartesian X/Y and an auxiliary selected-normal
    Riemann problem. The existing optional normal-star fallback is unchanged.

    SingleInterfaceNormal: ALWAYS solve exactly one rotated Riemann problem
    along the geometric unit normal reconstructed from the level set. Its
    scalar pressure and normal speed supply all four moving-interface flux
    components and level-set motion, regardless of the legacy normal_mode.
    """
    opts = (cfg or {}).get("multiphase", {}).get("volume_solver", {})
    raw = str(opts.get("interface_riemann_method", "Directional"))
    key = raw.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if key in ("directional", "cartesian", "legacy"):
        return "Directional"
    if key in ("singleinterfacenormal", "singlegeometricnormal"):
        return "SingleInterfaceNormal"
    raise ValueError(
        "multiphase.volume_solver.interface_riemann_method must be "
        f"'Directional' or 'SingleInterfaceNormal' (received {raw!r}).")


def volume_effective_normal_mode(cfg):
    """New single-interface-normal algorithm ALWAYS transports phi along n_phi."""
    selected = volume_normal_mode(cfg)  # still validate the legacy option
    if volume_interface_riemann_method(cfg) == "SingleInterfaceNormal":
        return "Interface"
    return selected


def volume_normal_mode(cfg):
    """One authoritative option for both Volume and Volume level-set stages.

    The default preserves the original velocity-based Riemann normal.
    The geometric 'Interface' option uses the segment normal only for the
    rotated star and the normal component of interface *motion*; the actual
    cut-cell area remains the geometry reconstructed from phi.
    """
    opts = (cfg or {}).get("multiphase", {}).get("volume_solver", {})
    raw = str(opts.get("normal_mode", "Riemann"))
    key = raw.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if key in ("riemann", "riemannnormal", "velocity", "velocitynormal"):
        return "Riemann"
    if key in ("interface", "interfacenormal", "geometric", "geometricnormal"):
        return "Interface"
    raise ValueError(
        "multiphase.volume_solver.normal_mode must be 'Riemann' or 'Interface' "
        f"(received {raw!r}).")


DEFAULT_VOLUME_LEVEL_SET = {
    "core_cells": 5,
    "transition_cells": 20,
    "node_band_radius": 5,
}


def _read_volume_settings(cfg):
    """Cell-width controls; core/transition widths use the Riemann direction."""
    settings = dict(DEFAULT_VOLUME_LEVEL_SET)
    settings.update(cfg.get("multiphase", {}).get("volume_level_set", {}))
    for name in DEFAULT_VOLUME_LEVEL_SET:
        raw = settings[name]
        if isinstance(raw, (bool, np.bool_)) or int(raw) != raw:
            raise ValueError(f"volume_level_set.{name} must be an integer.")
        settings[name] = int(raw)
        if settings[name] < 0:
            raise ValueError(f"volume_level_set.{name} must be nonnegative.")
    if settings["core_cells"] + settings["transition_cells"] < 1:
        raise ValueError("Volume level-set band must include at least one cell.")
    return settings


def _volume_level_set_scheme(cfg):
    """Spatial derivative of the Volume level set; preserve legacy selection.

    This reads the *existing* space.level_set[0].reconstruction.type field.
    Only the Volume level-set RHS is affected, not reinitialization,
    Extrapolation mode, the Riemann state/normal, or Euler fluxes.
    """
    items = cfg.get("space", {}).get("level_set", [])
    reconstruction = items[0].get("reconstruction", {}) if items else {}
    raw = str(reconstruction.get("type", "ThirdOrderUpwindFD"))
    key = raw.strip().lower().replace("_", "").replace("-", "")
    if key in ("firstorderupwind", "firstorderupwindfd", "upwind1", "firstorder"):
        return "upwind1"
    if key in ("secondordereno", "secondorderenofd", "eno2"):
        return "eno2"
    if key in ("thirdorderupwindfd", "thirdorderupwind", "upwind3"):
        return "upwind3"
    raise ValueError(
        "Volume level-set reconstruction.type must be 'FirstOrderUpwind', "
        "'SecondOrderENO' (alias 'ENO2'), or 'ThirdOrderUpwindFD'. "
        f"Received {raw!r}.")


def _upwind1_derivative_line(values, coords, speeds):
    """First-order Godunov/upwind derivative on cell-center coordinates.

    Uses the immediate upwind pair; on a nonuniform mesh, differences use
    the adjacent *center-to-center* distance.  At domain inflow boundaries,
    retain the solver's existing zero-slope/no-ghost-data convention.

    Like the ENO2/upwind3 implementations, this derivative does not modify
    the velocity extension, level-set reinitialization, or SSP-RK stages.
    """
    values = np.asarray(values, dtype=float)
    coords = np.asarray(coords, dtype=float)
    speeds = np.asarray(speeds, dtype=float)
    if values.ndim != 1 or coords.shape != values.shape or speeds.shape != values.shape:
        raise ValueError("Upwind1 derivative: values, coords and speeds must have identical 1D shapes.")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(coords)) or not np.all(np.isfinite(speeds)):
        raise ValueError("Upwind1 derivative: inputs must be finite.")
    if len(coords) > 1 and np.any(np.diff(coords) <= 0):
        raise ValueError("Upwind1 derivative: coordinates must be strictly increasing.")
    n = len(values)
    derivative = np.zeros(n, dtype=float)
    for i in range(n):
        if speeds[i] >= 0.0:
            if i > 0:
                derivative[i] = (values[i] - values[i-1]) / (coords[i] - coords[i-1])
        elif i < n-1:
            derivative[i] = (values[i+1] - values[i]) / (coords[i+1] - coords[i])
    return derivative


def _eno2_second_divided_difference(values, coords, a, b, c):
    """The second divided difference on an ordered three-point stencil."""
    d_ab = (values[b] - values[a]) / (coords[b] - coords[a])
    d_bc = (values[c] - values[b]) / (coords[c] - coords[b])
    return (d_bc - d_ab) / (coords[c] - coords[a])


def _eno2_derivative_line(values, coords, speeds):
    """Actual 2nd-order ENO derivative, including nonuniform coordinates.

    Build the *upwind* two-point stencil first, then extend it on the
    smoother of the two available sides using |second divided difference|.
    The resulting three-point quadratic is differentiated at the cell center.
    A one-sided/no-inflow fallback is used only at unavailable boundaries.
    """
    values = np.asarray(values, dtype=float)
    coords = np.asarray(coords, dtype=float)
    speeds = np.asarray(speeds, dtype=float)
    if values.ndim != 1 or coords.shape != values.shape or speeds.shape != values.shape:
        raise ValueError("ENO2 derivative: values, coords and speeds must have identical 1D shapes.")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(coords)) or not np.all(np.isfinite(speeds)):
        raise ValueError("ENO2 derivative: inputs must be finite.")
    if len(coords) > 1 and np.any(np.diff(coords) <= 0):
        raise ValueError("ENO2 derivative: coordinates must be strictly increasing.")
    n = len(values)
    derivative = np.zeros(n, dtype=float)
    for i in range(n):
        if speeds[i] >= 0.0:
            if i == 0:
                # No inflow data to the left: retain the previous zero-slope BC.
                continue
            if n < 3:
                derivative[i] = (values[i] - values[i - 1]) / (coords[i] - coords[i - 1])
                continue
            # Basic upwind points are (i-1,i). Add i-2 OR i+1.
            if i == n - 1:
                a, b, c = i - 2, i - 1, i
            elif i == 1:
                a, b, c = i - 1, i, i + 1
            else:
                left = _eno2_second_divided_difference(values, coords, i - 2, i - 1, i)
                center = _eno2_second_divided_difference(values, coords, i - 1, i, i + 1)
                a, b, c = (i - 2, i - 1, i) if abs(left) <= abs(center) else (i - 1, i, i + 1)
        else:
            if i == n - 1:
                # No inflow data to the right.
                continue
            if n < 3:
                derivative[i] = (values[i + 1] - values[i]) / (coords[i + 1] - coords[i])
                continue
            # Basic upwind points are (i,i+1). Add i-1 OR i+2.
            if i == 0:
                a, b, c = i, i + 1, i + 2
            elif i == n - 2:
                a, b, c = i - 1, i, i + 1
            else:
                center = _eno2_second_divided_difference(values, coords, i - 1, i, i + 1)
                right = _eno2_second_divided_difference(values, coords, i, i + 1, i + 2)
                a, b, c = (i - 1, i, i + 1) if abs(center) <= abs(right) else (i, i + 1, i + 2)
        d_ab = (values[b] - values[a]) / (coords[b] - coords[a])
        d2 = _eno2_second_divided_difference(values, coords, a, b, c)
        derivative[i] = d_ab + d2 * (2.0 * coords[i] - coords[a] - coords[b])
    return derivative


def _faces_from_cell_mesh(cells, widths):
    """Recover contiguous mesh faces from existing 2D cell centers and widths."""
    cells = np.asarray(cells, dtype=float)
    widths = np.asarray(widths, dtype=float)
    if cells.ndim != 1 or widths.shape != cells.shape or not cells.size:
        raise ValueError("Invalid 1D cell mesh for Volume level-set transport.")
    if not np.all(np.isfinite(cells)) or not np.all(np.isfinite(widths)) or np.any(widths <= 0):
        raise ValueError("Volume level-set mesh must be finite with positive widths.")
    faces = np.r_[cells[0] - 0.5 * widths[0], cells + 0.5 * widths]
    left_faces = cells - 0.5 * widths
    if not np.allclose(left_faces, faces[:-1], rtol=1.0e-10, atol=1.0e-13):
        raise ValueError("Volume level-set mesh cell centers and widths do not agree.")
    return faces


def interface_velocity_segments(phi, geometry, x_faces, y_faces):
    """Return internal segments AND interface-on-grid-face segments (N,9).

    Columns: i, j, x1, y1, x2, y2, n_x, n_y, length.
    Every interface-on-face segment is returned ONCE, not once per neighbor.
    The supplied Riemann provider must return a pair for every returned row.
    """
    phi = np.asarray(phi, dtype=float)
    segments = [row.copy() for row in geometry["segments"]]
    face_length = geometry["face_interface_length"]
    ny, nx = phi.shape
    tolerance = 1.0e-11 * max(np.max(np.diff(x_faces)), np.max(np.diff(y_faces)))

    # Face-aligned interfaces are not internal cut-cell segments.  For example,
    # a vertical interface at x_faces[i] produces no rows in geometry['segments'].
    for j in range(ny):
        for i in range(nx - 1):
            length = float(face_length[j, i, FACE_RIGHT])
            if length <= tolerance:
                continue
            difference = phi[j, i] - phi[j, i + 1]
            if abs(difference) <= 1.0e-14:
                raise ValueError("Cannot orient interface on vertical grid face.")
            nx_gamma = float(np.sign(difference))
            segments.append(np.array([
                i, j, x_faces[i + 1], y_faces[j],
                x_faces[i + 1], y_faces[j + 1], nx_gamma, 0.0, length,
            ], dtype=float))

    for j in range(ny - 1):
        for i in range(nx):
            length = float(face_length[j, i, FACE_TOP])
            if length <= tolerance:
                continue
            difference = phi[j, i] - phi[j + 1, i]
            if abs(difference) <= 1.0e-14:
                raise ValueError("Cannot orient interface on horizontal grid face.")
            ny_gamma = float(np.sign(difference))
            segments.append(np.array([
                i, j, x_faces[i], y_faces[j + 1],
                x_faces[i + 1], y_faces[j + 1], 0.0, ny_gamma, length,
            ], dtype=float))

    return np.asarray(segments, dtype=float).reshape((-1, 9))


def _riemann_normals_for_level_set(segments, stars):
    """Always obtain the oriented direction from (u*,v*), never grad(phi)."""
    normals = np.asarray(segments[:, 6:8], dtype=float).copy()
    speed = np.hypot(stars[:, 0], stars[:, 1])
    moving = speed > 1.0e-12
    normals[moving] = stars[moving] / speed[moving, None]
    backwards = np.sum(normals*segments[:, 6:8], axis=1) < 0.0
    normals[backwards] *= -1.0
    return normals


def extend_normal_speed_2d(phi, x, y, dx, dy, segments, star_velocities,
                           core_cells=5, transition_cells=20,
                           parallel_cfg=None, interface_normals=None):
    """Extend selected normal speed and direction to nearby cells.

    With Riemann mode, S*n == (u*,v*). With Interface mode, S*n equals
    ((u*,v*) dot n_phi)*n_phi. Both use the same nearest-segment selection
    and the same normal-dependent extension band in Python and Numba.
    """
    phi = np.asarray(phi, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dx = np.asarray(dx, dtype=float)
    dy = np.asarray(dy, dtype=float)
    segments = np.asarray(segments, dtype=float)
    stars = np.asarray(star_velocities, dtype=float)
    if phi.shape != (len(y),len(x)) or segments.ndim != 2 or segments.shape[1] != 9:
        raise ValueError("extend_normal_speed_2d: invalid phi or segment shape.")
    if stars.shape != (len(segments),2) or not np.all(np.isfinite(stars)):
        raise ValueError("Riemann provider must return a finite (N_segments,2) velocity array.")
    if not np.all(np.isfinite(segments)):
        raise ValueError("Interface segments contain non-finite values.")
    if np.any(np.linalg.norm(segments[:,6:8],axis=1)<1.0e-10):
        raise ValueError("An interface segment has an invalid geometric normal.")
    if dx.shape != x.shape or dy.shape != y.shape or np.any(dx<=0) or np.any(dy<=0):
        raise ValueError("Volume level-set extension mesh arrays are inconsistent.")
    core_cells = int(core_cells)
    transition_cells = int(transition_cells)
    if core_cells<0 or transition_cells<0 or core_cells+transition_cells<1:
        raise ValueError("Invalid Volume level-set extension band.")

    # Normal is computed ONCE by the Volume Riemann solve at each RK stage.
    # Standalone level-set tests use the identical velocity-based expression.
    mode = volume_effective_normal_mode(parallel_cfg)
    calculated = (_riemann_normals_for_level_set(segments, stars)
                  if mode == "Riemann" else segments[:, 6:8])
    if interface_normals is None:
        normals = calculated.copy()
    else:
        normals = np.asarray(interface_normals, dtype=float)
        if normals.shape != (len(segments), 2) or not np.all(np.isfinite(normals)):
            raise ValueError("interface_normals must be a finite (N_segments,2) array.")
        if np.any(abs(np.linalg.norm(normals, axis=1)-1.0) > 1.0e-9):
            raise ValueError("Selected interface normals must be unit vectors.")
        if not np.allclose(normals, calculated, rtol=1.0e-12, atol=1.0e-12):
            raise ValueError(
                f"Level-set and Volume {mode} normals differ; check the single normal_mode setting.")

    ny,nx=phi.shape
    nx_field=np.zeros_like(phi)
    ny_field=np.zeros_like(phi)
    if numba_enabled_for_size(parallel_cfg,nx*ny):
        from models.numba_volume_kernels import volume_speed_extension_kernel
        S_ext,weight,nearest=volume_speed_extension_kernel(
            x,y,dx,dy,segments,stars,normals,core_cells,transition_cells)
        mask=nearest>=0
        nx_field[mask]=normals[nearest[mask],0]
        ny_field[mask]=normals[nearest[mask],1]
        return S_ext,weight,nearest,nx_field,ny_field

    nearest=np.full((ny,nx),-1,dtype=int)
    distance2=np.full((ny,nx),np.inf)
    local_h=np.maximum(dy[:,None],dx[None,:]).copy()
    band=core_cells+transition_cells
    radius=band*max(float(np.max(dx)),float(np.max(dy)))
    for k,seg in enumerate(segments):
        x1,y1,x2,y2=seg[2:6]
        i0=np.searchsorted(x,min(x1,x2)-radius,side="left")
        i1=np.searchsorted(x,max(x1,x2)+radius,side="right")
        j0=np.searchsorted(y,min(y1,y2)-radius,side="left")
        j1=np.searchsorted(y,max(y1,y2)+radius,side="right")
        if i0==i1 or j0==j1:
            continue
        XX,YY=np.meshgrid(x[i0:i1],y[j0:j1])
        tx,ty=x2-x1,y2-y1
        length2=tx*tx+ty*ty
        if length2<=0.0:
            raise ValueError("Zero-length interface segment encountered.")
        t=np.clip(((XX-x1)*tx+(YY-y1)*ty)/length2,0.0,1.0)
        dist2=(XX-x1-t*tx)**2+(YY-y1-t*ty)**2
        h=1.0/np.hypot(normals[k,0]/dx[None,i0:i1],
                        normals[k,1]/dy[j0:j1,None])
        within=dist2<=(band*h)**2
        closer=within & (dist2<distance2[j0:j1,i0:i1]-1.0e-12*h*h)
        distance2[j0:j1,i0:i1][closer]=dist2[closer]
        local_h[j0:j1,i0:i1][closer]=h[closer]
        nearest[j0:j1,i0:i1][closer]=k

    speed=np.zeros_like(phi)
    weight=np.zeros_like(phi)
    mask=nearest>=0
    if np.any(mask):
        signed_speed=np.sum(normals*stars,axis=1)
        speed[mask]=signed_speed[nearest[mask]]
        nx_field[mask]=normals[nearest[mask],0]
        ny_field[mask]=normals[nearest[mask],1]
        d_units=np.sqrt(distance2[mask])/local_h[mask]
        if transition_cells==0:
            weight[mask]=(d_units<=core_cells).astype(float)
        else:
            weight[mask]=np.clip((band-d_units)/transition_cells,0.0,1.0)
    return speed,weight,nearest,nx_field,ny_field


def compute_level_set_rhs_volume_2d(U, phi, x_cells, y_cells, dx, dy,
                                    star_velocity_provider, cfg, stage=1,
                                    return_fields=False, interface_segments=None,
                                    interface_normals=None):
    """Advect level set along the configured Riemann or interface direction.

    The provider returns raw Cartesian Riemann velocities. The selected
    normal is shared with the rotated star solve, so in Interface mode the
    geometric-normal projection drives phi and its reconstructed area.
    """
    U = np.asarray(U, dtype=float)
    phi = np.asarray(phi, dtype=float)
    x = np.asarray(x_cells, dtype=float)
    y = np.asarray(y_cells, dtype=float)
    if U.shape != phi.shape + (4,) or x.shape != (phi.shape[1],) or y.shape != (phi.shape[0],):
        raise ValueError("Volume RHS expects U(ny,nx,4) and matching phi/mesh.")
    rho = U[..., 0]
    if np.any(rho <= 0) or not np.all(np.isfinite(U)) or not np.all(np.isfinite(phi)):
        raise ValueError("Volume RHS requires finite states and positive density.")
    if not callable(star_velocity_provider):
        raise ValueError("Volume level-set RHS requires a Riemann velocity provider.")
    settings = _read_volume_settings(cfg)
    derivative_scheme = _volume_level_set_scheme(cfg)
    if interface_segments is None:
        # Existing stand-alone Part-2 behavior; unchanged for other callers.
        x_faces = _faces_from_cell_mesh(x, dx)
        y_faces = _faces_from_cell_mesh(y, dy)
        geometry = reconstruct_interface_2d(
            phi, x_faces, y_faces, node_band_radius=settings["node_band_radius"])
        segments = interface_velocity_segments(phi, geometry, x_faces, y_faces)
    else:
        # Use exactly the Volume RK stage's segments and Riemann velocities.
        # No second geometric reconstruction from rounded cell widths.
        segments = np.asarray(interface_segments, dtype=float)
        if segments.ndim != 2 or segments.shape[1] != 9 or not np.all(np.isfinite(segments)):
            raise ValueError("interface_segments must be a finite (N,9) array.")
    if len(segments) == 0 and has_interface(phi):
        raise RuntimeError("Interface present but no reconstructable segments found.")

    normal_speed = np.zeros_like(phi)
    weight = np.zeros_like(phi)
    nearest = np.full(phi.shape, -1, dtype=int)
    u_phi = U[..., 1] / rho
    v_phi = U[..., 2] / rho
    if len(segments) != 0:
        stars = star_velocity_provider(phi, segments, stage)
        normal_speed, weight, nearest, n_x, n_y = extend_normal_speed_2d(
            phi, x, y, dx, dy, segments, stars,
            core_cells=settings["core_cells"],
            transition_cells=settings["transition_cells"],
            parallel_cfg=cfg, interface_normals=interface_normals)
        # n_x/n_y are the selected normals. In Riemann mode S*n reproduces
        # (u*,v*); in Interface mode S*n is its geometric-normal projection.
        u_phi = weight * (normal_speed * n_x) + (1.0 - weight) * u_phi
        v_phi = weight * (normal_speed * n_y) + (1.0 - weight) * v_phi

    if numba_enabled_for_size(cfg, phi.size):
        from models.numba_volume_kernels import volume_levelset_rhs_kernel
        rhs = volume_levelset_rhs_kernel(
            phi, x, y, u_phi, v_phi,
            use_eno2=(derivative_scheme == "eno2"),
            use_first_order=(derivative_scheme == "upwind1"))
        if not np.all(np.isfinite(rhs)):
            raise FloatingPointError("Nonfinite Volume level-set RHS.")
        if return_fields:
            return rhs, {
                "segments": segments, "normal_speed": normal_speed,
                "weight": weight, "nearest_segment": nearest,
                "u_phi": u_phi, "v_phi": v_phi,
            }
        return rhs

    phi_x = np.empty_like(phi)
    phi_y = np.empty_like(phi)
    derivative_line = {
        "upwind1": _upwind1_derivative_line,
        "eno2": _eno2_derivative_line,
        "upwind3": _upwind_derivative_line,
    }[derivative_scheme]
    for j in range(len(y)):
        phi_x[j] = derivative_line(phi[j], x, u_phi[j])
    for i in range(len(x)):
        phi_y[:, i] = derivative_line(phi[:, i], y, v_phi[:, i])
    rhs = -(u_phi * phi_x + v_phi * phi_y)
    if not np.all(np.isfinite(rhs)):
        raise FloatingPointError("Nonfinite Volume level-set RHS.")
    if return_fields:
        return rhs, {
            "segments": segments, "normal_speed": normal_speed,
            "weight": weight, "nearest_segment": nearest,
            "u_phi": u_phi, "v_phi": v_phi,
        }
    return rhs


def advance_level_set_volume_2d(U, U_stage, phi, material_id,
                                x_cells, y_cells, dx, dy,
                                delta_t, step, cfg, star_velocity_provider):
    """Stage-consistent SSP-RK2 Volume level-set update (Part 2 only)."""
    if delta_t < 0 or not np.isfinite(delta_t):
        raise ValueError("Volume level-set time step must be nonnegative and finite.")
    background, level_id, reinit_cfg = _read_level_set_settings(cfg)
    phi = np.asarray(phi, dtype=float)
    material_id = np.asarray(material_id, dtype=int)
    if material_id.shape != phi.shape:
        raise ValueError("Material-ID and level-set shapes do not agree.")
    if not has_interface(phi):
        return phi.copy(), material_id.copy(), False

    r1 = compute_level_set_rhs_volume_2d(
        U, phi, x_cells, y_cells, dx, dy, star_velocity_provider, cfg, stage=1)
    phi_stage = phi + delta_t * r1
    r2 = compute_level_set_rhs_volume_2d(
        U_stage, phi_stage, x_cells, y_cells, dx, dy,
        star_velocity_provider, cfg, stage=2)
    phi_new = 0.5 * phi + 0.5 * (phi_stage + delta_t * r2)
    ids_new = update_material_id_from_phi(phi_new, material_id, background, level_id)

    reinitialized = False
    frequency = int(reinit_cfg.get("frequency", 0))
    if frequency > 0 and step > 0 and step % frequency == 0 and has_interface(phi_new):
        phi_new = reinitialize_level_set_2d(
            x_cells, y_cells, dx, dy, phi_new, reinit_cfg,
            cfg.get("parallel", {}))
        ids_new = update_material_id_from_phi(phi_new, ids_new, background, level_id)
        reinitialized = True
    return phi_new, ids_new, reinitialized
