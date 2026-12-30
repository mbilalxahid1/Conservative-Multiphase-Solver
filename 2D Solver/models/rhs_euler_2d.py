"""Finite-volume RHS for 2D Euler with sharp two-material FIVER-style face treatment."""

import numpy as np

from models.bc_apply_2d import apply_bc_2d
from models.reconstruction_constant import (
    reconstruct_constant_x, reconstruct_constant_y, reconstruct_linear_x, reconstruct_linear_y)
from models.flux_rusanov import same_material_flux, bimaterial_interface_fluxes
from models.parallel_numba import numba_enabled_for_size, pack_nasg_materials


def _reconstruction_type(numerics_cfg):
    """Return a normalized reconstruction name from the case-file entry."""
    if numerics_cfg is None:
        return "constant"
    if isinstance(numerics_cfg, str):
        return numerics_cfg.strip().lower()
    if isinstance(numerics_cfg, dict):
        value = numerics_cfg.get("type", numerics_cfg.get("reconstruction", "Constant"))
        return str(value).strip().lower()
    raise ValueError("rhs_euler_2d: reconstruction configuration must be a string or dictionary.")


def rhs_euler_2d(
        U, x_faces, y_faces, dx, dy, materials, material_id,
        numerics_cfg, bc_cfg, interface_callback=None,
        flux_mismatch_x=None, flux_mismatch_y=None,
        face_flux_x_output=None, face_flux_y_output=None):
    """Compute the unsplit 2D finite-volume Euler residual.

    The normal flux at every x- and y-face is computed separately. At a
    bi-material face, the two adjacent cells receive the two one-sided FIVER
    fluxes produced by the exact two-material Riemann problem.

    ``flux_mismatch_x`` and ``flux_mismatch_y`` store the *extensive* FIVER
    mismatch, i.e. (minus-side flux - plus-side flux) times the face length.
    This matches the convention used by the original 1D Python code and M2C.
    """
    U = np.asarray(U, dtype=float)
    mat = np.asarray(material_id, dtype=int)
    x_faces = np.asarray(x_faces, dtype=float)
    y_faces = np.asarray(y_faces, dtype=float)
    dx = np.asarray(dx, dtype=float)
    dy = np.asarray(dy, dtype=float)

    if U.ndim != 3 or U.shape[2] != 4 or mat.shape != U.shape[:2]:
        raise ValueError("rhs_euler_2d: U must be (ny,nx,4), material_id (ny,nx).")

    ny, nx, _ = U.shape
    if x_faces.shape != (nx + 1,) or y_faces.shape != (ny + 1,):
        raise ValueError("rhs_euler_2d: x_faces/y_faces have inconsistent shapes.")
    if dx.shape != (nx,) or dy.shape != (ny,):
        raise ValueError("rhs_euler_2d: dx/dy have inconsistent shapes.")
    if np.any(dx <= 0.0) or np.any(dy <= 0.0):
        raise ValueError("rhs_euler_2d: all cell widths must be positive.")

    reconstruction = _reconstruction_type(numerics_cfg)
    if reconstruction not in ("constant", "linear"):
        raise ValueError("rhs_euler_2d: reconstruction must be Constant or Linear.")
    flux_method = bc_cfg.get("space", {}).get("navier_stokes", {}).get("flux", "Rusanov")
    flux_code = 1 if str(flux_method).strip().lower() == "roe" else 0

    Ug, mg = apply_bc_2d(U, mat, bc_cfg, materials)

    # Physical-boundary states below are replaced with the original ghost pair.
    if reconstruction == "linear":
        UL, UR = reconstruct_linear_x(U, dx, materials, mat, numerics_cfg)
        UB, UT = reconstruct_linear_y(U, dy, materials, mat, numerics_cfg)
    else:
        UL, UR = reconstruct_constant_x(U)
        UB, UT = reconstruct_constant_y(U)

    UL[:, 0, :] = Ug[1:-1, 0, :]
    UR[:, 0, :] = U[:, 0, :]
    UL[:, nx, :] = U[:, -1, :]
    UR[:, nx, :] = Ug[1:-1, -1, :]

    UB[0, :, :] = Ug[0, 1:-1, :]
    UT[0, :, :] = U[0, :, :]
    UB[ny, :, :] = U[-1, :, :]
    UT[ny, :, :] = Ug[-1, 1:-1, :]

    # Material IDs on the two sides of all grid-normal faces.
    matL = np.empty((ny, nx + 1), dtype=int)
    matR = np.empty_like(matL)
    matL[:, 1:nx] = mat[:, :-1]
    matR[:, 1:nx] = mat[:, 1:]
    matL[:, 0] = mg[1:-1, 0]
    matR[:, 0] = mat[:, 0]
    matL[:, nx] = mat[:, -1]
    matR[:, nx] = mg[1:-1, -1]

    matB = np.empty((ny + 1, nx), dtype=int)
    matT = np.empty_like(matB)
    matB[1:ny, :] = mat[:-1, :]
    matT[1:ny, :] = mat[1:, :]
    matB[0, :] = mg[0, 1:-1]
    matT[0, :] = mat[0, :]
    matB[ny, :] = mat[-1, :]
    matT[ny, :] = mg[-1, 1:-1]

    # Fast path: the face Riemann/flux loops and cell divergence are compiled
    # with Numba and distributed over CPU threads.  Interface callback logging
    # remains on the readable Python path because Python callbacks cannot be
    # invoked safely from nopython parallel kernels.
    parallel_cfg = bc_cfg.get("parallel", {}) if isinstance(bc_cfg, dict) else {}
    use_numba = (
        interface_callback is None
        and numba_enabled_for_size(parallel_cfg, nx * ny)
    )
    if use_numba:
        from models.numba_kernels import rhs_flux_kernel

        gamma, p_c, b, q, _cv, valid = pack_nasg_materials(materials)
        for face_ids in (matL, matR, matB, matT):
            if (
                np.any(face_ids < 0)
                or np.any(face_ids >= valid.size)
                or np.any(valid[face_ids] == 0)
            ):
                raise ValueError(
                    "rhs_euler_2d: a face references an undefined material ID.")

        rhs, Fx, Fy, mismatch_x_numba, mismatch_y_numba = rhs_flux_kernel(
            UL, UR, UB, UT,
            matL, matR, matB, matT,
            dx, dy, gamma, p_c, b, q, flux_code)

        if not np.all(np.isfinite(rhs)):
            raise FloatingPointError(
                "rhs_euler_2d: non-finite residual from Numba flux kernel. "
                "Check density/EOS/Riemann states.")

        if flux_mismatch_x is not None:
            flux_mismatch_x = np.asarray(flux_mismatch_x, dtype=float)
            if flux_mismatch_x.shape != mismatch_x_numba.shape:
                raise ValueError("rhs_euler_2d: flux_mismatch_x shape mismatch.")
            flux_mismatch_x[:] = mismatch_x_numba

        if flux_mismatch_y is not None:
            flux_mismatch_y = np.asarray(flux_mismatch_y, dtype=float)
            if flux_mismatch_y.shape != mismatch_y_numba.shape:
                raise ValueError("rhs_euler_2d: flux_mismatch_y shape mismatch.")
            flux_mismatch_y[:] = mismatch_y_numba

        if face_flux_x_output is not None:
            a = np.asarray(face_flux_x_output)
            if a.shape != Fx.shape:
                raise ValueError("rhs_euler_2d: face_flux_x_output shape mismatch.")
            a[:] = Fx

        if face_flux_y_output is not None:
            a = np.asarray(face_flux_y_output)
            if a.shape != Fy.shape:
                raise ValueError("rhs_euler_2d: face_flux_y_output shape mismatch.")
            a[:] = Fy

        return rhs

    # Fx/Fy are diagnostic single-face representations. The actual residual
    # uses separate one-sided arrays at a bi-material face.
    Fx = np.zeros((ny, nx + 1, 4), dtype=float)
    Fy = np.zeros((ny + 1, nx, 4), dtype=float)
    Fx_left_cell = np.zeros_like(Fx)
    Fx_right_cell = np.zeros_like(Fx)
    Fy_bottom_cell = np.zeros_like(Fy)
    Fy_top_cell = np.zeros_like(Fy)

    if flux_mismatch_x is not None:
        flux_mismatch_x = np.asarray(flux_mismatch_x, dtype=float)
        if flux_mismatch_x.shape != Fx.shape:
            raise ValueError("rhs_euler_2d: flux_mismatch_x shape mismatch.")
        flux_mismatch_x.fill(0.0)

    if flux_mismatch_y is not None:
        flux_mismatch_y = np.asarray(flux_mismatch_y, dtype=float)
        if flux_mismatch_y.shape != Fy.shape:
            raise ValueError("rhs_euler_2d: flux_mismatch_y shape mismatch.")
        flux_mismatch_y.fill(0.0)

    # ------------------------------------------------------------------
    # x-normal faces
    # ------------------------------------------------------------------
    for j in range(ny):
        for i in range(nx + 1):
            ml = int(matL[j, i])
            mr = int(matR[j, i])
            eosL = materials[ml]
            eosR = materials[mr]

            if ml == mr:
                f = same_material_flux(UL[j, i], UR[j, i], eosL, "x", flux_method)
                Fx[j, i] = f
                Fx_left_cell[j, i] = f
                Fx_right_cell[j, i] = f
                continue

            Fl, Fr, unstar, pstar, Usl, Usr = bimaterial_interface_fluxes(
                UL[j, i], UR[j, i], eosL, eosR, "x", return_star_data=True, flux_method=flux_method)

            Fx[j, i] = 0.5 * (Fl + Fr)
            Fx_left_cell[j, i] = Fl
            Fx_right_cell[j, i] = Fr

            if flux_mismatch_x is not None:
                # M2C/1D convention: minus-side flux - plus-side flux,
                # multiplied by the x-face length (dy in 2D).
                flux_mismatch_x[j, i] = (Fl - Fr) * dy[j]

            if interface_callback is not None:
                interface_callback({
                    "direction": "x",
                    "j": j,
                    "face": i,
                    "x_face": float(x_faces[i]),
                    "y_cell": float(0.5 * (y_faces[j] + y_faces[j + 1])),
                    "id_minus": ml,
                    "id_plus": mr,
                    "U_minus": UL[j, i].copy(),
                    "U_plus": UR[j, i].copy(),
                    "F_minus": Fl.copy(),
                    "F_plus": Fr.copy(),
                    "normal_star_velocity": float(unstar),
                    "star_pressure": float(pstar),
                    "Ustar_minus": Usl.copy(),
                    "Ustar_plus": Usr.copy(),
                })

    # ------------------------------------------------------------------
    # y-normal faces
    # ------------------------------------------------------------------
    for j in range(ny + 1):
        for i in range(nx):
            mb = int(matB[j, i])
            mt = int(matT[j, i])
            eosB = materials[mb]
            eosT = materials[mt]

            if mb == mt:
                f = same_material_flux(UB[j, i], UT[j, i], eosB, "y", flux_method)
                Fy[j, i] = f
                Fy_bottom_cell[j, i] = f
                Fy_top_cell[j, i] = f
                continue

            Fb, Ft, unstar, pstar, Usb, Ust = bimaterial_interface_fluxes(
                UB[j, i], UT[j, i], eosB, eosT, "y", return_star_data=True, flux_method=flux_method)

            Fy[j, i] = 0.5 * (Fb + Ft)
            Fy_bottom_cell[j, i] = Fb
            Fy_top_cell[j, i] = Ft

            if flux_mismatch_y is not None:
                # M2C/1D convention: minus-side flux - plus-side flux,
                # multiplied by the y-face length (dx in 2D).
                flux_mismatch_y[j, i] = (Fb - Ft) * dx[i]

            if interface_callback is not None:
                interface_callback({
                    "direction": "y",
                    "i": i,
                    "face": j,
                    "x_cell": float(0.5 * (x_faces[i] + x_faces[i + 1])),
                    "y_face": float(y_faces[j]),
                    "id_minus": mb,
                    "id_plus": mt,
                    "U_minus": UB[j, i].copy(),
                    "U_plus": UT[j, i].copy(),
                    "F_minus": Fb.copy(),
                    "F_plus": Ft.copy(),
                    "normal_star_velocity": float(unstar),
                    "star_pressure": float(pstar),
                    "Ustar_minus": Usb.copy(),
                    "Ustar_plus": Ust.copy(),
                })

    # Cell-average finite-volume residual. Face lengths cancel against cell
    # area on a Cartesian grid, giving the familiar directional differences.
    rhs = -(Fx_left_cell[:, 1:, :] - Fx_right_cell[:, :-1, :]) / dx[None, :, None]
    rhs -= (Fy_bottom_cell[1:, :, :] - Fy_top_cell[:-1, :, :]) / dy[:, None, None]

    if not np.all(np.isfinite(rhs)):
        raise FloatingPointError("rhs_euler_2d: non-finite residual encountered.")

    if face_flux_x_output is not None:
        a = np.asarray(face_flux_x_output)
        if a.shape != Fx.shape:
            raise ValueError("rhs_euler_2d: face_flux_x_output shape mismatch.")
        a[:] = Fx

    if face_flux_y_output is not None:
        a = np.asarray(face_flux_y_output)
        if a.shape != Fy.shape:
            raise ValueError("rhs_euler_2d: face_flux_y_output shape mismatch.")
        a[:] = Fy

    return rhs


def rhs_volume_2d(Q0, Q1, phi, geometry, x_faces, y_faces, materials, cfg):
    """2D Euler RHS for the Volume method, using authoritative extensive Q.

    The ordinary rhs_euler_2d() still handles only the original FIVER path.
    This entry point returns extensive dQ0/dt and dQ1/dt (no division by
    cell area), together with the stage's shared face and interface fluxes.
    """
    from models.bi_material_state_calculator.volume import (
        compute_segment_riemann_2d, compute_volume_face_fluxes_2d,
        compute_volume_residual_2d,
    )

    stars = compute_segment_riemann_2d(
        Q0, Q1, phi, geometry, x_faces, y_faces, materials,
        parallel_cfg=cfg)
    flux_x, flux_y = compute_volume_face_fluxes_2d(
        Q0, Q1, geometry, materials, cfg)
    rhs0, rhs1 = compute_volume_residual_2d(
        geometry, flux_x, flux_y, stars, parallel_cfg=cfg)
    return rhs0, rhs1, flux_x, flux_y, stars
