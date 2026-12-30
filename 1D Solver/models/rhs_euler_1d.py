import numpy as np
from models.bc_apply_1d import apply_bc_1d
from models.reconstruction_constant import reconstruct_constant, reconstruct_linear
from models.flux_rusanov import numerical_flux, bimaterial_interface_fluxes


def rhs_euler_1d(U, x_faces, dx, materials, material_id, numerics_cfg, bc_cfg,
        interface_callback=None, flux_mismatch=None, x_cells=None, phi=None,
        left_volumetric_var=None, right_volumetric_var=None,
        volume_interface_velocity=None, volume_interface_pressure=None,
        volume_moving_flux_output=None, volume_left_outer_flux_output=None,
        volume_right_outer_flux_output=None, volume_left_star_state_output=None,
        volume_right_star_state_output=None, volume_left_flux_output=None,
        volume_right_flux_output=None, cell_left_flux_output=None,
        cell_right_flux_output=None):
    U_a = np.asarray(U, dtype=float)
    N = U_a.shape[0]

    mat_a = np.asarray(material_id, dtype=int)
    dx_a = np.asarray(dx, dtype=float)
    x_faces_a = np.asarray(x_faces, dtype=float)

    if x_faces_a.ndim != 1 or x_faces_a.shape[0] != N + 1:
        raise ValueError("rhs_euler_1d: x_faces must have shape (N+1,).")

    if dx_a.ndim == 0:
        dx_a = np.full(N, float(dx_a))

    U_bc = np.asarray(
        apply_bc_1d(U_a, bc_cfg, materials, mat_a), dtype=float)

    if U_bc.shape == (N + 2, 3):
        U_in = U_bc[1:-1, :]
        UgL = U_bc[0, :]
        UgR = U_bc[-1, :]
    else:
        U_in = U_bc
        UgL = U_in[0, :]
        UgR = U_in[-1, :]

    # Both choices are read directly from space.navier_stokes in the case file.
    flux_method = str(numerics_cfg.get('flux', 'Rusanov'))
    reconstruction_cfg = numerics_cfg.get('reconstruction', {'type': 'Constant'})
    if isinstance(reconstruction_cfg, str):
        reconstruction_cfg = {'type': reconstruction_cfg}
    reconstruction_type = str(reconstruction_cfg.get('type', 'Constant')).lower()
    volume_method = str(bc_cfg.get('multiphase', {}).get('phase_change', '')).lower() == 'volume'

    if reconstruction_type == 'constant':
        UL, UR = reconstruct_constant(U_in)
    elif reconstruction_type == 'linear':
        UL, UR = reconstruct_linear(
            U_in, dx_a, materials, mat_a, reconstruction_cfg,
            phi=phi if volume_method else None,
            x_cells=x_cells, x_faces=x_faces_a)
    else:
        raise ValueError('rhs_euler_1d: reconstruction must be Constant or Linear.')

    UL[0, :] = UgL # ghost sates at boundary faces
    UR[0, :] = U_in[0, :]
    UL[N, :] = U_in[N - 1, :]
    UR[N, :] = UgR

    matL = np.zeros(N + 1, dtype=int) #for Material ID on faces
    matR = np.zeros(N + 1, dtype=int)

    matL[1:N] = mat_a[:-1] # Material ID on faces
    matR[1:N] = mat_a[1:]

    # boundary materials
    bc_table = bc_cfg.get('boundary_conditions', {})

    left_name = str(bc_cfg['mesh'].get('bc_x0', 'outlet'))
    right_name = str(bc_cfg['mesh'].get('bc_xmax', 'outlet'))

    left_spec = dict(bc_table.get(left_name, {}))
    right_spec = dict(bc_table.get(right_name, {}))

    if 'material_id' in left_spec:
        matL[0] = int(left_spec['material_id'])
    else:
        matL[0] = int(mat_a[0])

    matR[0] = int(mat_a[0])
    matL[N] = int(mat_a[-1])

    if 'material_id' in right_spec:
        matR[N] = int(right_spec['material_id'])
    else:
        matR[N] = int(mat_a[-1])

    if matL[0] not in materials:
        raise ValueError(f"rhs_euler_1d: invalid left boundary material ID {matL[0]}.")

    if matR[N] not in materials:
        raise ValueError(f"rhs_euler_1d: invalid right boundary material ID {matR[N]}.")

    dUdt = np.zeros_like(U_in)
    
    #diagnosis Only
    if cell_left_flux_output is not None:
        cell_left_flux_output = np.asarray(cell_left_flux_output, dtype=float)
        if cell_left_flux_output.shape != (N, 3):
            raise ValueError("rhs_euler_1d: cell_left_flux_output must have shape (N,3).")
        cell_left_flux_output.fill(0.0)

    if cell_right_flux_output is not None:
        cell_right_flux_output = np.asarray(cell_right_flux_output, dtype=float)
        if cell_right_flux_output.shape != (N, 3):
            raise ValueError("rhs_euler_1d: cell_right_flux_output must have shape (N,3).")
        cell_right_flux_output.fill(0.0)
    
    

    if flux_mismatch is not None:
        flux_mismatch = np.asarray(flux_mismatch, dtype=float)
        if flux_mismatch.shape != (N + 1, 3):
            raise ValueError("rhs_euler_1d: flux_mismatch must have shape (N+1,3).")
        # Each flux mismatch evaluation start empty
        flux_mismatch.fill(0.0)

    volume_left_flux = None
    volume_right_flux = None
    current_interface_velocity = None
    current_interface_pressure = None
    current_moving_interface_flux = None
    current_left_outer_flux = None
    current_right_outer_flux = None
    volume_outer_face_flux = None
    volume_outer_face_active = None

    if volume_method:
        if x_cells is None or phi is None:
            raise ValueError("rhs_euler_1d: x_cells and phi are required for Volume method.")
        if left_volumetric_var is None or right_volumetric_var is None:
            raise ValueError("rhs_euler_1d: volumetric state arrays are required for Volume method.")

        from models.bi_material_state_calculator.volume import (
            update_volumetric_state_var, compute_bimaterial_fluxes_1d,)

        left_state_var, right_state_var = update_volumetric_state_var(
            U_a, phi, x_cells, dx_a, left_volumetric_var, right_volumetric_var)

        (
            volume_left_flux, volume_right_flux,
            current_interface_velocity, current_interface_pressure,
            current_moving_interface_flux,
            current_left_outer_flux, current_right_outer_flux,
            current_left_star_state, current_right_star_state,
        ) = compute_bimaterial_fluxes_1d(
            left_state_var, right_state_var, U_a, phi, x_cells, dx_a,
            mat_a, materials, flux_method=flux_method)

        # For a cut cell, the physical outer faces must use the subvolume
        # state that actually touches each face. This makes the flux used by
        # the neighboring full cell identical to the F_outer used by QL/QR.
        volume_outer_face_flux = np.zeros((N + 1, 3), dtype=float)
        volume_outer_face_active = np.zeros(N + 1, dtype=bool)

        from models.level_set_solution import find_zero_crossings_1d

        interface_positions = find_zero_crossings_1d(
            np.asarray(x_cells, dtype=float), np.asarray(phi, dtype=float))
        tolerance = 1.0e-8

        for x_gamma in interface_positions:
            face_distance = np.abs(x_faces_a - x_gamma)

            # If the interface lies exactly on a mesh face, keep the normal
            # bi-material FIVER treatment at that face.
            if np.min(face_distance) <= tolerance:
                continue

            cut_i = int(np.searchsorted(
                x_faces_a, x_gamma, side="right") - 1)

            if cut_i < 0 or cut_i >= N:
                continue

            left_face = cut_i
            right_face = cut_i + 1

            if volume_outer_face_active[left_face]:
                raise ValueError(
                    "rhs_euler_1d: more than one cut cell uses the same left outer face.")
            if volume_outer_face_active[right_face]:
                raise ValueError(
                    "rhs_euler_1d: more than one cut cell uses the same right outer face.")

            volume_outer_face_flux[left_face, :] = (
                current_left_outer_flux[cut_i, :])
            volume_outer_face_flux[right_face, :] = (
                current_right_outer_flux[cut_i, :])

            volume_outer_face_active[left_face] = True
            volume_outer_face_active[right_face] = True

        if volume_interface_velocity is not None:
            volume_interface_velocity = np.asarray(volume_interface_velocity, dtype=float)
            if volume_interface_velocity.shape != (N + 1,):
                raise ValueError(
                    "rhs_euler_1d: volume_interface_velocity must have shape (N+1,).")
            volume_interface_velocity[:] = current_interface_velocity

        if volume_interface_pressure is not None:
            volume_interface_pressure = np.asarray(
                volume_interface_pressure, dtype=float)
            if volume_interface_pressure.shape != (N + 1,):
                raise ValueError(
                    "rhs_euler_1d: volume_interface_pressure must have shape (N+1,).")
            volume_interface_pressure[:] = current_interface_pressure

        if volume_moving_flux_output is not None:
            volume_moving_flux_output = np.asarray(
                volume_moving_flux_output, dtype=float)
            if volume_moving_flux_output.shape != (N + 1, 3):
                raise ValueError(
                    "rhs_euler_1d: volume_moving_flux_output must have shape (N+1,3).")
            volume_moving_flux_output[:] = current_moving_interface_flux

        if volume_left_outer_flux_output is not None:
            volume_left_outer_flux_output = np.asarray(
                volume_left_outer_flux_output, dtype=float)
            if volume_left_outer_flux_output.shape != (N, 3):
                raise ValueError(
                    "rhs_euler_1d: volume_left_outer_flux_output must have shape (N,3).")
            volume_left_outer_flux_output[:] = current_left_outer_flux

        if volume_right_outer_flux_output is not None:
            volume_right_outer_flux_output = np.asarray(
                volume_right_outer_flux_output, dtype=float)
            if volume_right_outer_flux_output.shape != (N, 3):
                raise ValueError(
                    "rhs_euler_1d: volume_right_outer_flux_output must have shape (N,3).")
            volume_right_outer_flux_output[:] = current_right_outer_flux

        if volume_left_star_state_output is not None:
            volume_left_star_state_output = np.asarray(
                volume_left_star_state_output, dtype=float)
            if volume_left_star_state_output.shape != (N + 1, 3):
                raise ValueError(
                    "rhs_euler_1d: volume_left_star_state_output must have shape (N+1,3).")
            volume_left_star_state_output[:] = current_left_star_state

        if volume_right_star_state_output is not None:
            volume_right_star_state_output = np.asarray(
                volume_right_star_state_output, dtype=float)
            if volume_right_star_state_output.shape != (N + 1, 3):
                raise ValueError(
                    "rhs_euler_1d: volume_right_star_state_output must have shape (N+1,3).")
            volume_right_star_state_output[:] = current_right_star_state

        if volume_left_flux_output is not None:
            volume_left_flux_output = np.asarray(volume_left_flux_output, dtype=float)
            if volume_left_flux_output.shape != (N + 1, 3):
                raise ValueError(
                    "rhs_euler_1d: volume_left_flux_output must have shape (N+1,3).")
            volume_left_flux_output[:] = volume_left_flux

        if volume_right_flux_output is not None:
            volume_right_flux_output = np.asarray(volume_right_flux_output, dtype=float)
            if volume_right_flux_output.shape != (N + 1, 3):
                raise ValueError(
                    "rhs_euler_1d: volume_right_flux_output must have shape (N+1,3).")
            volume_right_flux_output[:] = volume_right_flux

    for f in range(N + 1): # for looping over all faces (N+1)
        idL = int(matL[f])
        idR = int(matR[f])

        if (volume_method and volume_outer_face_active is not None
                and volume_outer_face_active[f]):
            # Shared outer face of a cut cell. Use one identical F_outer on
            # both sides of the physical face.
            F = volume_outer_face_flux[f, :]

            if f > 0:
                dUdt[f - 1, :] -= F / dx_a[f - 1]
                if cell_right_flux_output is not None:
                    cell_right_flux_output[f - 1, :] = F

            if f < N:
                dUdt[f, :] += F / dx_a[f]
                if cell_left_flux_output is not None:
                    cell_left_flux_output[f, :] = F

        elif idL == idR: # same material
            F = numerical_flux(UL[f, :], UR[f, :], materials, idL, idR,
                               method=flux_method)

            if f > 0:
                dUdt[f - 1, :] -= F / dx_a[f - 1]
                if cell_right_flux_output is not None:
                    cell_right_flux_output[f - 1, :] = F

            if f < N:
                dUdt[f, :] += F / dx_a[f]
                if cell_left_flux_output is not None:
                    cell_left_flux_output[f, :] = F

        else: # different material
            if volume_method:
                if not np.isfinite(current_interface_velocity[f]):
                    raise ValueError(
                        "rhs_euler_1d: Volume method did not find the physical interface flux.")
                FL = volume_left_flux[f, :]
                FR = volume_right_flux[f, :]
            else:
                FL, FR = bimaterial_interface_fluxes(
                    UL[f, :], UR[f, :], materials[idL], materials[idR],
                    flux_method=flux_method)

            if flux_mismatch is not None:
                # Unit face area in 1D. M2C stores (left flux - right flux)*area.
                flux_mismatch[f, :] += FL - FR

            if interface_callback is not None:
                interface_callback({
                    "face": f,
                    "x_face": float(x_faces_a[f]),
                    "idL": idL,
                    "idR": idR,
                    "UL": UL[f, :].copy(),
                    "UR": UR[f, :].copy(),
                    "FL": FL.copy(),
                    "FR": FR.copy(),
                })

            if f > 0:
                dUdt[f - 1, :] -= FL / dx_a[f - 1]
                if cell_right_flux_output is not None:
                    cell_right_flux_output[f - 1, :] = FL

            if f < N:
                dUdt[f, :] += FR / dx_a[f]
                if cell_left_flux_output is not None:
                    cell_left_flux_output[f, :] = FR

    return dUdt