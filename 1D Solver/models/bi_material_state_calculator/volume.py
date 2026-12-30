import numpy as np
from models.bi_material_cell_updates import find_crossed_cells_1d, _check_update_inputs
from models.level_set_solution import find_zero_crossings_1d
from models.flux_rusanov import bimaterial_interface_fluxes, numerical_flux
from models.sound_speed import sound_speed


def initialize_volumetric_state_var_1d(number_of_cells):
    """Create the left and right volumetric conservative-state arrays."""
    number_of_cells = int(number_of_cells)
    if number_of_cells < 1:
        raise ValueError(
            "initialize_volumetric_state_var_1d: number_of_cells must be positive.")

    left_volumetric_var = np.zeros((number_of_cells, 3), dtype=float)
    right_volumetric_var = np.zeros((number_of_cells, 3), dtype=float)
    return left_volumetric_var, right_volumetric_var


def _build_cell_faces_1d(x_cells, dx):
    """Rebuild cell faces from the cell centers and widths."""
    number_of_cells = x_cells.shape[0]
    x_faces = np.zeros(number_of_cells + 1, dtype=float)
    x_faces[:-1] = x_cells - 0.5 * dx # left faces
    x_faces[-1] = x_cells[-1] + 0.5 * dx[-1] # right faces

    right_faces = x_cells + 0.5 * dx # consistency check
    mesh_scale = max(1.0, np.max(np.abs(x_cells)), np.max(dx))
    if not np.allclose(
            x_faces[1:], right_faces, rtol=0.0, atol=1.0e-12 * mesh_scale):
        raise ValueError(
            "update_volumetric_state_var: x_cells and dx do not define consistent cell faces.")

    return x_faces


def compute_interface_delta_volume_1d(phi_old, phi_new, x_cells):
    """Compute interface movement. In 1D with unit area, delta volume = delta x."""
    phi_old = np.asarray(phi_old, dtype=float)
    phi_new = np.asarray(phi_new, dtype=float)
    x_cells = np.asarray(x_cells, dtype=float)

    if phi_old.shape != x_cells.shape or phi_new.shape != x_cells.shape:
        raise ValueError(
            "compute_interface_delta_volume_1d: phi_old, phi_new and x_cells must have shape (N,).")

    previous_interface_positions = find_zero_crossings_1d(x_cells, phi_old)
    current_interface_positions = find_zero_crossings_1d(x_cells, phi_new)

    if previous_interface_positions.shape != current_interface_positions.shape:
        raise ValueError(
            "compute_interface_delta_volume_1d: number of interfaces changed during the time step.")

    delta_volume = current_interface_positions - previous_interface_positions

    return previous_interface_positions, current_interface_positions, delta_volume


def update_neighbor_cells_with_swept_volume_1d(
        U_candidate, U_old, phi_old, phi_new, x_cells, dx,
        left_volumetric_var, right_volumetric_var):
    """Legacy swept-neighbor update. The current Volume run does not call it."""
    U_candidate = np.asarray(U_candidate, dtype=float)
    U_old = np.asarray(U_old, dtype=float)
    phi_old = np.asarray(phi_old, dtype=float)
    phi_new = np.asarray(phi_new, dtype=float)
    x_cells = np.asarray(x_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)
    left_volumetric_var = np.asarray(left_volumetric_var, dtype=float)
    right_volumetric_var = np.asarray(right_volumetric_var, dtype=float)

    number_of_cells = x_cells.shape[0]

    previous_interface_positions, current_interface_positions, delta_volume = (
        compute_interface_delta_volume_1d(phi_old, phi_new, x_cells))

    U_new = U_candidate.copy()
    cell_quantity = U_new * dx[:, None]

    # Conservative quantity contained in the normal full cells at tn.
    old_cell_quantity = U_old * dx[:, None]

    swept_quantity = np.zeros((delta_volume.shape[0], 3), dtype=float)

    x_faces = _build_cell_faces_1d(x_cells, dx)
    tolerance = 1.0e-8

    for interface_number in range(delta_volume.shape[0]):

        x_previous = previous_interface_positions[interface_number]
        delta_x = delta_volume[interface_number]

        if abs(delta_x) <= tolerance:
            continue

        previous_face_distance = np.abs(x_faces - x_previous)
        previous_at_boundary = np.min(previous_face_distance) <= tolerance

        if delta_x > 0.0: # interface moves to right

            if previous_at_boundary:

                face = int(np.argmin(previous_face_distance))
                i = face

                # At a cell boundary there is no previous partial right volume.
                # Initialize it using the complete right cell at tn.
                right_volume_old = dx[i]

                if right_volumetric_var[i, 0] <= 0.0:
                    right_volumetric_var[i, :] = old_cell_quantity[i, :]
                

            else:

                # Previous bi-material cell.
                i = int(np.searchsorted(
                    x_faces, x_previous, side="right") - 1)

                # Actual right volume at tn.
                right_volume_old = x_faces[i + 1] - x_previous

                if right_volumetric_var[i, 0] <= 0.0:
                    raise ValueError(
                        "update_neighbor_cells_with_swept_volume_1d: "
                        "right volumetric quantity is not available.")

            # IMPORTANT:
            # State of right material is calculated from its volumetric
            # quantity and its actual volume at tn.
            right_state_after_flux = (
                right_volumetric_var[i, :] / right_volume_old)

            moved_volume = min(delta_x, right_volume_old)

            moved_quantity = moved_volume * right_state_after_flux

            # Remove swept quantity from the right volumetric quantity.
            right_volumetric_var[i, :] -= moved_quantity

            if moved_volume >= right_volume_old - tolerance:
                right_volumetric_var[i, :] = 0.0

            swept_quantity[interface_number, :] = moved_quantity

            # Move it into the neighboring cell.
            if i + 1 >= number_of_cells:
                raise ValueError(
                    "update_neighbor_cells_with_swept_volume_1d: "
                    "no cell exists to receive right swept quantity.")

            cell_quantity[i + 1, :] += moved_quantity

            # If interface moved farther than the available right volume,
            # continue through normal full cells.
            remaining_volume = delta_x - moved_volume
            j = i + 1

            while remaining_volume > tolerance:

                if j + 1 >= number_of_cells:
                    raise ValueError(
                        "update_neighbor_cells_with_swept_volume_1d: "
                        "right swept volume reached the domain boundary.")

                moved_volume = min(remaining_volume, dx[j])

                # Cell j was a normal full cell at tn.
                moved_quantity = (
                    moved_volume / dx[j]) * old_cell_quantity[j, :]

                cell_quantity[j, :] -= moved_quantity
                cell_quantity[j + 1, :] += moved_quantity

                remaining_volume -= moved_volume

                # Interface ends inside this cell.
                if moved_volume < dx[j] - tolerance:

                    right_volumetric_var[j, :] = (
                        (dx[j] - moved_volume) / dx[j]
                        * old_cell_quantity[j, :])

                j += 1

        else: # interface moves to left

            move_left = -delta_x

            if previous_at_boundary:

                face = int(np.argmin(previous_face_distance))
                i = face - 1

                # At a cell boundary there is no previous partial left volume.
                # Initialize it using the complete left cell at tn.
                left_volume_old = dx[i]

                if left_volumetric_var[i, 0] <= 0.0:
                    left_volumetric_var[i, :] = old_cell_quantity[i, :]

            else:

                # Previous bi-material cell.
                i = int(np.searchsorted(
                    x_faces, x_previous, side="right") - 1)

                # Actual left volume at tn.
                left_volume_old = x_previous - x_faces[i]

                if left_volumetric_var[i, 0] <= 0.0:
                    raise ValueError(
                        "update_neighbor_cells_with_swept_volume_1d: "
                        "left volumetric quantity is not available.")

            # IMPORTANT:
            # State of left material is calculated from its volumetric
            # quantity and its actual volume at tn.
            left_state_after_flux = (
                left_volumetric_var[i, :] / left_volume_old)

            moved_volume = min(move_left, left_volume_old)

            moved_quantity = moved_volume * left_state_after_flux

            # Remove swept quantity from the left volumetric quantity.
            left_volumetric_var[i, :] -= moved_quantity

            if moved_volume >= left_volume_old - tolerance:
                left_volumetric_var[i, :] = 0.0

            swept_quantity[interface_number, :] = moved_quantity

            # Move it into the neighboring cell.
            if i - 1 < 0:
                raise ValueError(
                    "update_neighbor_cells_with_swept_volume_1d: "
                    "no cell exists to receive left swept quantity.")

            cell_quantity[i - 1, :] += moved_quantity

            # If interface moved farther than the available left volume,
            # continue through normal full cells.
            remaining_volume = move_left - moved_volume
            j = i - 1

            while remaining_volume > tolerance:

                if j - 1 < 0:
                    raise ValueError(
                        "update_neighbor_cells_with_swept_volume_1d: "
                        "left swept volume reached the domain boundary.")

                moved_volume = min(remaining_volume, dx[j])

                # Cell j was a normal full cell at tn.
                moved_quantity = (
                    moved_volume / dx[j]) * old_cell_quantity[j, :]

                cell_quantity[j, :] -= moved_quantity
                cell_quantity[j - 1, :] += moved_quantity

                remaining_volume -= moved_volume

                # Interface ends inside this cell.
                if moved_volume < dx[j] - tolerance:

                    left_volumetric_var[j, :] = (
                        (dx[j] - moved_volume) / dx[j]
                        * old_cell_quantity[j, :])

                j -= 1

    U_new[:, :] = cell_quantity / dx[:, None]

    return U_new, swept_quantity


def update_volumetric_state_var(
        U, phi, x_cells, dx, left_volumetric_var, right_volumetric_var):
    """Initialize volumetric quantities and return left/right conservative states."""

    U = np.asarray(U, dtype=float)
    phi = np.asarray(phi, dtype=float)
    x_cells = np.asarray(x_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)
    left_volumetric_var = np.asarray(left_volumetric_var, dtype=float)
    right_volumetric_var = np.asarray(right_volumetric_var, dtype=float)

    if U.ndim != 2 or U.shape[1] != 3:
        raise ValueError("update_volumetric_state_var: U must have shape (N,3).")

    number_of_cells = U.shape[0]

    if phi.shape != (number_of_cells,):
        raise ValueError("update_volumetric_state_var: phi must have shape (N,).")

    if x_cells.shape != (number_of_cells,):
        raise ValueError("update_volumetric_state_var: x_cells must have shape (N,).")

    if dx.shape != (number_of_cells,):
        raise ValueError("update_volumetric_state_var: dx must have shape (N,).")

    if left_volumetric_var.shape != (number_of_cells, 3):
        raise ValueError("update_volumetric_state_var: left_volumetric_var must have shape (N,3).")

    if right_volumetric_var.shape != (number_of_cells, 3):
        raise ValueError("update_volumetric_state_var: right_volumetric_var must have shape (N,3).")

    if np.any(dx <= 0.0):
        raise ValueError("update_volumetric_state_var: all cell widths must be positive.")

    x_faces = _build_cell_faces_1d(x_cells, dx)
    interface_positions = find_zero_crossings_1d(x_cells, phi)
    active_bimaterial_cells = np.zeros(number_of_cells, dtype=bool)

    # Conservative states corresponding to left and right portions
    # of the current bi-material cell.
    left_state_var = np.zeros((number_of_cells, 3), dtype=float)
    right_state_var = np.zeros((number_of_cells, 3), dtype=float)

    tolerance = 1.0e-8

    for x_gamma in interface_positions:

        left_cells = np.where(x_cells < x_gamma)[0]
        right_cells = np.where(x_cells > x_gamma)[0]

        if left_cells.size == 0 or right_cells.size == 0: # upadate later using data from B.Cs
            raise ValueError(
                "update_volumetric_state_var: interface needs a state on both sides.")

        left_state_cell = int(left_cells[-1])
        right_state_cell = int(right_cells[0])

        # If the interface is exactly at a cell boundary, use the
        # nearest left and right cell-center states directly.
        face_distance = np.abs(x_faces - x_gamma)
        if np.min(face_distance) <= tolerance:
            i = right_state_cell
            left_state_var[i, :] = U[left_state_cell, :]
            right_state_var[i, :] = U[right_state_cell, :]
            continue

        # Find the cell that contains the interface.
        i = int(np.searchsorted(x_faces, x_gamma, side="right") - 1)

        if i < 0 or i >= number_of_cells:
            print("1 or more interface are outside the domain")
            continue

        if active_bimaterial_cells[i]:
            raise ValueError(
                "update_volumetric_state_var: more than one interface lies inside one cell.")

        active_bimaterial_cells[i] = True

        # Current left and right volumes inside the bi-material cell.
        left_volume = x_gamma - x_faces[i]
        right_volume = x_faces[i + 1] - x_gamma

        # Check whether the volumetric quantities already exist.
        left_available = left_volumetric_var[i, 0] > 0.0
        right_available = right_volumetric_var[i, 0] > 0.0

        # Initialize volumetric quantities only if they do not exist yet.
        if not left_available and not right_available: # initialization

            left_volumetric_var[i, :] = (left_volume * U[left_state_cell, :])

            right_volumetric_var[i, :] = (right_volume * U[right_state_cell, :])
            
            print("VOLUME.PY: INITIALIZED VOLUMETRIC VARIABLES")
            print(f"interface cell i = {i}")
            print(f"left_volumetric_var[{i}]  = {left_volumetric_var[i, :]}")
            print(f"right_volumetric_var[{i}] = {right_volumetric_var[i, :]}")

            print(f"Initialized volumetric states at bi-material cell {i}: "
                f"x_interface = {x_gamma}, "
                f"left volume = {left_volume}, "
                f"right volume = {right_volume}.")

        # Calcualte the conservative states using the CURRENT volumes.
        left_state_var[i, :] = (left_volumetric_var[i, :] / left_volume)

        right_state_var[i, :] = (right_volumetric_var[i, :] / right_volume)

    return left_state_var, right_state_var


def compute_bimaterial_fluxes_1d(
        left_state_var, right_state_var, U, phi, x_cells, dx,
        material_id, materials, flux_method='Rusanov'):
    """Compute fixed-grid and moving-interface data for the Volume method."""

    left_state_var = np.asarray(left_state_var, dtype=float)
    right_state_var = np.asarray(right_state_var, dtype=float)
    U = np.asarray(U, dtype=float)
    phi = np.asarray(phi, dtype=float)
    x_cells = np.asarray(x_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)
    material_id = np.asarray(material_id, dtype=int)

    number_of_cells = x_cells.shape[0]

    left_bimaterial_flux = np.zeros((number_of_cells + 1, 3), dtype=float)
    right_bimaterial_flux = np.zeros((number_of_cells + 1, 3), dtype=float)
    interface_velocity = np.full(number_of_cells + 1, np.nan, dtype=float)
    interface_pressure = np.full(number_of_cells + 1, np.nan, dtype=float)
    moving_interface_flux = np.zeros((number_of_cells + 1, 3), dtype=float)
    left_star_state = np.zeros((number_of_cells + 1, 3), dtype=float)
    right_star_state = np.zeros((number_of_cells + 1, 3), dtype=float)

    # These are the physical outer-face fluxes of the two sub-cell volumes.
    left_outer_flux = np.zeros((number_of_cells, 3), dtype=float)
    right_outer_flux = np.zeros((number_of_cells, 3), dtype=float)

    x_faces = _build_cell_faces_1d(x_cells, dx)
    interface_positions = find_zero_crossings_1d(x_cells, phi)

    tolerance = 1.0e-8

    for x_gamma in interface_positions:

        left_cells = np.where(x_cells < x_gamma)[0]
        right_cells = np.where(x_cells > x_gamma)[0]

        if left_cells.size == 0 or right_cells.size == 0:
            raise ValueError(
                "compute_bimaterial_fluxes_1d: interface needs a state on both sides.")

        left_state_cell = int(left_cells[-1])
        right_state_cell = int(right_cells[0])
        face = right_state_cell

        face_distance = np.abs(x_faces - x_gamma)
        at_boundary = np.min(face_distance) <= tolerance

        if at_boundary:
            state_index = right_state_cell
        else:
            state_index = int(np.searchsorted(
                x_faces, x_gamma, side="right") - 1)

        if state_index < 0 or state_index >= number_of_cells:
            continue

        left_material_id = int(material_id[left_state_cell])
        right_material_id = int(material_id[right_state_cell])

        if left_material_id == right_material_id:
            raise ValueError(
                "compute_bimaterial_fluxes_1d: left and right materials must be different.")

        FL, FR, v_star, p_star, UstarL, UstarR = bimaterial_interface_fluxes(
            left_state_var[state_index, :], right_state_var[state_index, :],
            materials[left_material_id], materials[right_material_id],
            return_star_data=True, flux_method=flux_method)

        # Moving material-interface flux:
        # G = F* - V* U* = [0, p*, p*V*].
        G = np.array([0.0, p_star, p_star * v_star], dtype=float)

        left_bimaterial_flux[face, :] = FL
        right_bimaterial_flux[face, :] = FR
        interface_velocity[face] = v_star
        interface_pressure[face] = p_star
        moving_interface_flux[face, :] = G
        left_star_state[face, :] = UstarL
        right_star_state[face, :] = UstarR

        if at_boundary:
            if v_star >= 0.0:
                # Interface will move into the right cell.
                cut_i = right_state_cell
                left_outer_flux[cut_i, :] = FL

                if cut_i + 1 >= number_of_cells:
                    raise ValueError(
                        "compute_bimaterial_fluxes_1d: right outer face reached boundary.")

                right_outer_flux[cut_i, :] = numerical_flux(
                    U[cut_i, :], U[cut_i + 1, :], materials,
                    right_material_id, right_material_id, method=flux_method)

            else:
                # Interface will move into the left cell.
                cut_i = left_state_cell

                if cut_i - 1 < 0:
                    raise ValueError(
                        "compute_bimaterial_fluxes_1d: left outer face reached boundary.")

                left_outer_flux[cut_i, :] = numerical_flux(
                    U[cut_i - 1, :], U[cut_i, :], materials,
                    left_material_id, left_material_id, method=flux_method)
                right_outer_flux[cut_i, :] = FR

        else:
            cut_i = state_index

            if cut_i - 1 < 0 or cut_i + 1 >= number_of_cells:
                raise ValueError(
                    "compute_bimaterial_fluxes_1d: cut cell needs neighbors on both sides.")

            left_outer_flux[cut_i, :] = numerical_flux(
                U[cut_i - 1, :], left_state_var[cut_i, :], materials,
                left_material_id, left_material_id, method=flux_method)

            right_outer_flux[cut_i, :] = numerical_flux(
                right_state_var[cut_i, :], U[cut_i + 1, :], materials,
                right_material_id, right_material_id, method=flux_method)

    return (
        left_bimaterial_flux, right_bimaterial_flux,
        interface_velocity, interface_pressure, moving_interface_flux,
        left_outer_flux, right_outer_flux,
        left_star_state, right_star_state)


def _get_active_interface_face(interface_velocity, interface_number):
    """Return the active interface face for one interface number."""
    active_faces = np.where(np.isfinite(interface_velocity))[0]

    if interface_number >= active_faces.size:
        raise ValueError(
            "_get_active_interface_face: interface velocity was not available.")

    return int(active_faces[interface_number])


def _get_start_cut_quantities_1d(
        U_start, x_previous, x_current, x_faces, dx,
        left_volumetric_var, right_volumetric_var):
    """Get QL and QR at the beginning of one moving-control-volume update."""
    tolerance = 1.0e-8
    face_distance = np.abs(x_faces - x_previous)
    previous_at_boundary = np.min(face_distance) <= tolerance

    if previous_at_boundary:
        face = int(np.argmin(face_distance))

        if x_current > x_previous:
            i = face
            QL = np.zeros(3, dtype=float)
            QR = dx[i] * U_start[i, :]
        else:
            i = face - 1
            QL = dx[i] * U_start[i, :]
            QR = np.zeros(3, dtype=float)

    else:
        i = int(np.searchsorted(x_faces, x_previous, side="right") - 1)

        if left_volumetric_var[i, 0] <= 0.0:
            raise ValueError(
                "_get_start_cut_quantities_1d: left volumetric quantity is not available.")
        if right_volumetric_var[i, 0] <= 0.0:
            raise ValueError(
                "_get_start_cut_quantities_1d: right volumetric quantity is not available.")

        QL = left_volumetric_var[i, :].copy()
        QR = right_volumetric_var[i, :].copy()

    return i, QL, QR


def advance_volumetric_quantities_euler_1d(
        U_start, U_end, phi_old, phi_new, x_cells, dx, delta_t,
        left_volumetric_var, right_volumetric_var,
        interface_velocity, moving_interface_flux,
        left_outer_flux, right_outer_flux,
        left_bimaterial_flux, right_bimaterial_flux,
        left_star_state, right_star_state,
        cell_left_flux, cell_right_flux,
        materials, material_id_old):
    """Euler-stage update of QL and QR using the moving-interface balance."""
    U_start = np.asarray(U_start, dtype=float)
    U_end = np.asarray(U_end, dtype=float)
    phi_old = np.asarray(phi_old, dtype=float)
    phi_new = np.asarray(phi_new, dtype=float)
    x_cells = np.asarray(x_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)
    material_id_old = np.asarray(material_id_old, dtype=int)

    left_new = np.asarray(left_volumetric_var, dtype=float).copy()
    right_new = np.asarray(right_volumetric_var, dtype=float).copy()

    previous_interface_positions, current_interface_positions, delta_volume = (
        compute_interface_delta_volume_1d(phi_old, phi_new, x_cells))

    x_faces = _build_cell_faces_1d(x_cells, dx)
    tolerance = 1.0e-12

    for interface_number in range(delta_volume.shape[0]):

        x_previous = previous_interface_positions[interface_number]
        x_current = current_interface_positions[interface_number]
        delta_x = delta_volume[interface_number]

        if abs(delta_x) <= tolerance:
            continue

        face = _get_active_interface_face(
            interface_velocity, interface_number)
        G = moving_interface_flux[face, :]

        old_i, QL_old, QR_old = _get_start_cut_quantities_1d(
            U_start, x_previous, x_current, x_faces, dx,
            left_volumetric_var, right_volumetric_var)

        new_i = int(np.searchsorted(
            x_faces, x_current, side="right") - 1)

        if new_i == old_i:
            QL_new = QL_old + delta_t * (
                left_outer_flux[old_i, :] - G)
            QR_new = QR_old + delta_t * (
                G - right_outer_flux[old_i, :])

            left_volume_new = x_current - x_faces[old_i]
            right_volume_new = x_faces[old_i + 1] - x_current

            left_cells = np.where(x_cells < x_previous)[0]
            right_cells = np.where(x_cells > x_previous)[0]
            left_material_id = int(material_id_old[left_cells[-1]])
            right_material_id = int(material_id_old[right_cells[0]])

            # Small-cut-cell stabilization by conservative cell merging.
            # If the explicit subcell update is nonphysical, temporarily merge
            # it with its nearest same-material full cell. The shared internal
            # face flux then cancels in the combined conservative quantity.
            neighbor_i = old_i - 1
            left_neighbor_valid = (
                neighbor_i >= 0
                and _volume_state_is_admissible(
                    dx[neighbor_i] * U_end[neighbor_i, :], dx[neighbor_i],
                    materials[left_material_id]))

            if (not _volume_state_is_admissible(
                    QL_new, left_volume_new, materials[left_material_id])
                    or not left_neighbor_valid):
                if neighbor_i < 0:
                    raise ValueError(
                        "advance_volumetric_quantities_euler_1d: no left neighbor for conservative merge.")

                QL_new, merged_state = _merge_subcell_with_neighbor_1d(
                    QL_new, left_volume_new,
                    U_end[neighbor_i, :], dx[neighbor_i],
                    materials[left_material_id], "left")
                U_end[neighbor_i, :] = merged_state
                print(
                    "VOLUME.PY: RK1 left pair used conservative same-material cell merge.")

            neighbor_i = old_i + 1
            right_neighbor_valid = (
                neighbor_i < x_cells.shape[0]
                and _volume_state_is_admissible(
                    dx[neighbor_i] * U_end[neighbor_i, :], dx[neighbor_i],
                    materials[right_material_id]))

            if (not _volume_state_is_admissible(
                    QR_new, right_volume_new, materials[right_material_id])
                    or not right_neighbor_valid):
                if neighbor_i >= x_cells.shape[0]:
                    raise ValueError(
                        "advance_volumetric_quantities_euler_1d: no right neighbor for conservative merge.")

                QR_new, merged_state = _merge_subcell_with_neighbor_1d(
                    QR_new, right_volume_new,
                    U_end[neighbor_i, :], dx[neighbor_i],
                    materials[right_material_id], "right")
                U_end[neighbor_i, :] = merged_state
                print(
                    "VOLUME.PY: RK1 right pair used conservative same-material cell merge.")

            left_new[old_i, :] = QL_new
            right_new[old_i, :] = QR_new
            continue

        if abs(new_i - old_i) != 1:
            raise ValueError(
                "advance_volumetric_quantities_euler_1d: interface crossed more than one cell in one stage.")

        # Crossing predictor. Work with the two-material quantity over the
        # union of the old cut cell and the neighboring full cell. This avoids
        # introducing or removing material when the interface changes cells.
        if delta_x > 0.0:
            # Left material initially occupies only QL_old in the old cut cell.
            left_total = QL_old + delta_t * (
                cell_left_flux[old_i, :] - G)

            # Right material initially occupies QR_old plus the full new cell.
            right_total = QR_old + dx[new_i] * U_start[new_i, :]
            right_total += delta_t * (
                G - cell_right_flux[new_i, :])

            left_volume_new = x_current - x_faces[new_i]
            QL_new = left_volume_new * left_star_state[face, :]
            QR_new = right_total

            # The remaining left quantity fills the old cell completely.
            QL_old_full = left_total - QL_new
            U_end[old_i, :] = QL_old_full / dx[old_i]

        else:
            # Left material initially occupies the full new cell plus QL_old.
            left_total = dx[new_i] * U_start[new_i, :] + QL_old
            left_total += delta_t * (
                cell_left_flux[new_i, :] - G)

            # Right material initially occupies only QR_old in the old cut cell.
            right_total = QR_old + delta_t * (
                G - cell_right_flux[old_i, :])

            right_volume_new = x_faces[new_i + 1] - x_current
            QR_new = right_volume_new * right_star_state[face, :]
            QL_new = left_total

            # The remaining right quantity fills the old cell completely.
            QR_old_full = right_total - QR_new
            U_end[old_i, :] = QR_old_full / dx[old_i]

        left_new[old_i, :] = 0.0
        right_new[old_i, :] = 0.0
        left_new[new_i, :] = QL_new
        right_new[new_i, :] = QR_new

    return left_new, right_new



def _volume_state_is_admissible(Q, volume, eos):
    """Check whether Q/volume is a physical conservative state for its EOS."""
    if not np.isfinite(volume) or volume <= 0.0:
        return False

    Q = np.asarray(Q, dtype=float)
    if Q.shape != (3,) or not np.all(np.isfinite(Q)):
        return False

    rho = Q[0] / volume
    if not np.isfinite(rho) or rho <= 0.0:
        return False

    mom = Q[1] / volume
    rhoE = Q[2] / volume
    u = mom / rho
    E = rhoE / rho
    e = E - 0.5 * u * u

    if not np.isfinite(e):
        return False

    try:
        c = float(sound_speed(rho, e, eos))
    except (ValueError, FloatingPointError, ZeroDivisionError):
        return False

    return np.isfinite(c) and c > 0.0


def _merge_subcell_with_neighbor_1d(
        Q_subcell, subcell_volume, U_neighbor, neighbor_volume, eos, side_name):
    """Conservatively merge a small cut subcell with one same-material cell."""
    Q_subcell = np.asarray(Q_subcell, dtype=float)
    U_neighbor = np.asarray(U_neighbor, dtype=float)

    total_volume = subcell_volume + neighbor_volume
    total_quantity = Q_subcell + neighbor_volume * U_neighbor

    if not _volume_state_is_admissible(total_quantity, total_volume, eos):
        raise ValueError(
            f"_merge_subcell_with_neighbor_1d: {side_name} merged control volume is nonphysical.")

    merged_state = total_quantity / total_volume
    Q_subcell_new = subcell_volume * merged_state

    # Both pieces receive the same merged state. Therefore the split exactly
    # reproduces the conservative quantity of the temporary merged volume.
    return Q_subcell_new, merged_state


def update_volumetric_var_with_flux_1d(
        U_old, U_candidate, phi_old, phi_stage, phi_new,
        x_cells, dx, delta_t,
        left_volumetric_var, right_volumetric_var,
        left_volumetric_stage, right_volumetric_stage,
        interface_velocity_rk1, interface_velocity_rk2,
        moving_interface_flux_rk1, moving_interface_flux_rk2,
        left_outer_flux_rk1, left_outer_flux_rk2,
        right_outer_flux_rk1, right_outer_flux_rk2,
        left_bimaterial_flux_rk1, left_bimaterial_flux_rk2,
        right_bimaterial_flux_rk1, right_bimaterial_flux_rk2,
        left_star_state_rk1, left_star_state_rk2,
        right_star_state_rk1, right_star_state_rk2,
        cell_left_flux_rk1, cell_left_flux_rk2,
        cell_right_flux_rk1, cell_right_flux_rk2,
        materials, material_id_old):
    """Final RK2 update of QL and QR using Fouter and G = [0,p*,p*V*]."""

    material_id_old = np.asarray(material_id_old, dtype=int)

    previous_interface_positions, current_interface_positions, delta_volume = (
        compute_interface_delta_volume_1d(phi_old, phi_new, x_cells))

    x_faces = _build_cell_faces_1d(x_cells, dx)
    tolerance = 1.0e-12

    left_final = np.asarray(left_volumetric_var, dtype=float).copy()
    right_final = np.asarray(right_volumetric_var, dtype=float).copy()

    stage_interface_positions = find_zero_crossings_1d(x_cells, phi_stage)

    for interface_number in range(delta_volume.shape[0]):

        x_previous = previous_interface_positions[interface_number]
        x_current = current_interface_positions[interface_number]
        x_stage = stage_interface_positions[interface_number]

        old_face_distance = np.abs(x_faces - x_previous)
        if np.min(old_face_distance) <= 1.0e-8:
            if x_current > x_previous:
                old_i = int(np.argmin(old_face_distance))
            else:
                old_i = int(np.argmin(old_face_distance)) - 1
        else:
            old_i = int(np.searchsorted(
                x_faces, x_previous, side="right") - 1)

        stage_i = int(np.searchsorted(
            x_faces, x_stage, side="right") - 1)
        new_i = int(np.searchsorted(
            x_faces, x_current, side="right") - 1)

        # Standard SSPRK2 update when the interface representation stays
        # in the same cut cell during both RK stages.
        if old_i == stage_i and old_i == new_i:

            face1 = _get_active_interface_face(
                interface_velocity_rk1, interface_number)
            face2 = _get_active_interface_face(
                interface_velocity_rk2, interface_number)

            G2 = moving_interface_flux_rk2[face2, :]

            _old_i, QL0, QR0 = _get_start_cut_quantities_1d(
                U_old, x_previous, x_current, x_faces, dx,
                left_volumetric_var, right_volumetric_var)

            QL_euler2 = left_volumetric_stage[stage_i, :] + delta_t * (
                left_outer_flux_rk2[stage_i, :] - G2)
            QR_euler2 = right_volumetric_stage[stage_i, :] + delta_t * (
                G2 - right_outer_flux_rk2[stage_i, :])

            QL_rk2 = 0.5 * QL0 + 0.5 * QL_euler2
            QR_rk2 = 0.5 * QR0 + 0.5 * QR_euler2

            left_volume_final = x_current - x_faces[old_i]
            right_volume_final = x_faces[old_i + 1] - x_current

            left_cells = np.where(x_cells < x_previous)[0]
            right_cells = np.where(x_cells > x_previous)[0]
            left_material_id = int(material_id_old[left_cells[-1]])
            right_material_id = int(material_id_old[right_cells[0]])

            # Small-cut-cell stabilization by conservative cell merging.
            # QR/QL and the neighboring full cell already share the same
            # internal face flux, so their sum is the correct union update.
            # If the small subcell alone is nonphysical, redistribute that
            # union quantity over the subcell + same-material neighbor.
            neighbor_i = old_i - 1
            left_neighbor_valid = (
                neighbor_i >= 0
                and _volume_state_is_admissible(
                    dx[neighbor_i] * U_candidate[neighbor_i, :], dx[neighbor_i],
                    materials[left_material_id]))

            if (not _volume_state_is_admissible(
                    QL_rk2, left_volume_final, materials[left_material_id])
                    or not left_neighbor_valid):

                if neighbor_i < 0:
                    raise ValueError(
                        "update_volumetric_var_with_flux_1d: no left neighbor for conservative merge.")

                QL_rk2, merged_state = _merge_subcell_with_neighbor_1d(
                    QL_rk2, left_volume_final,
                    U_candidate[neighbor_i, :], dx[neighbor_i],
                    materials[left_material_id], "left")
                U_candidate[neighbor_i, :] = merged_state
                print(
                    "VOLUME.PY: RK2 left pair used conservative same-material cell merge.")

            neighbor_i = old_i + 1
            right_neighbor_valid = (
                neighbor_i < x_cells.shape[0]
                and _volume_state_is_admissible(
                    dx[neighbor_i] * U_candidate[neighbor_i, :], dx[neighbor_i],
                    materials[right_material_id]))

            if (not _volume_state_is_admissible(
                    QR_rk2, right_volume_final, materials[right_material_id])
                    or not right_neighbor_valid):

                if neighbor_i >= x_cells.shape[0]:
                    raise ValueError(
                        "update_volumetric_var_with_flux_1d: no right neighbor for conservative merge.")

                QR_rk2, merged_state = _merge_subcell_with_neighbor_1d(
                    QR_rk2, right_volume_final,
                    U_candidate[neighbor_i, :], dx[neighbor_i],
                    materials[right_material_id], "right")
                U_candidate[neighbor_i, :] = merged_state
                print(
                    "VOLUME.PY: RK2 right pair used conservative same-material cell merge.")

            left_final[old_i, :] = QL_rk2
            right_final[old_i, :] = QR_rk2
            continue

        # Crossing case. Update each material over the UNION of the old cut
        # cell and the neighboring full cell. The internal fixed-face flux
        # cancels inside this union, while G transfers momentum/energy across
        # the material interface but transfers zero mass.
        face1 = _get_active_interface_face(
            interface_velocity_rk1, interface_number)
        face2 = _get_active_interface_face(
            interface_velocity_rk2, interface_number)

        G1 = moving_interface_flux_rk1[face1, :]
        G2 = moving_interface_flux_rk2[face2, :]

        _old_i, QL0, QR0 = _get_start_cut_quantities_1d(
            U_old, x_previous, x_current, x_faces, dx,
            left_volumetric_var, right_volumetric_var)

        left_cells = np.where(x_cells < x_previous)[0]
        right_cells = np.where(x_cells > x_previous)[0]
        left_material_id = int(material_id_old[left_cells[-1]])
        right_material_id = int(material_id_old[right_cells[0]])

        left_star_average = 0.5 * (
            left_star_state_rk1[face1, :]
            + left_star_state_rk2[face2, :])
        right_star_average = 0.5 * (
            right_star_state_rk1[face1, :]
            + right_star_state_rk2[face2, :])

        if x_current > x_previous:
            # Initial material quantities inside cells old_i and new_i.
            left_total = QL0.copy()
            right_total = QR0 + dx[new_i] * U_old[new_i, :]

            # Only the left boundary of old_i and right boundary of new_i
            # are external to the two-cell union.
            left_total += 0.5 * delta_t * (
                cell_left_flux_rk1[old_i, :] - G1
                + cell_left_flux_rk2[old_i, :] - G2)
            right_total += 0.5 * delta_t * (
                G1 - cell_right_flux_rk1[new_i, :]
                + G2 - cell_right_flux_rk2[new_i, :])

            left_volume_new = x_current - x_faces[new_i]
            QL_new = left_volume_new * left_star_average
            QL_old_full = left_total - QL_new
            QR_new = right_total

            if not _volume_state_is_admissible(
                    QL_old_full, dx[old_i], materials[left_material_id]):
                raise ValueError(
                    "update_volumetric_var_with_flux_1d: crossed old left cell is nonphysical.")

            U_candidate[old_i, :] = QL_old_full / dx[old_i]

        else:
            left_total = dx[new_i] * U_old[new_i, :] + QL0
            right_total = QR0.copy()

            left_total += 0.5 * delta_t * (
                cell_left_flux_rk1[new_i, :] - G1
                + cell_left_flux_rk2[new_i, :] - G2)
            right_total += 0.5 * delta_t * (
                G1 - cell_right_flux_rk1[old_i, :]
                + G2 - cell_right_flux_rk2[old_i, :])

            right_volume_new = x_faces[new_i + 1] - x_current
            QR_new = right_volume_new * right_star_average
            QR_old_full = right_total - QR_new
            QL_new = left_total

            if not _volume_state_is_admissible(
                    QR_old_full, dx[old_i], materials[right_material_id]):
                raise ValueError(
                    "update_volumetric_var_with_flux_1d: crossed old right cell is nonphysical.")

            U_candidate[old_i, :] = QR_old_full / dx[old_i]

        if not _volume_state_is_admissible(
                QL_new, x_current - x_faces[new_i], materials[left_material_id]):
            raise ValueError(
                "update_volumetric_var_with_flux_1d: crossed new left subcell is nonphysical.")

        if not _volume_state_is_admissible(
                QR_new, x_faces[new_i + 1] - x_current, materials[right_material_id]):
            raise ValueError(
                "update_volumetric_var_with_flux_1d: crossed new right subcell is nonphysical.")

        left_final[old_i, :] = 0.0
        right_final[old_i, :] = 0.0
        left_final[new_i, :] = QL_new
        right_final[new_i, :] = QR_new

    left_volumetric_var[:, :] = left_final
    right_volumetric_var[:, :] = right_final

    interface_direction = np.zeros(delta_volume.shape[0], dtype=int)
    interface_direction[delta_volume > 0.0] = 1
    interface_direction[delta_volume < 0.0] = -1

    return delta_volume, interface_direction


def update_interface_cell_state_from_volume_1d(
        U_candidate, phi, x_cells, dx,
        left_volumetric_var, right_volumetric_var):
    """Update the interface-cell U from the material occupying the larger volume."""
    U_candidate = np.asarray(U_candidate, dtype=float)
    phi = np.asarray(phi, dtype=float)
    x_cells = np.asarray(x_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)
    left_volumetric_var = np.asarray(left_volumetric_var, dtype=float)
    right_volumetric_var = np.asarray(right_volumetric_var, dtype=float)

    number_of_cells = x_cells.shape[0]

    if U_candidate.shape != (number_of_cells, 3):
        raise ValueError(
            "update_interface_cell_state_from_volume_1d: U_candidate must have shape (N,3).")
    if phi.shape != (number_of_cells,):
        raise ValueError(
            "update_interface_cell_state_from_volume_1d: phi must have shape (N,).")
    if dx.shape != (number_of_cells,):
        raise ValueError(
            "update_interface_cell_state_from_volume_1d: dx must have shape (N,).")
    if left_volumetric_var.shape != (number_of_cells, 3):
        raise ValueError(
            "update_interface_cell_state_from_volume_1d: left_volumetric_var must have shape (N,3).")
    if right_volumetric_var.shape != (number_of_cells, 3):
        raise ValueError(
            "update_interface_cell_state_from_volume_1d: right_volumetric_var must have shape (N,3).")

    U_new = U_candidate.copy()
    x_faces = _build_cell_faces_1d(x_cells, dx)
    interface_positions = find_zero_crossings_1d(x_cells, phi)
    tolerance = 1.0e-8

    for x_gamma in interface_positions:

        # No bi-material cell exists when the interface is exactly on a face.
        face_distance = np.abs(x_faces - x_gamma)
        if np.min(face_distance) <= tolerance:
            continue

        i = int(np.searchsorted(x_faces, x_gamma, side="right") - 1)
        if i < 0 or i >= number_of_cells:
            continue

        left_volume = x_gamma - x_faces[i]
        right_volume = x_faces[i + 1] - x_gamma

        if left_volume > right_volume:
            if left_volumetric_var[i, 0] <= 0.0:
                raise ValueError(
                    "update_interface_cell_state_from_volume_1d: "
                    "left volumetric quantity is not available.")

            U_new[i, :] = left_volumetric_var[i, :] / left_volume
            selected_side = "left"

        elif right_volume > left_volume:
            if right_volumetric_var[i, 0] <= 0.0:
                raise ValueError(
                    "update_interface_cell_state_from_volume_1d: "
                    "right volumetric quantity is not available.")

            U_new[i, :] = right_volumetric_var[i, :] / right_volume
            selected_side = "right"

        else:
            # If the two volumes are exactly equal, do not choose either side.
            continue

        print("VOLUME.PY: INTERFACE CELL STATE UPDATE")
        print(f"interface cell i = {i}")
        print(f"left volume  = {left_volume:.12e}")
        print(f"right volume = {right_volume:.12e}")
        print(f"selected side = {selected_side}")
        print(f"updated U[{i}] = {U_new[i, :]}")

    return U_new


def update_cells_by_volume_1d(
        U_candidate, material_id_old, material_id_new, x_cells, dx, cfg,
        phi, left_volumetric_var, right_volumetric_var):
    """Update final representative states for the Volume method."""
    U_candidate = np.asarray(U_candidate, dtype=float)
    material_id_old = np.asarray(material_id_old, dtype=int)
    material_id_new = np.asarray(material_id_new, dtype=int)
    x_cells = np.asarray(x_cells, dtype=float)
    dx = np.asarray(dx, dtype=float)

    if phi is None or left_volumetric_var is None or right_volumetric_var is None:
        raise ValueError(
            "update_cells_by_volume_1d: phi and both volumetric-state arrays are required.")

    if U_candidate.ndim != 2 or U_candidate.shape[1] != 3:
        raise ValueError(
            "update_cells_by_volume_1d: U_candidate must have shape (N,3).")
    if not np.all(np.isfinite(U_candidate)):
        raise ValueError(
            "update_cells_by_volume_1d: U_candidate contains a non-finite value.")

    # The ordinary RK candidate of a cut cell is only an auxiliary full-cell
    # state. A tiny cut fraction can make that auxiliary value nonphysical.
    # Build/retain QL and QR first, then replace the cut-cell state from Q/V.
    update_volumetric_state_var(
        U_candidate, phi, x_cells, dx,
        left_volumetric_var, right_volumetric_var)

    crossed = find_crossed_cells_1d(material_id_old, material_id_new)

    U_new = update_interface_cell_state_from_volume_1d(
        U_candidate, phi, x_cells, dx,
        left_volumetric_var, right_volumetric_var)

    # Validate the actual final states after the cut-cell replacement.
    U_new, material_id_old, material_id_new, x_cells, dx, _materials = _check_update_inputs(
        U_new, material_id_old, material_id_new, x_cells, dx, cfg)

    return U_new, crossed