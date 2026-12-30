"""Local 2D level-set interface reconstruction for the Volume method.

The level set used by the 2D solver is cell centered.  The conservative
Volume method additionally needs local interface geometry inside cut cells.
This module keeps that geometry work separate from the Euler/level-set
solvers and reconstructs only a narrow band of mesh-node level-set values.

Sign convention used by the current 2D solver
---------------------------------------------
    phi >= 0 : material 0 (background side)
    phi <  0 : material 1 (level-set side)

The reconstructed interface normal points from material 0 toward material 1,
therefore

    n_gamma = -grad(phi) / |grad(phi)|.

Face order used by the returned sub-length arrays
--------------------------------------------------
    0 = left, 1 = right, 2 = bottom, 3 = top.

Only nodes within ``node_band_radius`` node indices of an interface-adjacent
node are evaluated.  With the default value 5, at most five additional node
layers are reconstructed in each x/y direction around the current interface.
All other entries of ``phi_node`` remain NaN.
"""

import numpy as np


FACE_LEFT = 0
FACE_RIGHT = 1
FACE_BOTTOM = 2
FACE_TOP = 3
FACE_NAMES = ("left", "right", "bottom", "top")
DEFAULT_NODE_BAND_RADIUS = 5


def compute_nodal_level_set_2d(
        phi_cell, x_faces, y_faces,
        node_band_radius=DEFAULT_NODE_BAND_RADIUS, tolerance=1.0e-12):
    """Reconstruct level-set values only at mesh nodes near ``phi = 0``.

    Interior nodal values are obtained by bilinear interpolation of the four
    surrounding cell-center values.  On a uniform mesh this reduces exactly
    to the 1/4 average used in the 2D formulation notes.  At physical domain
    boundaries the same bilinear formula naturally becomes linear
    extrapolation from the nearest cell centers.

    Parameters
    ----------
    phi_cell : (ny,nx) array
        Cell-centered level-set field.
    x_faces, y_faces : 1D arrays
        Cartesian mesh-node coordinates.
    node_band_radius : int, default 5
        Number of node indices retained in each coordinate direction around
        interface-adjacent nodes.  Nodes outside this local band are not
        evaluated and are returned as NaN.

    Returns
    -------
    phi_node : (ny+1,nx+1) array
        Reconstructed nodal phi.  Inactive nodes are NaN.
    node_active : bool array
        True where a nodal value was actually reconstructed.
    interface_seed_cells : bool array
        Cells touching a cell-center sign change (or containing phi ~= 0).
    """
    phi_cell = np.asarray(phi_cell, dtype=float)
    x_faces = np.asarray(x_faces, dtype=float)
    y_faces = np.asarray(y_faces, dtype=float)

    if phi_cell.ndim != 2:
        raise ValueError("compute_nodal_level_set_2d: phi_cell must be 2D.")
    if not np.all(np.isfinite(phi_cell)):
        raise ValueError(
            "compute_nodal_level_set_2d: phi_cell contains a non-finite value.")

    ny, nx = phi_cell.shape
    if x_faces.shape != (nx + 1,) or y_faces.shape != (ny + 1,):
        raise ValueError(
            "compute_nodal_level_set_2d: face arrays are inconsistent with phi_cell.")
    if np.any(np.diff(x_faces) <= 0.0) or np.any(np.diff(y_faces) <= 0.0):
        raise ValueError(
            "compute_nodal_level_set_2d: face coordinates must be strictly increasing.")

    node_band_radius = int(node_band_radius)
    if node_band_radius < 0:
        raise ValueError(
            "compute_nodal_level_set_2d: node_band_radius must be non-negative.")

    x_cells = 0.5 * (x_faces[:-1] + x_faces[1:])
    y_cells = 0.5 * (y_faces[:-1] + y_faces[1:])

    interface_seed_cells = _find_interface_seed_cells(phi_cell, tolerance)
    seed_nodes = _cell_mask_to_node_mask(interface_seed_cells)
    node_active = _expand_node_mask(seed_nodes, node_band_radius)

    phi_node = np.full((ny + 1, nx + 1), np.nan, dtype=float)
    active_indices = np.argwhere(node_active)

    for j_node, i_node in active_indices:
        phi_node[j_node, i_node] = _bilinear_value_from_cell_centers(
            phi_cell,
            x_cells,
            y_cells,
            x_faces[i_node],
            y_faces[j_node],
        )

    return phi_node, node_active, interface_seed_cells


def compute_subcell_geometry_2d(
        phi_cell, phi_node, node_active, x_faces, y_faces,
        tolerance=1.0e-12):
    """Compute 2D Volume-method geometry from local nodal level-set values.

    The returned dictionary contains full-domain arrays.  Expensive polygon
    reconstruction is performed only inside the active nodal band.  Cells far
    from the interface are filled directly as full material-0 or material-1
    cells using the sign of the cell-centered level set.

    Returned quantities include sub-areas, area fractions, internal interface
    length, material-oriented normals, and the material sub-length/fraction on
    each of the four Cartesian faces.
    """
    phi_cell = np.asarray(phi_cell, dtype=float)
    phi_node = np.asarray(phi_node, dtype=float)
    node_active = np.asarray(node_active, dtype=bool)
    x_faces = np.asarray(x_faces, dtype=float)
    y_faces = np.asarray(y_faces, dtype=float)

    if phi_cell.ndim != 2:
        raise ValueError("compute_subcell_geometry_2d: phi_cell must be 2D.")
    ny, nx = phi_cell.shape
    if phi_node.shape != (ny + 1, nx + 1):
        raise ValueError(
            "compute_subcell_geometry_2d: phi_node must have shape (ny+1,nx+1).")
    if node_active.shape != phi_node.shape:
        raise ValueError(
            "compute_subcell_geometry_2d: node_active must match phi_node.")
    if x_faces.shape != (nx + 1,) or y_faces.shape != (ny + 1,):
        raise ValueError(
            "compute_subcell_geometry_2d: face arrays are inconsistent with phi_cell.")
    if np.any(np.diff(x_faces) <= 0.0) or np.any(np.diff(y_faces) <= 0.0):
        raise ValueError(
            "compute_subcell_geometry_2d: face coordinates must be strictly increasing.")

    dx = np.diff(x_faces)
    dy = np.diff(y_faces)
    cell_area = dy[:, None] * dx[None, :]
    positive_cell = phi_cell >= 0.0

    # Full cells are initialized without any nodal work.  Cells in the narrow
    # reconstruction band are overwritten below.
    area_0 = np.where(positive_cell, cell_area, 0.0)
    area_1 = np.where(positive_cell, 0.0, cell_area)

    face_total_length = np.empty((ny, nx, 4), dtype=float)
    face_total_length[:, :, FACE_LEFT] = dy[:, None]
    face_total_length[:, :, FACE_RIGHT] = dy[:, None]
    face_total_length[:, :, FACE_BOTTOM] = dx[None, :]
    face_total_length[:, :, FACE_TOP] = dx[None, :]

    face_length_0 = np.where(
        positive_cell[:, :, None], face_total_length, 0.0)
    face_length_1 = np.where(
        positive_cell[:, :, None], 0.0, face_total_length)
    face_interface_length = np.zeros_like(face_total_length)

    interface_length = np.zeros((ny, nx), dtype=float)
    normal_x = np.zeros((ny, nx), dtype=float)
    normal_y = np.zeros((ny, nx), dtype=float)
    is_cut = np.zeros((ny, nx), dtype=bool)

    # A cell is safe to reconstruct only when all four of its corner nodes are
    # present in the local band.
    active_cells = (
        node_active[:-1, :-1]
        & node_active[:-1, 1:]
        & node_active[1:, 1:]
        & node_active[1:, :-1]
    )

    segments = []

    for j, i in np.argwhere(active_cells):
        x_left = x_faces[i]
        x_right = x_faces[i + 1]
        y_bottom = y_faces[j]
        y_top = y_faces[j + 1]

        # Counter-clockwise vertices:
        # A = bottom-left, B = bottom-right,
        # C = top-right,    D = top-left.
        points = np.array([
            [x_left, y_bottom],
            [x_right, y_bottom],
            [x_right, y_top],
            [x_left, y_top],
        ], dtype=float)
        values = np.array([
            phi_node[j, i],
            phi_node[j, i + 1],
            phi_node[j + 1, i + 1],
            phi_node[j + 1, i],
        ], dtype=float)

        if not np.all(np.isfinite(values)):
            raise RuntimeError(
                "compute_subcell_geometry_2d: active cell has an unavailable nodal phi.")

        # Material sub-lengths on each fixed Cartesian face.  An edge that is
        # exactly phi=0 is stored separately as an interface-on-face length.
        edge_values = (
            (values[0], values[3]),  # left:   A -> D
            (values[1], values[2]),  # right:  B -> C
            (values[0], values[1]),  # bottom: A -> B
            (values[3], values[2]),  # top:    D -> C
        )
        for face in range(4):
            length_0, length_1, length_interface = _edge_sub_lengths(
                edge_values[face][0], edge_values[face][1],
                face_total_length[j, i, face],
                tolerance,
            )
            face_length_0[j, i, face] = length_0
            face_length_1[j, i, face] = length_1
            face_interface_length[j, i, face] = length_interface

        has_positive = np.any(values > tolerance)
        has_negative = np.any(values < -tolerance)

        # No internal cut.  Keep the full-cell area according to the resolved
        # nodal sign (or the cell-center sign if all four nodes are phi=0).
        if not (has_positive and has_negative):
            if has_positive and not has_negative:
                area_0[j, i] = cell_area[j, i]
                area_1[j, i] = 0.0
            elif has_negative and not has_positive:
                area_0[j, i] = 0.0
                area_1[j, i] = cell_area[j, i]
            elif phi_cell[j, i] >= 0.0:
                area_0[j, i] = cell_area[j, i]
                area_1[j, i] = 0.0
            else:
                area_0[j, i] = 0.0
                area_1[j, i] = cell_area[j, i]
            continue

        crossings = _edge_zero_crossings(points, values, tolerance)
        cell_segments = []

        if len(crossings) == 2:
            polygon_0 = _clip_polygon_by_phi(
                points, values, keep_positive=True, tolerance=tolerance)
            polygon_1 = _clip_polygon_by_phi(
                points, values, keep_positive=False, tolerance=tolerance)
            area_0[j, i] = _polygon_area(polygon_0)
            area_1[j, i] = _polygon_area(polygon_1)

            p1 = crossings[0]
            p2 = crossings[1]
            segment_normal = _cell_interface_normal(
                values, x_right - x_left, y_top - y_bottom, tolerance)
            cell_segments.append((p1, p2, segment_normal))

        else:
            # Ambiguous checkerboard/degenerate multi-crossing case.  As in the
            # supplied dummy code, split A-B-C-D along A-C and reconstruct the
            # two linear triangles independently.
            triangles = (
                (points[[0, 1, 2]], values[[0, 1, 2]]),
                (points[[0, 2, 3]], values[[0, 2, 3]]),
            )
            area_0[j, i] = 0.0
            area_1[j, i] = 0.0

            for tri_points, tri_values in triangles:
                polygon_0 = _clip_polygon_by_phi(
                    tri_points, tri_values,
                    keep_positive=True, tolerance=tolerance)
                polygon_1 = _clip_polygon_by_phi(
                    tri_points, tri_values,
                    keep_positive=False, tolerance=tolerance)
                area_0[j, i] += _polygon_area(polygon_0)
                area_1[j, i] += _polygon_area(polygon_1)

                tri_crossings = _edge_zero_crossings(
                    tri_points, tri_values, tolerance)
                if len(tri_crossings) == 2:
                    segment_normal = _triangle_interface_normal(
                        tri_points, tri_values, tolerance)
                    cell_segments.append((
                        tri_crossings[0], tri_crossings[1], segment_normal))

        # Remove only roundoff-size area errors.  The two polygon areas should
        # partition the original Cartesian cell exactly to numerical precision.
        area_scale = max(cell_area[j, i], np.finfo(float).tiny)
        area_roundoff = max(
            tolerance * area_scale,
            100.0 * np.finfo(float).eps * area_scale,
        )
        if abs(area_0[j, i]) <= area_roundoff:
            area_0[j, i] = 0.0
        if abs(area_1[j, i]) <= area_roundoff:
            area_1[j, i] = 0.0

        area_sum = area_0[j, i] + area_1[j, i]
        if abs(area_sum - cell_area[j, i]) <= 100.0 * area_roundoff:
            # Force exact closure after harmless floating-point roundoff.
            area_1[j, i] = cell_area[j, i] - area_0[j, i]

        # A cell is an actual cut cell only if both materials occupy a
        # non-zero area.  This excludes interfaces lying exactly on a cell face.
        area_tolerance = area_roundoff
        if area_0[j, i] <= area_tolerance or area_1[j, i] <= area_tolerance:
            continue

        normal_sum = np.zeros(2, dtype=float)
        for p1, p2, target_normal in cell_segments:
            length = float(np.linalg.norm(p2 - p1))
            if length <= tolerance:
                continue

            segment_normal = _orient_segment_normal(
                p1, p2, target_normal, tolerance)
            segments.append([
                float(i), float(j),
                float(p1[0]), float(p1[1]),
                float(p2[0]), float(p2[1]),
                float(segment_normal[0]), float(segment_normal[1]),
                length,
            ])
            interface_length[j, i] += length
            normal_sum += length * segment_normal

        if interface_length[j, i] > tolerance:
            is_cut[j, i] = True
            normal_magnitude = float(np.linalg.norm(normal_sum))
            if normal_magnitude > tolerance:
                normal_x[j, i] = normal_sum[0] / normal_magnitude
                normal_y[j, i] = normal_sum[1] / normal_magnitude

    area_fraction_0 = area_0 / cell_area
    area_fraction_1 = area_1 / cell_area

    face_fraction_0 = face_length_0 / face_total_length
    face_fraction_1 = face_length_1 / face_total_length
    face_interface_fraction = face_interface_length / face_total_length

    segment_array = np.asarray(segments, dtype=float)
    if segment_array.size == 0:
        segment_array = np.zeros((0, 9), dtype=float)
    else:
        segment_array = segment_array.reshape((-1, 9))

    return {
        "area_0": area_0,
        "area_1": area_1,
        "area_fraction_0": area_fraction_0,
        "area_fraction_1": area_fraction_1,
        "interface_length": interface_length,
        "normal_x": normal_x,
        "normal_y": normal_y,
        "is_cut": is_cut,
        "face_length_0": face_length_0,
        "face_length_1": face_length_1,
        "face_interface_length": face_interface_length,
        "face_fraction_0": face_fraction_0,
        "face_fraction_1": face_fraction_1,
        "face_interface_fraction": face_interface_fraction,
        "face_total_length": face_total_length,
        "active_cells": active_cells,
        "segments": segment_array,
    }


def reconstruct_interface_2d(
        phi_cell, x_faces, y_faces,
        node_band_radius=DEFAULT_NODE_BAND_RADIUS, tolerance=1.0e-12):
    """Complete Part-1 reconstruction from cell-centered level set only."""
    phi_node, node_active, interface_seed_cells = compute_nodal_level_set_2d(
        phi_cell,
        x_faces,
        y_faces,
        node_band_radius=node_band_radius,
        tolerance=tolerance,
    )

    geometry = compute_subcell_geometry_2d(
        phi_cell,
        phi_node,
        node_active,
        x_faces,
        y_faces,
        tolerance=tolerance,
    )

    geometry["phi_node"] = phi_node
    geometry["node_active"] = node_active
    geometry["interface_seed_cells"] = interface_seed_cells
    geometry["node_band_radius"] = int(node_band_radius)
    return geometry


def validate_interface_reconstruction_2d(
        geometry, x_faces, y_faces, tolerance=1.0e-10, raise_on_error=True):
    """Check area closure, face-length closure, and shared-face consistency."""
    x_faces = np.asarray(x_faces, dtype=float)
    y_faces = np.asarray(y_faces, dtype=float)

    area_0 = np.asarray(geometry["area_0"], dtype=float)
    area_1 = np.asarray(geometry["area_1"], dtype=float)
    face_0 = np.asarray(geometry["face_length_0"], dtype=float)
    face_1 = np.asarray(geometry["face_length_1"], dtype=float)
    face_interface = np.asarray(
        geometry["face_interface_length"], dtype=float)

    ny, nx = area_0.shape
    if area_1.shape != (ny, nx):
        raise ValueError(
            "validate_interface_reconstruction_2d: area array shape mismatch.")
    if x_faces.shape != (nx + 1,) or y_faces.shape != (ny + 1,):
        raise ValueError(
            "validate_interface_reconstruction_2d: face arrays have wrong shape.")

    dx = np.diff(x_faces)
    dy = np.diff(y_faces)
    cell_area = dy[:, None] * dx[None, :]

    face_total = np.empty((ny, nx, 4), dtype=float)
    face_total[:, :, FACE_LEFT] = dy[:, None]
    face_total[:, :, FACE_RIGHT] = dy[:, None]
    face_total[:, :, FACE_BOTTOM] = dx[None, :]
    face_total[:, :, FACE_TOP] = dx[None, :]

    area_error = float(np.max(np.abs(area_0 + area_1 - cell_area)))
    face_closure_error = float(np.max(np.abs(
        face_0 + face_1 + face_interface - face_total)))

    shared_vertical_error = 0.0
    if nx > 1:
        shared_vertical_error = float(max(
            np.max(np.abs(
                face_0[:, :-1, FACE_RIGHT]
                - face_0[:, 1:, FACE_LEFT])),
            np.max(np.abs(
                face_1[:, :-1, FACE_RIGHT]
                - face_1[:, 1:, FACE_LEFT])),
            np.max(np.abs(
                face_interface[:, :-1, FACE_RIGHT]
                - face_interface[:, 1:, FACE_LEFT])),
        ))

    shared_horizontal_error = 0.0
    if ny > 1:
        shared_horizontal_error = float(max(
            np.max(np.abs(
                face_0[:-1, :, FACE_TOP]
                - face_0[1:, :, FACE_BOTTOM])),
            np.max(np.abs(
                face_1[:-1, :, FACE_TOP]
                - face_1[1:, :, FACE_BOTTOM])),
            np.max(np.abs(
                face_interface[:-1, :, FACE_TOP]
                - face_interface[1:, :, FACE_BOTTOM])),
        ))

    fraction_min = float(min(
        np.min(geometry["area_fraction_0"]),
        np.min(geometry["area_fraction_1"]),
        np.min(geometry["face_fraction_0"]),
        np.min(geometry["face_fraction_1"]),
        np.min(geometry["face_interface_fraction"]),
    ))
    fraction_max = float(max(
        np.max(geometry["area_fraction_0"]),
        np.max(geometry["area_fraction_1"]),
        np.max(geometry["face_fraction_0"]),
        np.max(geometry["face_fraction_1"]),
        np.max(geometry["face_interface_fraction"]),
    ))

    node_active = geometry.get("node_active")
    if node_active is None:
        active_node_count = -1
        total_node_count = -1
    else:
        node_active = np.asarray(node_active, dtype=bool)
        active_node_count = int(np.count_nonzero(node_active))
        total_node_count = int(node_active.size)

    checks = {
        "maximum_cell_area_error": area_error,
        "maximum_face_length_error": face_closure_error,
        "maximum_vertical_shared_face_error": shared_vertical_error,
        "maximum_horizontal_shared_face_error": shared_horizontal_error,
        "minimum_fraction": fraction_min,
        "maximum_fraction": fraction_max,
        "active_node_count": active_node_count,
        "total_node_count": total_node_count,
        "cut_cell_count": int(np.count_nonzero(geometry["is_cut"])),
        "segment_count": int(geometry["segments"].shape[0]),
    }

    length_scale = max(
        float(np.max(dx)) if dx.size else 0.0,
        float(np.max(dy)) if dy.size else 0.0,
        np.finfo(float).tiny,
    )
    area_scale = max(
        float(np.max(cell_area)) if cell_area.size else 0.0,
        np.finfo(float).tiny,
    )
    length_error_limit = max(
        float(tolerance) * length_scale,
        100.0 * np.finfo(float).eps * length_scale,
    )
    area_error_limit = max(
        float(tolerance) * area_scale,
        100.0 * np.finfo(float).eps * area_scale,
    )

    valid = (
        area_error <= area_error_limit
        and face_closure_error <= length_error_limit
        and shared_vertical_error <= length_error_limit
        and shared_horizontal_error <= length_error_limit
        and fraction_min >= -float(tolerance)
        and fraction_max <= 1.0 + float(tolerance)
    )
    checks["valid"] = bool(valid)

    if raise_on_error and not valid:
        raise RuntimeError(
            "validate_interface_reconstruction_2d: geometry consistency check failed: "
            f"{checks}")

    return checks


def _find_interface_seed_cells(phi_cell, tolerance):
    """Mark cells adjacent to the zero level set using cell-center values."""
    ny, nx = phi_cell.shape
    seed = np.abs(phi_cell) <= tolerance

    if nx > 1:
        cross_x = phi_cell[:, :-1] * phi_cell[:, 1:] < 0.0
        seed[:, :-1] |= cross_x
        seed[:, 1:] |= cross_x

    if ny > 1:
        cross_y = phi_cell[:-1, :] * phi_cell[1:, :] < 0.0
        seed[:-1, :] |= cross_y
        seed[1:, :] |= cross_y

    return seed


def _cell_mask_to_node_mask(cell_mask):
    """Mark the four corner nodes of every True cell."""
    cell_mask = np.asarray(cell_mask, dtype=bool)
    ny, nx = cell_mask.shape
    node_mask = np.zeros((ny + 1, nx + 1), dtype=bool)
    node_mask[:-1, :-1] |= cell_mask
    node_mask[:-1, 1:] |= cell_mask
    node_mask[1:, :-1] |= cell_mask
    node_mask[1:, 1:] |= cell_mask
    return node_mask


def _expand_node_mask(seed_nodes, radius):
    """Expand node mask by a square index radius (Chebyshev distance)."""
    seed_nodes = np.asarray(seed_nodes, dtype=bool)
    radius = int(radius)
    if radius == 0 or not np.any(seed_nodes):
        return seed_nodes.copy()

    ny_nodes, nx_nodes = seed_nodes.shape
    active = np.zeros_like(seed_nodes)
    for j, i in np.argwhere(seed_nodes):
        j0 = max(0, j - radius)
        j1 = min(ny_nodes, j + radius + 1)
        i0 = max(0, i - radius)
        i1 = min(nx_nodes, i + radius + 1)
        active[j0:j1, i0:i1] = True
    return active


def _axis_pair(cells, coordinate):
    """Return two cell-center indices and interpolation/extrapolation weight."""
    cells = np.asarray(cells, dtype=float)
    n = cells.size
    if n == 0:
        raise ValueError("_axis_pair: at least one cell center is required.")
    if n == 1:
        return 0, 0, 0.0

    upper = int(np.searchsorted(cells, coordinate, side="right"))
    if upper <= 0:
        lower = 0
        upper = 1
    elif upper >= n:
        lower = n - 2
        upper = n - 1
    else:
        lower = upper - 1

    denominator = cells[upper] - cells[lower]
    if denominator <= 0.0:
        raise ValueError("_axis_pair: cell centers must be strictly increasing.")
    weight = (coordinate - cells[lower]) / denominator
    return lower, upper, float(weight)


def _bilinear_value_from_cell_centers(
        phi_cell, x_cells, y_cells, x_node, y_node):
    """Bilinear interpolation/extrapolation from cell centers to one node."""
    i0, i1, tx = _axis_pair(x_cells, x_node)
    j0, j1, ty = _axis_pair(y_cells, y_node)

    if i0 == i1:
        lower_value = phi_cell[j0, i0]
        upper_value = phi_cell[j1, i0]
    else:
        lower_value = (
            (1.0 - tx) * phi_cell[j0, i0]
            + tx * phi_cell[j0, i1]
        )
        upper_value = (
            (1.0 - tx) * phi_cell[j1, i0]
            + tx * phi_cell[j1, i1]
        )

    if j0 == j1:
        return float(lower_value)

    return float((1.0 - ty) * lower_value + ty * upper_value)


def _edge_sub_lengths(phi0, phi1, total_length, tolerance):
    """Material-0, material-1, and coincident-interface lengths on one edge."""
    zero0 = abs(phi0) <= tolerance
    zero1 = abs(phi1) <= tolerance

    if zero0 and zero1:
        return 0.0, 0.0, float(total_length)

    if zero0:
        if phi1 > 0.0:
            return float(total_length), 0.0, 0.0
        return 0.0, float(total_length), 0.0

    if zero1:
        if phi0 > 0.0:
            return float(total_length), 0.0, 0.0
        return 0.0, float(total_length), 0.0

    if phi0 * phi1 < 0.0:
        alpha = phi0 / (phi0 - phi1)
        alpha = min(max(float(alpha), 0.0), 1.0)
        if phi0 > 0.0:
            length_0 = alpha * total_length
        else:
            length_0 = (1.0 - alpha) * total_length
        length_1 = total_length - length_0
        return float(length_0), float(length_1), 0.0

    if phi0 > 0.0:
        return float(total_length), 0.0, 0.0
    return 0.0, float(total_length), 0.0


def _clip_polygon_by_phi(points, values, keep_positive, tolerance):
    """Clip a polygon using linearly interpolated phi values on its edges."""
    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float)
    output_points = []
    number_of_points = points.shape[0]

    for k in range(number_of_points):
        current_point = points[k]
        next_point = points[(k + 1) % number_of_points]
        current_phi = values[k]
        next_phi = values[(k + 1) % number_of_points]

        if keep_positive:
            current_inside = current_phi >= -tolerance
            next_inside = next_phi >= -tolerance
        else:
            current_inside = current_phi <= tolerance
            next_inside = next_phi <= tolerance

        if current_inside:
            output_points.append(current_point.copy())

        if current_inside != next_inside:
            output_points.append(_linear_zero_point(
                current_point, next_point,
                current_phi, next_phi, tolerance))

    if not output_points:
        return np.zeros((0, 2), dtype=float)

    return _remove_duplicate_neighbor_points(
        np.asarray(output_points, dtype=float), tolerance)


def _edge_zero_crossings(points, values, tolerance):
    """Find unique phi=0 points on the perimeter of one polygon."""
    crossings = []
    number_of_points = points.shape[0]

    for k in range(number_of_points):
        p0 = points[k]
        p1 = points[(k + 1) % number_of_points]
        phi0 = values[k]
        phi1 = values[(k + 1) % number_of_points]

        zero0 = abs(phi0) <= tolerance
        zero1 = abs(phi1) <= tolerance

        if zero0 and zero1:
            _append_unique_point(crossings, p0, tolerance)
            _append_unique_point(crossings, p1, tolerance)
        elif zero0:
            _append_unique_point(crossings, p0, tolerance)
        elif zero1:
            _append_unique_point(crossings, p1, tolerance)
        elif phi0 * phi1 < 0.0:
            _append_unique_point(
                crossings,
                _linear_zero_point(p0, p1, phi0, phi1, tolerance),
                tolerance,
            )

    return crossings


def _linear_zero_point(p0, p1, phi0, phi1, tolerance):
    """Linear interpolation of phi=0 along one edge."""
    denominator = phi0 - phi1
    if abs(denominator) <= tolerance:
        return 0.5 * (p0 + p1)

    alpha = phi0 / denominator
    alpha = min(max(float(alpha), 0.0), 1.0)
    return p0 + alpha * (p1 - p0)


def _polygon_area(points):
    """Shoelace area in local coordinates to avoid cancellation on small cells."""
    points = np.asarray(points, dtype=float)
    if points.shape[0] < 3:
        return 0.0

    local_points = points - points[0]
    x = local_points[:, 0]
    y = local_points[:, 1]
    return 0.5 * abs(
        np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _cell_interface_normal(values, dx, dy, tolerance):
    """Normal from material 0 (phi>=0) to material 1 (phi<0)."""
    phi_a, phi_b, phi_c, phi_d = values
    dphi_dx = 0.5 * ((phi_b - phi_a) + (phi_c - phi_d)) / dx
    dphi_dy = 0.5 * ((phi_d - phi_a) + (phi_c - phi_b)) / dy
    gradient = np.array([dphi_dx, dphi_dy], dtype=float)
    magnitude = float(np.linalg.norm(gradient))
    if magnitude <= tolerance:
        return np.zeros(2, dtype=float)
    return -gradient / magnitude


def _triangle_interface_normal(points, values, tolerance):
    """Exact normal of linearly interpolated phi inside one triangle."""
    matrix = np.column_stack((points[:, 0], points[:, 1], np.ones(3)))
    try:
        coefficients = np.linalg.solve(matrix, values)
    except np.linalg.LinAlgError:
        return np.zeros(2, dtype=float)

    gradient = coefficients[:2]
    magnitude = float(np.linalg.norm(gradient))
    if magnitude <= tolerance:
        return np.zeros(2, dtype=float)
    return -gradient / magnitude


def _orient_segment_normal(p1, p2, target_normal, tolerance):
    """Choose segment normal orientation to agree with -grad(phi)."""
    tangent = np.asarray(p2, dtype=float) - np.asarray(p1, dtype=float)
    length = float(np.linalg.norm(tangent))
    if length <= tolerance:
        return np.zeros(2, dtype=float)

    normal = np.array([tangent[1], -tangent[0]], dtype=float) / length
    target_normal = np.asarray(target_normal, dtype=float)
    target_magnitude = float(np.linalg.norm(target_normal))

    if target_magnitude > tolerance and np.dot(normal, target_normal) < 0.0:
        normal = -normal
    return normal


def _append_unique_point(points, new_point, tolerance):
    """Append new_point only if it is not already present."""
    new_point = np.asarray(new_point, dtype=float)
    for point in points:
        if np.linalg.norm(point - new_point) <= tolerance:
            return
    points.append(new_point.copy())


def _remove_duplicate_neighbor_points(points, tolerance):
    """Remove repeated neighboring polygon vertices."""
    if points.shape[0] <= 1:
        return points

    cleaned = [points[0]]
    for point in points[1:]:
        if np.linalg.norm(point - cleaned[-1]) > tolerance:
            cleaned.append(point)

    if len(cleaned) > 1 and np.linalg.norm(cleaned[0] - cleaned[-1]) <= tolerance:
        cleaned = cleaned[:-1]

    return np.asarray(cleaned, dtype=float)
