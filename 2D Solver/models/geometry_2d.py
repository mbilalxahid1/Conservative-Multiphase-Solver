"""Simple 2D geometric entities for initial-condition assignment.

This module intentionally contains geometry only.  It does not solve the
Euler or level-set equations.

Supported geometric entities for this development stage:
    Circle : center_x, center_y, radius
    Square : center_x, center_y, side_length
    MultiCircle : circles=[{center_x, center_y, radius}, ...], common state

The signed-distance convention follows M2C's geometric initializers:
    distance < 0 : point is inside the geometric entity
    distance = 0 : point is on the boundary
    distance > 0 : point is outside the geometric entity
"""

import numpy as np


def _geometry_type(geometry):
    geometry_type = str(geometry.get("type", "")).strip().lower()
    aliases = {
        "circle": "circle",
        "circular": "circle",
        "square": "square",
        "multicircle": "multicircle",
        "circles": "multicircle",
    }
    if geometry_type not in aliases:
        raise ValueError(
            "geometry_2d: geometry type must be 'Circle', 'Square', "
            "or 'MultiCircle'.")
    return aliases[geometry_type]


def validate_geometry_2d(geometry):
    """Validate one geometry dictionary and return its normalized type."""
    if not isinstance(geometry, dict):
        raise ValueError("geometry_2d: geometry must be a dictionary.")

    geometry_type = _geometry_type(geometry)

    if geometry_type == "multicircle":
        circles = geometry.get("circles")
        if not isinstance(circles, (list, tuple)) or len(circles) < 2:
            raise ValueError(
                "geometry_2d: MultiCircle requires at least two circles.")
        for circle in circles:
            if not isinstance(circle, dict):
                raise ValueError("geometry_2d: each circle must be a dictionary.")
            if _geometry_type(circle) != "circle":
                raise ValueError("geometry_2d: MultiCircle accepts Circle members only.")
            if "state" in circle:
                raise ValueError(
                    "geometry_2d: MultiCircle uses one shared state at the parent; "
                    "circle-level states are not supported.")
            validate_geometry_2d(circle)
        state = geometry.get("state")
        if state is not None:
            _validate_geometry_state_2d(state)
        return geometry_type

    if "center_x" not in geometry or "center_y" not in geometry:
        raise ValueError(
            "geometry_2d: geometry requires center_x and center_y.")

    center_x = float(geometry["center_x"])
    center_y = float(geometry["center_y"])
    if not np.isfinite(center_x) or not np.isfinite(center_y):
        raise ValueError("geometry_2d: geometry center must be finite.")

    if geometry_type == "circle":
        if "radius" not in geometry:
            raise ValueError("geometry_2d: Circle requires radius.")
        radius = float(geometry["radius"])
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("geometry_2d: Circle radius must be positive.")

    elif geometry_type == "square":
        if "side_length" not in geometry:
            raise ValueError("geometry_2d: Square requires side_length.")
        side_length = float(geometry["side_length"])
        if not np.isfinite(side_length) or side_length <= 0.0:
            raise ValueError(
                "geometry_2d: Square side_length must be positive.")

    state = geometry.get("state", None)
    if state is not None:
        _validate_geometry_state_2d(state)

    return geometry_type


def _validate_geometry_state_2d(state):
    """Validate the common material state for one or several geometric shapes."""
    if not isinstance(state, dict):
        raise ValueError("geometry_2d: geometry state must be a dictionary.")
    required = ("material_id", "rho", "u", "v", "p")
    missing = [key for key in required if key not in state]
    if missing:
        raise ValueError(
            "geometry_2d: geometry state is missing: " + ", ".join(missing))


def signed_distance_2d(x, y, geometry):
    """Return signed distance to a Circle, Square, or union of circles.

    For MultiCircle use the minimum of the member signed distances, so a
    *single* material-1 level set represents all initially disconnected gas
    bubbles. This is a level-set union, not an additional material interface.
    x and y may be scalars or NumPy arrays with broadcast-compatible shapes.
    """
    geometry_type = validate_geometry_2d(geometry)

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if geometry_type == "multicircle":
        distances = [
            np.hypot(x - float(circle["center_x"]),
                     y - float(circle["center_y"])) - float(circle["radius"])
            for circle in geometry["circles"]
        ]
        return np.minimum.reduce(distances)

    center_x = float(geometry["center_x"])
    center_y = float(geometry["center_y"])

    if geometry_type == "circle":
        radius = float(geometry["radius"])
        return np.hypot(x - center_x, y - center_y) - radius

    half_width = 0.5 * float(geometry["side_length"])
    qx = np.abs(x - center_x) - half_width
    qy = np.abs(y - center_y) - half_width

    outside_x = np.maximum(qx, 0.0)
    outside_y = np.maximum(qy, 0.0)
    outside_distance = np.hypot(outside_x, outside_y)
    inside_distance = np.minimum(np.maximum(qx, qy), 0.0)
    return outside_distance + inside_distance


def point_in_geometry_2d(x, y, geometry):
    """Return True where a point lies strictly inside the geometry.

    Using '< 0' is deliberate: it matches the material-ID convention used by
    the level-set initializer and M2C's interior geometric initialization.
    """
    inside = signed_distance_2d(x, y, geometry) < 0.0
    if np.ndim(inside) == 0:
        return bool(inside)
    return inside


def get_initial_geometry(cfg):
    """Return the enabled initial geometry dictionary, or None."""
    initial_condition = cfg.get("initial_condition", {})
    geometry = initial_condition.get("geometry", None)

    if geometry is None:
        return None
    if not isinstance(geometry, dict):
        raise ValueError(
            "geometry_2d: initial_condition.geometry must be a dictionary.")
    if not bool(geometry.get("enabled", True)):
        return None

    validate_geometry_2d(geometry)
    if "state" not in geometry:
        raise ValueError(
            "geometry_2d: enabled initial geometry requires a state block.")
    return geometry


def _point_in_state_region_2d(x, y, region):
    """Return True when a point lies in an axis-aligned Rectangle state region.

    State regions only override the primitive initial state.  They do not
    create a material interface or a level set.  This is useful for a shock
    discontinuity inside one material, e.g. shocked/unshocked water.
    """
    if not isinstance(region, dict):
        raise ValueError("geometry_2d: each state_region must be a dictionary.")
    region_type = str(region.get("type", "Rectangle")).strip().lower()
    if region_type not in ("rectangle", "rect"):
        raise ValueError("geometry_2d: state_region type must be 'Rectangle'.")

    required = ("x_min", "x_max", "y_min", "y_max", "state")
    missing = [key for key in required if key not in region]
    if missing:
        raise ValueError(
            "geometry_2d: state_region is missing: " + ", ".join(missing))

    x_min = float(region["x_min"]); x_max = float(region["x_max"])
    y_min = float(region["y_min"]); y_max = float(region["y_max"])
    if x_max < x_min or y_max < y_min:
        raise ValueError("geometry_2d: invalid state_region bounds.")

    state = region["state"]
    if not isinstance(state, dict):
        raise ValueError("geometry_2d: state_region state must be a dictionary.")
    required_state = ("material_id", "rho", "u", "v", "p")
    missing_state = [key for key in required_state if key not in state]
    if missing_state:
        raise ValueError(
            "geometry_2d: state_region state is missing: "
            + ", ".join(missing_state))

    return (x >= x_min and x <= x_max and y >= y_min and y <= y_max)


def initial_state_at_point_2d(x, y, cfg):
    """Return the prescribed primitive state at one initial cell center.

    MultiCircle assigns the same material-1 state in every bubble; each
    disconnected bubble is part of the same material, not a new material ID.
    Priority is deliberately simple:
      1. default_state,
      2. optional same-material state_regions,
      3. material geometry state (highest priority).

    The state_regions do not affect phi/material IDs.  Therefore a planar shock
    in water can coexist with a circular air/water material interface.
    """
    initial_condition = cfg["initial_condition"]
    state = initial_condition["default_state"]

    regions = initial_condition.get("state_regions", [])
    if regions is None:
        regions = []
    if not isinstance(regions, list):
        raise ValueError(
            "geometry_2d: initial_condition.state_regions must be a list.")
    for region in regions:
        if _point_in_state_region_2d(x, y, region):
            state = region["state"]

    geometry = get_initial_geometry(cfg)
    if geometry is not None and point_in_geometry_2d(x, y, geometry):
        return geometry["state"]
    return state
