"""
Hydrostatic force and centre of pressure calculations.

All dimensional quantities use SI units.

Depth is positive downwards.
Inclination angles are measured from the horizontal
and supplied in degrees.

Analytical gate calculations assume fully submerged
plane surfaces and constant fluid density.
"""

from ._dependencies import np
from numpy.typing import ArrayLike

from ._validation import (
    as_float_array,
    validate_positive,
    validate_non_negative,
    format_output,
)

from .constants import (
    ENGINEERING_GRAVITY,
    WATER_DENSITY,
)

from .hydrostatics import hydrostatic_pressure


def _inclination_sine(
    angle: ArrayLike,
) -> np.ndarray:
    """Validate inclination and return its sine."""

    angle = as_float_array(angle, "Angle")

    if np.any((angle < 0) | (angle > 90)):
        raise ValueError("Angle must be between 0 and 90 degrees.")

    return np.sin(np.deg2rad(angle))


def hydrostatic_force(
    area: ArrayLike,
    centroid_depth: ArrayLike,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate resultant hydrostatic force in N.

    F = rho * g * h_c * A

    Area in m².
    Centroid depth in m.
    """

    area = validate_positive(area, "Area")

    pressure = hydrostatic_pressure(
        centroid_depth,
        density,
        gravity,
    )

    return format_output(pressure * area)


def centre_of_pressure(
    area: ArrayLike,
    centroid_depth: ArrayLike,
    second_moment: ArrayLike,
    angle: ArrayLike = 90.0,
) -> float | np.ndarray:
    """
    Calculate vertical centre of pressure depth in m.

    h_cp = h_c + I_G * sin(theta)^2 / (A * h_c)

    Second moment of area in m^4.
    """

    area = validate_positive(area, "Area")

    hc = validate_positive(centroid_depth, "Centroid depth")

    inertia = validate_non_negative(second_moment, "Second moment of area")

    sin_theta = _inclination_sine(angle)

    result = hc + (inertia * sin_theta**2) / (area * hc)

    return format_output(result)


def rectangular_gate_force(
    width: ArrayLike,
    length: ArrayLike,
    top_depth: ArrayLike = 0.0,
    angle: ArrayLike = 90.0,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate hydrostatic force on a rectangular gate.

    Width is parallel to the free surface.
    Length is measured along the inclined gate.
    Top depth is the vertical depth of its upper edge.
    """

    width = validate_positive(width, "Width")
    length = validate_positive(length, "Length")

    top_depth = validate_non_negative(top_depth, "Top depth")

    sin_theta = _inclination_sine(angle)

    area = width * length

    hc = top_depth + (length * sin_theta / 2)

    return hydrostatic_force(area, hc, density, gravity)


def rectangular_gate_centre_of_pressure(
    width: ArrayLike,
    length: ArrayLike,
    top_depth: ArrayLike = 0.0,
    angle: ArrayLike = 90.0,
) -> float | np.ndarray:
    """
    Calculate vertical centre of pressure depth
    for a fully submerged rectangular gate.
    """

    width = validate_positive(width, "Width")
    length = validate_positive(length, "Length")

    top_depth = validate_non_negative(top_depth, "Top depth")

    sin_theta = _inclination_sine(angle)

    area = width * length

    hc = top_depth + (length * sin_theta / 2)

    inertia = width * length**3 / 12

    return centre_of_pressure(area, hc, inertia, angle)


def _validate_circular_gate(
    radius: ArrayLike,
    centre_depth: ArrayLike,
    angle: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate a fully submerged circular gate."""

    radius = validate_positive(radius, "Radius")

    hc = validate_non_negative(centre_depth, "Centre depth")

    sin_theta = _inclination_sine(angle)

    if np.any(hc < radius * sin_theta):
        raise ValueError("Circular gate must be fully submerged.")

    return radius, hc


def circular_gate_force(
    radius: ArrayLike,
    centre_depth: ArrayLike,
    angle: ArrayLike = 90.0,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate force on a fully submerged circular gate.
    """

    radius, hc = _validate_circular_gate(radius, centre_depth, angle)

    area = np.pi * radius**2

    hc, _ = np.broadcast_arrays(hc, _inclination_sine(angle))

    return hydrostatic_force(area, hc, density, gravity)


def circular_gate_centre_of_pressure(
    radius: ArrayLike,
    centre_depth: ArrayLike,
    angle: ArrayLike = 90.0,
) -> float | np.ndarray:
    """
    Calculate vertical centre of pressure depth
    for a fully submerged circular gate.
    """

    radius, hc = _validate_circular_gate(radius, centre_depth, angle)

    area = np.pi * radius**2

    inertia = np.pi * radius**4 / 4

    return centre_of_pressure(area, hc, inertia, angle)


def hydrostatic_moment(
    force: ArrayLike,
    lever_arm: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate signed moment in N.m.

    M = F * d

    Lever arm is the perpendicular distance
    from the axis to the force's line of action.

    Its sign defines the moment direction.
    """

    force = validate_non_negative(force, "Force")

    lever_arm = as_float_array(lever_arm, "Lever arm")

    return format_output(force * lever_arm)


def _validate_pressure_profile(
    coordinate: ArrayLike,
    pressure: ArrayLike,
    width: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate a sampled plane-surface pressure profile.

    Coordinate is distance along the surface.
    Width is perpendicular to that coordinate
    within the plane of the surface.
    """

    coordinate = as_float_array(coordinate, "Coordinate")

    pressure = validate_non_negative(pressure, "Pressure")

    width = validate_non_negative(width, "Width")

    if coordinate.ndim != 1:
        raise ValueError("Coordinate must be a 1D array.")

    if coordinate.size < 2:
        raise ValueError("At least two points are required.")

    if pressure.shape != coordinate.shape:
        raise ValueError("Pressure and coordinate must have equal shapes.")

    if width.ndim != 0:
        if width.shape != coordinate.shape:
            raise ValueError(
                "Width must be scalar or have the same shape as coordinate."
            )

    if np.any(np.diff(coordinate) <= 0):
        raise ValueError("Coordinate must increase strictly.")

    load_per_length = pressure * width

    return coordinate, load_per_length


def _trapezoidal_integral(
    coordinate: np.ndarray,
    values: np.ndarray,
) -> float:
    """Integrate sampled values using trapezoids."""

    intervals = np.diff(coordinate)

    averages = (values[:-1] + values[1:]) / 2

    return float(np.sum(averages * intervals))


def integrated_pressure_force(
    coordinate: ArrayLike,
    pressure: ArrayLike,
    width: ArrayLike = 1.0,
) -> float:
    """
    Numerically integrate pressure over a plane.

    F = integral(p * b * ds)

    Coordinate in m.
    Pressure in Pa.
    Width in m.

    Returns force in N.
    """

    coordinate, load = _validate_pressure_profile(coordinate, pressure, width)

    return _trapezoidal_integral(coordinate, load)


def integrated_centre_of_pressure(
    coordinate: ArrayLike,
    pressure: ArrayLike,
    width: ArrayLike = 1.0,
) -> float:
    """
    Calculate centre of pressure along a surface.

    s_cp = integral(s * p * b * ds) / F

    Returns the position in the supplied
    coordinate system, not necessarily vertical depth.
    """

    coordinate, load = _validate_pressure_profile(coordinate, pressure, width)

    force = _trapezoidal_integral(coordinate, load)

    if force <= 0:
        raise ValueError("Resultant force must be positive.")

    moment = _trapezoidal_integral(
        coordinate,
        coordinate * load,
    )

    return moment / force


def buoyancy_force(
    displaced_volume: ArrayLike,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate upward buoyancy force in N.

    F_B = rho * g * V

    Displaced volume in m³.
    """

    volume = validate_non_negative(displaced_volume, "Displaced volume")

    density = validate_positive(density, "Density")

    gravity = validate_positive(gravity, "Gravity")

    return format_output(density * gravity * volume)
