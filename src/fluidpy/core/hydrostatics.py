"""
Hydrostatic pressure calculations for FluidPy.

All dimensional quantities use SI units.
Depth is measured positively downwards.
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
    ATMOSPHERIC_PRESSURE,
    WATER_DENSITY,
)


def hydrostatic_pressure(
    depth: ArrayLike,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate hydrostatic gauge pressure in Pa.

    p = rho * g * h

    Parameters
    ----------
    depth : ArrayLike
        Depth below the fluid surface in m.
    density : ArrayLike
        Fluid density in kg/m³.
    gravity : ArrayLike
        Gravitational acceleration in m/s².
    """

    depth = validate_non_negative(depth, "Depth")
    density = validate_positive(density, "Density")
    gravity = validate_positive(gravity, "Gravity")

    return format_output(density * gravity * depth)


def absolute_pressure(
    depth: ArrayLike,
    density: ArrayLike = WATER_DENSITY,
    surface_pressure: ArrayLike = ATMOSPHERIC_PRESSURE,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate absolute hydrostatic pressure in Pa.

    p_abs = p_surface + rho * g * h

    Surface pressure must be absolute pressure.
    """

    surface_pressure = validate_non_negative(surface_pressure, "Surface pressure")

    gauge_pressure = hydrostatic_pressure(depth, density, gravity)

    return format_output(surface_pressure + gauge_pressure)


def pressure_head(
    pressure: ArrayLike,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate pressure head in metres.

    H = p / (rho * g)

    Pressure is a signed gauge pressure in Pa.
    """

    pressure = as_float_array(pressure, "Pressure")

    density = validate_positive(density, "Density")

    gravity = validate_positive(gravity, "Gravity")

    return format_output(pressure / (density * gravity))


def hydrostatic_depth(
    pressure: ArrayLike,
    density: ArrayLike = WATER_DENSITY,
    surface_pressure: ArrayLike = ATMOSPHERIC_PRESSURE,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate depth below the fluid surface in m.

    h = (p_abs - p_surface) / (rho * g)

    Both pressures must be absolute and in Pa.
    """

    pressure = validate_non_negative(pressure, "Pressure")

    surface_pressure = validate_non_negative(surface_pressure, "Surface pressure")

    difference = pressure - surface_pressure

    if np.any(difference < 0):
        raise ValueError(
            "Pressure cannot be below surface pressure for a submerged depth."
        )

    return pressure_head(difference, density, gravity)


def pressure_difference(
    depth_1: ArrayLike,
    depth_2: ArrayLike,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate signed pressure difference in Pa.

    delta_p = rho * g * (h2 - h1)
    """

    depth_1 = validate_non_negative(depth_1, "Depth 1")

    depth_2 = validate_non_negative(depth_2, "Depth 2")

    density = validate_positive(density, "Density")

    gravity = validate_positive(gravity, "Gravity")

    return format_output(density * gravity * (depth_2 - depth_1))


def stratified_pressure(
    depth: ArrayLike,
    density: ArrayLike,
    surface_pressure: float = 0.0,
    gravity: float = ENGINEERING_GRAVITY,
) -> np.ndarray:
    """
    Calculate pressure in a variable-density fluid.

    p(h) = p_surface + integral(rho * g * dh)

    Uses cumulative trapezoidal integration.

    Parameters
    ----------
    depth : ArrayLike
        One-dimensional depth coordinates in m.
        Must start at zero and increase strictly.
    density : ArrayLike
        Density at each depth in kg/m³.
    surface_pressure : float
        Pressure at depth zero in Pa.
        Default zero returns gauge pressure.
    gravity : float
        Constant gravitational acceleration.

    Returns
    -------
    numpy.ndarray
        Pressure at every supplied depth in Pa.
    """

    depth = validate_non_negative(depth, "Depth")

    density = validate_positive(density, "Density")

    surface_pressure = validate_non_negative(surface_pressure, "Surface pressure")

    gravity = validate_positive(gravity, "Gravity")

    if surface_pressure.ndim != 0:
        raise ValueError("Surface pressure must be scalar.")

    if gravity.ndim != 0:
        raise ValueError("Gravity must be scalar.")

    if depth.ndim != 1 or density.ndim != 1:
        raise ValueError("Depth and density must be 1D arrays.")

    if depth.size < 2:
        raise ValueError("At least two depth points are required.")

    if depth.shape != density.shape:
        raise ValueError("Depth and density must have equal shapes.")

    if depth[0] != 0:
        raise ValueError("Depth must start at zero.")

    dh = np.diff(depth)

    if np.any(dh <= 0):
        raise ValueError("Depth must increase strictly.")

    average_density = (density[:-1] + density[1:]) / 2

    pressure_increments = average_density * gravity * dh

    pressure = float(surface_pressure) + np.concatenate(
        (
            [0.0],
            np.cumsum(pressure_increments),
        )
    )

    return pressure
