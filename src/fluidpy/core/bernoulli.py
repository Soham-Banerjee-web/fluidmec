"""
Bernoulli equation and mechanical energy conservation.

Assumptions:
    - Steady flow
    - Incompressible fluid
    - Constant density
    - No dissipative energy losses
    - No external shaft work

All dimensional quantities use SI units.
Elevation is positive upwards.
Pressure values must use a consistent reference.
"""

import numpy as np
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

from .hydrostatics import pressure_head


def velocity_head(
    velocity: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate kinetic energy head in metres.

    H_v = U² / (2g)
    """

    velocity = as_float_array(velocity, "Velocity")
    gravity = validate_positive(gravity, "Gravity")

    return format_output(velocity**2 / (2 * gravity))


def piezometric_head(
    pressure: ArrayLike,
    elevation: ArrayLike = 0.0,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate piezometric head in metres.

    H_p = p / (rho * g) + z
    """

    elevation = as_float_array(elevation, "Elevation")

    head = pressure_head(pressure, density, gravity)

    return format_output(head + elevation)


def total_energy_head(
    pressure: ArrayLike,
    velocity: ArrayLike,
    elevation: ArrayLike = 0.0,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate total mechanical energy head in metres.

    H = p / (rho * g) + U² / (2g) + z
    """

    hydraulic_head = piezometric_head(
        pressure,
        elevation,
        density,
        gravity,
    )

    kinetic_head = velocity_head(velocity, gravity)

    return format_output(hydraulic_head + kinetic_head)


def dynamic_pressure(
    velocity: ArrayLike,
    density: ArrayLike = WATER_DENSITY,
) -> float | np.ndarray:
    """
    Calculate dynamic pressure in Pa.

    q = 0.5 * rho * U²
    """

    velocity = as_float_array(velocity, "Velocity")

    density = validate_positive(density, "Density")

    return format_output(0.5 * density * velocity**2)


def stagnation_pressure(
    pressure: ArrayLike,
    velocity: ArrayLike,
    density: ArrayLike = WATER_DENSITY,
) -> float | np.ndarray:
    """
    Calculate ideal incompressible stagnation pressure.

    p0 = p + 0.5 * rho * U²

    Assumes no elevation change or energy loss.
    Returns pressure in Pa.
    """

    pressure = as_float_array(pressure, "Pressure")

    q = dynamic_pressure(velocity, density)

    return format_output(pressure + q)


def bernoulli_pressure(
    pressure_1: ArrayLike,
    velocity_1: ArrayLike,
    velocity_2: ArrayLike,
    elevation_1: ArrayLike = 0.0,
    elevation_2: ArrayLike = 0.0,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Solve Bernoulli's equation for pressure at point 2.

    p2 = p1 + rho/2 * (U1² - U2²)
            + rho*g*(z1 - z2)

    Returns pressure in Pa using the same
    pressure reference as pressure_1.
    """

    p1 = as_float_array(pressure_1, "Pressure 1")

    u1 = as_float_array(velocity_1, "Velocity 1")

    u2 = as_float_array(velocity_2, "Velocity 2")

    z1 = as_float_array(elevation_1, "Elevation 1")

    z2 = as_float_array(elevation_2, "Elevation 2")

    rho = validate_positive(density, "Density")

    g = validate_positive(gravity, "Gravity")

    result = p1 + 0.5 * rho * (u1**2 - u2**2) + rho * g * (z1 - z2)

    return format_output(result)


def bernoulli_velocity(
    pressure_1: ArrayLike,
    pressure_2: ArrayLike,
    velocity_1: ArrayLike = 0.0,
    elevation_1: ArrayLike = 0.0,
    elevation_2: ArrayLike = 0.0,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Solve Bernoulli's equation for speed at point 2.

    U2 = sqrt(
        U1² + 2*(p1-p2)/rho + 2*g*(z1-z2)
    )

    Returns non-negative speed in m/s.
    Raises ValueError for inconsistent energy conditions.
    """

    p1 = as_float_array(pressure_1, "Pressure 1")

    p2 = as_float_array(pressure_2, "Pressure 2")

    u1 = as_float_array(velocity_1, "Velocity 1")

    z1 = as_float_array(elevation_1, "Elevation 1")

    z2 = as_float_array(elevation_2, "Elevation 2")

    rho = validate_positive(density, "Density")

    g = validate_positive(gravity, "Gravity")

    kinetic = u1**2

    pressure_term = 2 * (p1 - p2) / rho

    elevation_term = 2 * g * (z1 - z2)

    radicand = kinetic + pressure_term + elevation_term

    # Allow tiny negative values caused by
    # floating-point cancellation.

    scale = np.abs(kinetic) + np.abs(pressure_term) + np.abs(elevation_term)

    tolerance = 32 * np.finfo(float).eps * scale

    if np.any(radicand < -tolerance):
        raise ValueError("Bernoulli conditions produce a negative squared velocity.")

    radicand = np.maximum(radicand, 0.0)

    return format_output(np.sqrt(radicand))


def torricelli_velocity(
    head: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate ideal reservoir efflux speed.

    U = sqrt(2 * g * h)

    Head in m.
    Returns speed in m/s.
    """

    head = validate_non_negative(head, "Head")

    gravity = validate_positive(gravity, "Gravity")

    return format_output(np.sqrt(2 * gravity * head))


def ideal_discharge(
    area: ArrayLike,
    head: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate theoretical reservoir discharge.

    Q = A * sqrt(2 * g * h)

    Area in m².
    Head in m.
    Returns discharge in m³/s.
    """

    area = validate_positive(area, "Area")

    velocity = torricelli_velocity(head, gravity)

    return format_output(area * velocity)


def bernoulli_residual(
    pressure_1: ArrayLike,
    velocity_1: ArrayLike,
    pressure_2: ArrayLike,
    velocity_2: ArrayLike,
    elevation_1: ArrayLike = 0.0,
    elevation_2: ArrayLike = 0.0,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate the signed Bernoulli energy residual.

    R = H1 - H2

    Returns residual in metres of fluid head.
    Ideal energy conservation gives R = 0.
    """

    head_1 = total_energy_head(
        pressure_1,
        velocity_1,
        elevation_1,
        density,
        gravity,
    )

    head_2 = total_energy_head(
        pressure_2,
        velocity_2,
        elevation_2,
        density,
        gravity,
    )

    return format_output(head_1 - head_2)
