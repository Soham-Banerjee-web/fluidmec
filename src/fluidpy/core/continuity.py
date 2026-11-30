"""
Continuity equation, flow geometry and mass conservation.

All dimensional quantities use SI units.

Velocity represents cross-sectional mean normal velocity.
Signed velocity and discharge are supported.

The Venturi solver assumes steady, incompressible flow
through a contraction.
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
    WATER_DENSITY,
    ENGINEERING_GRAVITY,
)


def volumetric_flow_rate(
    velocity: ArrayLike,
    area: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate volumetric flow rate in m³/s.

    Q = U * A
    """

    velocity = as_float_array(velocity, "Velocity")

    area = validate_non_negative(area, "Area")

    return format_output(velocity * area)


def mass_flow_rate(
    velocity: ArrayLike,
    area: ArrayLike,
    density: ArrayLike = WATER_DENSITY,
) -> float | np.ndarray:
    """
    Calculate mass flow rate in kg/s.

    m_dot = rho * U * A
    """

    density = validate_positive(density, "Density")

    discharge = volumetric_flow_rate(velocity, area)

    return format_output(density * discharge)


def circular_area(
    diameter: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate circular cross-sectional area in m².

    A = pi * D² / 4
    """

    diameter = validate_positive(diameter, "Diameter")

    return format_output(np.pi * diameter**2 / 4)


def rectangular_area(
    width: ArrayLike,
    height: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate rectangular cross-sectional area in m².

    A = b * h

    Zero height is allowed for a dry channel.
    """

    width = validate_positive(width, "Width")

    height = validate_non_negative(height, "Height")

    return format_output(width * height)


def annular_area(
    outer_diameter: ArrayLike,
    inner_diameter: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate annular cross-sectional area in m².

    A = pi * (Do² - Di²) / 4
    """

    outer = validate_positive(
        outer_diameter,
        "Outer diameter",
    )

    inner = validate_non_negative(
        inner_diameter,
        "Inner diameter",
    )

    if np.any(inner >= outer):
        raise ValueError("Inner diameter must be smaller than outer diameter.")

    # Factored form reduces cancellation
    # for thin annular sections.

    return format_output(np.pi * (outer - inner) * (outer + inner) / 4)


def hydraulic_diameter(
    area: ArrayLike,
    wetted_perimeter: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate hydraulic diameter in metres.

    Dh = 4 * A / Pw
    """

    area = validate_non_negative(area, "Area")

    perimeter = validate_positive(
        wetted_perimeter,
        "Wetted perimeter",
    )

    return format_output(4 * area / perimeter)


def flow_velocity(
    discharge: ArrayLike,
    area: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate mean flow velocity in m/s.

    U = Q / A
    """

    discharge = as_float_array(discharge, "Discharge")

    area = validate_positive(area, "Area")

    return format_output(discharge / area)


def continuity_velocity(
    velocity_1: ArrayLike,
    area_1: ArrayLike,
    area_2: ArrayLike,
) -> float | np.ndarray:
    """
    Solve steady incompressible continuity.

    U2 = U1 * A1 / A2

    Returns velocity in m/s.
    """

    discharge = volumetric_flow_rate(velocity_1, area_1)

    return flow_velocity(discharge, area_2)


def compressible_continuity_velocity(
    velocity_1: ArrayLike,
    area_1: ArrayLike,
    area_2: ArrayLike,
    density_1: ArrayLike,
    density_2: ArrayLike,
) -> float | np.ndarray:
    """
    Solve steady continuity for variable density.

    U2 = rho1 * U1 * A1 / (rho2 * A2)

    Densities must be supplied by the caller.
    Returns velocity in m/s.
    """

    mass_rate = mass_flow_rate(
        velocity_1,
        area_1,
        density_1,
    )

    density_2 = validate_positive(density_2, "Density 2")

    area_2 = validate_positive(area_2, "Area 2")

    return format_output(mass_rate / (density_2 * area_2))


def mass_conservation_residual(
    mass_in: ArrayLike,
    mass_out: ArrayLike,
    accumulation: ArrayLike = 0.0,
    axis: int | None = None,
) -> float | np.ndarray:
    """
    Calculate mass conservation residual in kg/s.

    R = sum(m_in) - sum(m_out) - dM/dt

    Inlet and outlet rates must be non-negative
    magnitudes.

    axis=None sums all inlet and outlet values.
    Specify an axis for batched calculations.

    Positive accumulation means increasing mass
    inside the control volume.
    """

    mass_in = validate_non_negative(mass_in, "Incoming mass flow")

    mass_out = validate_non_negative(mass_out, "Outgoing mass flow")

    accumulation = as_float_array(accumulation, "Mass accumulation")

    total_in = np.sum(mass_in, axis=axis)
    total_out = np.sum(mass_out, axis=axis)

    return format_output(total_in - total_out - accumulation)


def venturi_flow_rate(
    pressure_1: ArrayLike,
    pressure_2: ArrayLike,
    area_1: ArrayLike,
    area_2: ArrayLike,
    density: ArrayLike = WATER_DENSITY,
    elevation_1: ArrayLike = 0.0,
    elevation_2: ArrayLike = 0.0,
    discharge_coefficient: ArrayLike = 1.0,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate forward Venturi discharge in m³/s.

    Q = Cd * A2 * sqrt(
        2 * delta_p_eff /
        (rho * (1 - (A2/A1)²))
    )

    Requires a contraction, A2 < A1,
    and non-negative effective pressure drop.

    Cd = 1 represents ideal flow.
    """

    p1 = as_float_array(pressure_1, "Pressure 1")

    p2 = as_float_array(pressure_2, "Pressure 2")

    a1 = validate_positive(area_1, "Area 1")

    a2 = validate_positive(area_2, "Area 2")

    rho = validate_positive(density, "Density")

    g = validate_positive(gravity, "Gravity")

    z1 = as_float_array(elevation_1, "Elevation 1")

    z2 = as_float_array(elevation_2, "Elevation 2")

    cd = validate_positive(
        discharge_coefficient,
        "Discharge coefficient",
    )

    if np.any(cd > 1):
        raise ValueError("Discharge coefficient must not exceed 1 for this model.")

    if np.any(a2 >= a1):
        raise ValueError("Venturi throat area must be smaller than inlet area.")

    pressure_term = p1 - p2
    elevation_term = rho * g * (z1 - z2)

    delta_p = pressure_term + elevation_term

    # Permit tiny floating-point cancellation
    # errors near zero effective pressure drop.

    scale = np.abs(pressure_term) + np.abs(elevation_term)

    tolerance = 32 * np.finfo(float).eps * scale

    if np.any(delta_p < -tolerance):
        raise ValueError("Effective pressure drop must be non-negative.")

    delta_p = np.maximum(delta_p, 0.0)

    # Numerically stable form of
    # 1 - (A2/A1)**2.

    geometry_factor = (a1 - a2) / a1 * (1 + a2 / a1)

    result = cd * a2 * np.sqrt(2 * delta_p / (rho * geometry_factor))

    return format_output(result)
