"""
Dimensionless numbers and related engineering
calculations for fluid mechanics.

All inputs use SI units.
"""

from ._dependencies import np
from numpy.typing import ArrayLike

from ._validation import (
    as_float_array,
    validate_positive,
    validate_non_negative,
    validate_non_zero,
    format_output,
)


def reynolds_number(
    velocity: ArrayLike,
    length: ArrayLike,
    kinematic_viscosity: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate Reynolds number.

    Re = abs(U) * L / nu

    Parameters
    ----------
    velocity : ArrayLike
        Characteristic velocity in m/s.
    length : ArrayLike
        Characteristic length in m.
    kinematic_viscosity : ArrayLike
        Kinematic viscosity in m²/s.
    """

    velocity = as_float_array(velocity, "Velocity")
    length = validate_positive(length, "Length")

    nu = validate_positive(
        kinematic_viscosity,
        "Kinematic viscosity",
    )

    return format_output(np.abs(velocity) * length / nu)


def froude_number(
    velocity: ArrayLike,
    length: ArrayLike,
    gravity: float = 9.81,
) -> float | np.ndarray:
    """
    Calculate Froude number.

    Fr = abs(U) / sqrt(g * L)

    Velocity in m/s, length in m,
    gravity in m/s².
    """

    velocity = as_float_array(velocity, "Velocity")
    length = validate_positive(length, "Length")
    gravity = validate_positive(gravity, "Gravity")

    return format_output(np.abs(velocity) / np.sqrt(gravity * length))


def richardson_number(
    velocity: ArrayLike,
    length: ArrayLike,
    reduced_gravity: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate bulk Richardson number.

    Ri = g_prime * L / U²

    Velocity in m/s, length in m,
    reduced gravity in m/s².
    """

    velocity = validate_non_zero(velocity, "Velocity")

    length = validate_positive(length, "Length")

    reduced_gravity = as_float_array(reduced_gravity, "Reduced gravity")

    return format_output(reduced_gravity * length / velocity**2)


def gradient_richardson_number(
    density_gradient: ArrayLike,
    velocity_gradient: ArrayLike,
    reference_density: float = 1000.0,
    gravity: float = 9.81,
) -> float | np.ndarray:
    """
    Calculate gradient Richardson number.

    Ri_g = -(g / rho0) * (drho/dz) / (du/dz)²

    Density gradient in kg/m⁴.
    Velocity gradient in s⁻¹.
    Reference density in kg/m³.
    Gravity in m/s².

    The vertical coordinate is positive upwards.
    """

    density_gradient = as_float_array(density_gradient, "Density gradient")

    velocity_gradient = validate_non_zero(velocity_gradient, "Velocity gradient")

    reference_density = validate_positive(reference_density, "Reference density")

    gravity = validate_positive(gravity, "Gravity")

    n_squared = -gravity * density_gradient / reference_density

    return format_output(n_squared / velocity_gradient**2)


def weber_number(
    density: ArrayLike,
    velocity: ArrayLike,
    length: ArrayLike,
    surface_tension: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate Weber number.

    We = rho * U² * L / sigma

    Density in kg/m³, velocity in m/s,
    length in m, surface tension in N/m.
    """

    density = validate_positive(density, "Density")
    velocity = as_float_array(velocity, "Velocity")
    length = validate_positive(length, "Length")

    surface_tension = validate_positive(surface_tension, "Surface tension")

    return format_output(density * velocity**2 * length / surface_tension)


def strouhal_number(
    frequency: ArrayLike,
    length: ArrayLike,
    velocity: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate Strouhal number.

    St = f * L / abs(U)

    Frequency in Hz, length in m,
    velocity in m/s.
    """

    frequency = validate_non_negative(frequency, "Frequency")

    length = validate_positive(length, "Length")

    velocity = validate_non_zero(velocity, "Velocity")

    return format_output(frequency * length / np.abs(velocity))


def vortex_shedding_frequency(
    strouhal: ArrayLike,
    velocity: ArrayLike,
    length: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate vortex shedding frequency in Hz.

    f = St * abs(U) / L

    Strouhal number must be appropriate for
    the geometry and flow regime.
    """

    strouhal = validate_non_negative(strouhal, "Strouhal number")

    velocity = as_float_array(velocity, "Velocity")
    length = validate_positive(length, "Length")

    return format_output(strouhal * np.abs(velocity) / length)


def keulegan_carpenter_number(
    velocity: ArrayLike,
    period: ArrayLike,
    length: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate Keulegan-Carpenter number.

    KC = abs(U) * T / L

    Velocity in m/s, period in s,
    characteristic length in m.
    """

    velocity = as_float_array(velocity, "Velocity")
    period = validate_positive(period, "Period")
    length = validate_positive(length, "Length")

    return format_output(np.abs(velocity) * period / length)


def oscillatory_frequency_parameter(
    length: ArrayLike,
    period: ArrayLike,
    kinematic_viscosity: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate oscillatory frequency parameter.

    beta = L² / (nu * T)

    Length in m, period in s,
    kinematic viscosity in m²/s.
    """

    length = validate_positive(length, "Length")
    period = validate_positive(period, "Period")

    nu = validate_positive(
        kinematic_viscosity,
        "Kinematic viscosity",
    )

    return format_output(length**2 / (nu * period))
