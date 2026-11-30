"""
Fluid property calculations.

All dimensional inputs and outputs use SI units,
except explicitly identified Celsius temperatures.
"""

from ._dependencies import np
from numpy.typing import ArrayLike

from ._validation import (
    as_float_array,
    validate_positive,
    format_output,
)

from .constants import (
    ENGINEERING_GRAVITY,
    ATMOSPHERIC_PRESSURE,
    AIR_GAS_CONSTANT,
    CELSIUS_TO_KELVIN,
)


def kinematic_viscosity(
    dynamic_viscosity: ArrayLike,
    density: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate kinematic viscosity in m²/s.

    nu = mu / rho

    Dynamic viscosity in Pa.s.
    Density in kg/m³.
    """

    mu = validate_positive(dynamic_viscosity, "Dynamic viscosity")

    rho = validate_positive(density, "Density")

    return format_output(mu / rho)


def dynamic_viscosity(
    kinematic_viscosity: ArrayLike,
    density: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate dynamic viscosity in Pa.s.

    mu = rho * nu
    """

    nu = validate_positive(kinematic_viscosity, "Kinematic viscosity")

    rho = validate_positive(density, "Density")

    return format_output(rho * nu)


def _validate_water_temperature(
    temperature: ArrayLike,
) -> np.ndarray:
    """
    Validate freshwater temperature in Celsius.

    Empirical model range: 0 to 100°C.
    """

    temperature = as_float_array(temperature, "Temperature")

    if np.any((temperature < 0) | (temperature > 100)):
        raise ValueError("Water temperature must be between 0 and 100 degrees Celsius.")

    return temperature


def water_density(
    temperature: ArrayLike = 20.0,
) -> float | np.ndarray:
    """
    Estimate freshwater density in kg/m³.

    Temperature in degrees Celsius.

    Assumes liquid freshwater near atmospheric
    pressure, using an empirical correlation.
    """

    T = _validate_water_temperature(temperature)

    result = 1000.0 * (
        1.0 - ((T + 288.9414) * (T - 3.9863) ** 2) / (508929.2 * (T + 68.12963))
    )

    return format_output(result)


def water_dynamic_viscosity(
    temperature: ArrayLike = 20.0,
) -> float | np.ndarray:
    """
    Estimate freshwater dynamic viscosity in Pa.s.

    Temperature in degrees Celsius.
    """

    T = _validate_water_temperature(temperature)

    T_kelvin = T + CELSIUS_TO_KELVIN

    result = 2.414e-5 * (10.0 ** (247.8 / (T_kelvin - 140.0)))

    return format_output(result)


def water_kinematic_viscosity(
    temperature: ArrayLike = 20.0,
) -> float | np.ndarray:
    """
    Estimate freshwater kinematic viscosity in m²/s.

    Temperature in degrees Celsius.
    """

    rho = water_density(temperature)

    mu = water_dynamic_viscosity(temperature)

    return kinematic_viscosity(mu, rho)


def air_density(
    temperature: ArrayLike = 20.0,
    pressure: ArrayLike = ATMOSPHERIC_PRESSURE,
) -> float | np.ndarray:
    """
    Calculate dry air density in kg/m³.

    Uses the ideal gas equation.

    Temperature in degrees Celsius.
    Absolute pressure in Pa.
    """

    temperature = as_float_array(temperature, "Temperature")

    T_kelvin = validate_positive(
        temperature + CELSIUS_TO_KELVIN,
        "Absolute temperature",
    )

    pressure = validate_positive(pressure, "Pressure")

    result = pressure / (AIR_GAS_CONSTANT * T_kelvin)

    return format_output(result)


def reduced_gravity(
    density: ArrayLike,
    reference_density: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate signed reduced gravity in m/s².

    g_prime = g * (rho - rho_ref) / rho_ref

    Density values in kg/m³.
    """

    rho = validate_positive(density, "Density")

    rho_ref = validate_positive(reference_density, "Reference density")

    gravity = validate_positive(gravity, "Gravity")

    result = gravity * (rho - rho_ref) / rho_ref

    return format_output(result)


def specific_weight(
    density: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate specific weight in N/m³.

    gamma = rho * g
    """

    density = validate_positive(density, "Density")

    gravity = validate_positive(gravity, "Gravity")

    return format_output(density * gravity)


def specific_gravity(
    density: ArrayLike,
    reference_density: ArrayLike = 1000.0,
) -> float | np.ndarray:
    """
    Calculate dimensionless specific gravity.

    SG = rho / rho_ref

    Default reference density is nominal freshwater
    density of 1000 kg/m³.
    """

    density = validate_positive(density, "Density")

    reference_density = validate_positive(reference_density, "Reference density")

    return format_output(density / reference_density)
