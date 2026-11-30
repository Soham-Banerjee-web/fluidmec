"""Dimensionless flow parameters in SI units."""
import math
import numpy as np

def reynolds_number(
    velocity: float | np.ndarray,
    length: float | np.ndarray,
    kinematic_viscosity: float | np.ndarray,
) -> float | np.ndarray:
    """
    Calculate the dimensionless Reynolds number.

    Formula
    -------
    Re = abs(U) * L / nu

    Parameters
    ----------
    velocity : float or numpy.ndarray
        Characteristic fluid velocity in m/s.
    length : float or numpy.ndarray
        Characteristic length in metres.
    kinematic_viscosity : float or numpy.ndarray
        Kinematic viscosity in m²/s.

    Returns
    -------
    float or numpy.ndarray
        Dimensionless Reynolds number.

    Raises
    ------
    ValueError
        If inputs are non-finite or length and
        kinematic viscosity are non-positive.

    Examples
    --------
    >>> reynolds_number(2, 0.5, 1e-6)
    1000000.0
    """

    velocity = np.asarray(velocity, dtype=float)
    length = np.asarray(length, dtype=float)
    kinematic_viscosity = np.asarray(
        kinematic_viscosity, dtype=float
    )

    if not np.all(np.isfinite(velocity)):
        raise ValueError("Velocity must be finite.")

    for name, value in (
        ("Length", length),
        ("Kinematic viscosity", kinematic_viscosity),
    ):
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite.")

        if np.any(value <= 0):
            raise ValueError(f"{name} must be positive.")

    result = (
        np.abs(velocity) * length
        / kinematic_viscosity
    )

    return float(result) if result.ndim == 0 else result

def froude_number(
    velocity: float | np.ndarray,
    length: float | np.ndarray,
    gravity: float = 9.81
) -> float | np.ndarray:
    """
    Calculate the dimensionless Froude number.

    Formula
    -------
    Fr = abs(U) / sqrt(g * L)

    Parameters
    ----------
    velocity : float or numpy.ndarray
        Fluid velocity in m/s.
    length : float or numpy.ndarray
        Characteristic length in metres.
    gravity : float, optional
        Gravitational acceleration in m/s².
        Default is 9.81.

    Returns
    -------
    float or numpy.ndarray
        Dimensionless Froude number.

    Raises
    ------
    ValueError
        If inputs are non-finite, or if length
        or gravity is non-positive.

    Examples
    --------
    >>> froude_number(3.0, 2.0)
    0.6772854614785964
    """

    velocity = np.asarray(velocity, dtype=float)
    length = np.asarray(length, dtype=float)

    # Validate inputs
    if not np.all(np.isfinite(velocity)):
        raise ValueError("Velocity must be finite.")

    if not np.all(np.isfinite(length)):
        raise ValueError("Length must be finite.")

    if np.any(length <= 0):
        raise ValueError("Length must be positive.")

    if not np.isfinite(gravity) or gravity <= 0:
        raise ValueError("Gravity must be finite and positive.")

    # Calculate Froude number
    result = np.abs(velocity) / np.sqrt(gravity * length)

    # Return a float for scalar inputs
    if result.ndim == 0:
        return float(result)

    return result

def richardson_number(
    velocity: float | np.ndarray,
    length: float | np.ndarray,
    reduced_gravity: float | np.ndarray,
) -> float | np.ndarray:
    """Calculate the bulk Richardson number using SI units."""

    velocity = np.asarray(velocity, dtype=float)
    length = np.asarray(length, dtype=float)
    reduced_gravity = np.asarray(reduced_gravity, dtype=float)

    if not np.all(np.isfinite(velocity)):
        raise ValueError("Velocity must be finite.")

    if not np.all(np.isfinite(length)):
        raise ValueError("Length must be finite.")

    if not np.all(np.isfinite(reduced_gravity)):
        raise ValueError("Reduced gravity must be finite.")

    if np.any(velocity == 0):
        raise ValueError("Velocity must be non-zero.")

    if np.any(length <= 0):
        raise ValueError("Length must be positive.")

    result = reduced_gravity * length / velocity**2

    return float(result) if result.ndim == 0 else result


def gradient_richardson_number(
    density_gradient: float | np.ndarray,
    velocity_gradient: float | np.ndarray,
    reference_density: float = 1000.0,
    gravity: float = 9.81,
) -> float | np.ndarray:
    """Calculate the gradient Richardson number."""

    density_gradient = np.asarray(density_gradient, dtype=float)
    velocity_gradient = np.asarray(velocity_gradient, dtype=float)

    if not np.all(np.isfinite(density_gradient)):
        raise ValueError("Density gradient must be finite.")

    if not np.all(np.isfinite(velocity_gradient)):
        raise ValueError("Velocity gradient must be finite.")

    if np.any(velocity_gradient == 0):
        raise ValueError("Velocity gradient must be non-zero.")

    if not np.isfinite(reference_density) or reference_density <= 0:
        raise ValueError("Reference density must be finite and positive.")

    if not np.isfinite(gravity) or gravity <= 0:
        raise ValueError("Gravity must be finite and positive.")

    n_squared = -gravity * density_gradient / reference_density

    result = n_squared / velocity_gradient**2

    return float(result) if result.ndim == 0 else result

def weber_number(
    density: float | np.ndarray,
    velocity: float | np.ndarray,
    length: float | np.ndarray,
    surface_tension: float | np.ndarray,
) -> float | np.ndarray:
    """
    Calculate the dimensionless Weber number.

    Formula
    -------
    We = rho * U**2 * L / sigma

    Parameters
    ----------
    density : float or numpy.ndarray
        Fluid density in kg/m³.
    velocity : float or numpy.ndarray
        Relative fluid velocity in m/s.
    length : float or numpy.ndarray
        Characteristic length in metres.
    surface_tension : float or numpy.ndarray
        Interfacial tension in N/m.

    Returns
    -------
    float or numpy.ndarray
        Dimensionless Weber number.

    Raises
    ------
    ValueError
        If inputs are non-finite or density, length,
        or surface tension are non-positive.

    Examples
    --------
    >>> weber_number(1000, 0.5, 0.002, 0.072)
    6.944444444444445
    """

    density = np.asarray(density, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    length = np.asarray(length, dtype=float)
    surface_tension = np.asarray(
        surface_tension, dtype=float
    )

    if not np.all(np.isfinite(density)):
        raise ValueError("Density must be finite.")

    if not np.all(np.isfinite(velocity)):
        raise ValueError("Velocity must be finite.")

    if not np.all(np.isfinite(length)):
        raise ValueError("Length must be finite.")

    if not np.all(np.isfinite(surface_tension)):
        raise ValueError("Surface tension must be finite.")

    if np.any(density <= 0):
        raise ValueError("Density must be positive.")

    if np.any(length <= 0):
        raise ValueError("Length must be positive.")

    if np.any(surface_tension <= 0):
        raise ValueError("Surface tension must be positive.")

    result = (
        density * velocity**2 * length
        / surface_tension
    )

    return float(result) if result.ndim == 0 else result

def strouhal_number(
    frequency: float | np.ndarray,
    length: float | np.ndarray,
    velocity: float | np.ndarray,
) -> float | np.ndarray:
    """
    Calculate the dimensionless Strouhal number.

    Formula
    -------
    St = f * L / abs(U)

    Parameters
    ----------
    frequency : float or numpy.ndarray
        Oscillation frequency in Hz.
    length : float or numpy.ndarray
        Characteristic length in metres.
    velocity : float or numpy.ndarray
        Characteristic fluid velocity in m/s.

    Returns
    -------
    float or numpy.ndarray
        Dimensionless Strouhal number.

    Raises
    ------
    ValueError
        If inputs are non-finite, frequency is negative,
        length is non-positive, or velocity is zero.

    Examples
    --------
    >>> strouhal_number(0.4, 1.0, 2.0)
    0.2
    """

    frequency = np.asarray(frequency, dtype=float)
    length = np.asarray(length, dtype=float)
    velocity = np.asarray(velocity, dtype=float)

    if not np.all(np.isfinite(frequency)):
        raise ValueError("Frequency must be finite.")

    if not np.all(np.isfinite(length)):
        raise ValueError("Length must be finite.")

    if not np.all(np.isfinite(velocity)):
        raise ValueError("Velocity must be finite.")

    if np.any(frequency < 0):
        raise ValueError("Frequency must be non-negative.")

    if np.any(length <= 0):
        raise ValueError("Length must be positive.")

    if np.any(velocity == 0):
        raise ValueError("Velocity must be non-zero.")

    result = frequency * length / np.abs(velocity)

    return float(result) if result.ndim == 0 else result
def vortex_shedding_frequency(
    strouhal: float | np.ndarray,
    velocity: float | np.ndarray,
    length: float | np.ndarray,
) -> float | np.ndarray:
    """
    Calculate vortex shedding frequency.

    Formula
    -------
    f = St * abs(U) / L

    Parameters
    ----------
    strouhal : float or numpy.ndarray
        Dimensionless Strouhal number.
    velocity : float or numpy.ndarray
        Incoming fluid velocity in m/s.
    length : float or numpy.ndarray
        Characteristic length in metres.

    Returns
    -------
    float or numpy.ndarray
        Predicted shedding frequency in Hz.

    Notes
    -----
    The supplied Strouhal number must be appropriate
    for the geometry and flow regime.

    Examples
    --------
    >>> vortex_shedding_frequency(0.2, 2.0, 1.0)
    0.4
    """

    strouhal = np.asarray(strouhal, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    length = np.asarray(length, dtype=float)

    if not np.all(np.isfinite(strouhal)):
        raise ValueError("Strouhal number must be finite.")

    if not np.all(np.isfinite(velocity)):
        raise ValueError("Velocity must be finite.")

    if not np.all(np.isfinite(length)):
        raise ValueError("Length must be finite.")

    if np.any(strouhal < 0):
        raise ValueError(
            "Strouhal number must be non-negative."
        )

    if np.any(length <= 0):
        raise ValueError("Length must be positive.")

    result = strouhal * np.abs(velocity) / length

    return float(result) if result.ndim == 0 else result
def keulegan_carpenter_number(
    velocity: float | np.ndarray,
    period: float | np.ndarray,
    length: float | np.ndarray,
) -> float | np.ndarray:
    """
    Calculate the Keulegan-Carpenter number.

    Formula
    -------
    KC = abs(U) * T / L

    Parameters
    ----------
    velocity : float or numpy.ndarray
        Maximum oscillatory velocity in m/s.
    period : float or numpy.ndarray
        Oscillation period in seconds.
    length : float or numpy.ndarray
        Characteristic length in metres.

    Returns
    -------
    float or numpy.ndarray
        Dimensionless Keulegan-Carpenter number.

    Raises
    ------
    ValueError
        If inputs are non-finite, period is
        non-positive, or length is non-positive.

    Examples
    --------
    >>> keulegan_carpenter_number(1.5, 8, 1)
    12.0
    """

    velocity = np.asarray(velocity, dtype=float)
    period = np.asarray(period, dtype=float)
    length = np.asarray(length, dtype=float)

    if not np.all(np.isfinite(velocity)):
        raise ValueError("Velocity must be finite.")

    if not np.all(np.isfinite(period)):
        raise ValueError("Period must be finite.")

    if not np.all(np.isfinite(length)):
        raise ValueError("Length must be finite.")

    if np.any(period <= 0):
        raise ValueError("Period must be positive.")

    if np.any(length <= 0):
        raise ValueError("Length must be positive.")

    result = np.abs(velocity) * period / length

    return float(result) if result.ndim == 0 else result
def oscillatory_frequency_parameter(
    length: float | np.ndarray,
    period: float | np.ndarray,
    kinematic_viscosity: float | np.ndarray,
) -> float | np.ndarray:
    """
    Calculate the oscillatory frequency parameter.

    Formula
    -------
    beta = L**2 / (nu * T)

    Parameters
    ----------
    length : float or numpy.ndarray
        Characteristic length in metres.
    period : float or numpy.ndarray
        Oscillation period in seconds.
    kinematic_viscosity : float or numpy.ndarray
        Kinematic viscosity in m²/s.

    Returns
    -------
    float or numpy.ndarray
        Dimensionless oscillatory frequency parameter.
    """

    length = np.asarray(length, dtype=float)
    period = np.asarray(period, dtype=float)
    kinematic_viscosity = np.asarray(
        kinematic_viscosity, dtype=float
    )

    for name, value in (
        ("Length", length),
        ("Period", period),
        ("Kinematic viscosity", kinematic_viscosity),
    ):
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite.")

        if np.any(value <= 0):
            raise ValueError(f"{name} must be positive.")

    result = length**2 / (
        kinematic_viscosity * period
    )

    return float(result) if result.ndim == 0 else result