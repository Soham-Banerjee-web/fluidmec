"""Dimensionless flow parameters in SI units."""
import math
import numpy as np

def reynolds_number(velocity: float, length: float, kinematic_viscosity: float) -> float:
    """Return Re = |U| L / nu; inputs in m/s, m and m²/s."""
    if not all(math.isfinite(x) for x in (velocity, length, kinematic_viscosity)):
        raise ValueError("Inputs must be finite")
    if length <= 0 or kinematic_viscosity <= 0:
        raise ValueError("Length and viscosity must be positive")
    return abs(velocity) * length / kinematic_viscosity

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