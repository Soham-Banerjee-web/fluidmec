"""Linear surface gravity wave dispersion calculations.

Governing equation
------------------
omega**2 = g * k * tanh(k * h)

The numerical solver uses the dimensionless equation:

    x * tanh(x) - mu = 0

where:

    x = k * h
    mu = omega**2 * h / g

Assumptions
-----------
- Incompressible, inviscid and irrotational fluid.
- Linear, small-amplitude surface gravity waves.
- Constant local water depth.
- No background current.
- Negligible surface tension.
- Positive wave period, depth and gravitational acceleration.

All dimensional quantities use SI units.

References
----------
Dean, R. G. and Dalrymple, R. A. (1991).
Water Wave Mechanics for Engineers and Scientists.
World Scientific.
"""

import numpy as np
from numpy.typing import ArrayLike

from fluidmec.core._validation import (
    format_output,
    validate_non_negative,
    validate_positive,
)
from fluidmec.core.constants import ENGINEERING_GRAVITY

from .parameters import angular_frequency, wave_number, wavelength


def dispersion_residual(
    wave_number: ArrayLike,
    period: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Evaluate the linear wave dispersion residual.

    Parameters
    ----------
    wave_number : array_like
        Wave-number magnitude k, in rad/m. Non-negative.
    period : array_like
        Wave period T, in seconds. Positive.
    depth : array_like
        Still-water depth h, in metres. Positive.
    gravity : array_like, optional
        Gravitational acceleration g, in m/s^2.

    Returns
    -------
    float or numpy.ndarray
        Residual in s^-2.

    Notes
    -----
    Equation:

        F(k) = g*k*tanh(k*h) - omega**2

    A physically consistent linear wave satisfies F(k) = 0.
    """
    k = validate_non_negative(wave_number, "Wave number")
    h = validate_positive(depth, "Water depth")
    g = validate_positive(gravity, "Gravity")
    omega = angular_frequency(period)

    residual = g * k * np.tanh(k * h) - omega**2

    return format_output(residual)


def dispersion_derivative(
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Calculate the dispersion residual derivative.

    Parameters
    ----------
    wave_number : array_like
        Wave-number magnitude k, in rad/m. Non-negative.
    depth : array_like
        Still-water depth h, in metres. Positive.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.

    Returns
    -------
    float or numpy.ndarray
        Derivative dF/dk, in m/s^2.

    Notes
    -----
    Equation:

        dF/dk = g*[tanh(kh) + kh*sech(kh)**2]

    Uses sech(x)**2 = 1 - tanh(x)**2 to avoid direct
    evaluation of potentially large cosh(x).
    """
    k = validate_non_negative(wave_number, "Wave number")
    h = validate_positive(depth, "Water depth")
    g = validate_positive(gravity, "Gravity")

    kh = k * h
    tanh_kh = np.tanh(kh)

    derivative = g * (tanh_kh + kh * (1.0 - tanh_kh**2))

    return format_output(derivative)


def _dimensionless_residual(
    x: np.ndarray,
    mu: np.ndarray,
) -> np.ndarray:
    """Evaluate x*tanh(x) - mu."""
    return x * np.tanh(x) - mu


def _dimensionless_derivative(
    x: np.ndarray,
) -> np.ndarray:
    """Evaluate the derivative of x*tanh(x)."""
    tanh_x = np.tanh(x)

    return tanh_x + x * (1.0 - tanh_x**2)


def _validate_solver_options(
    method: str,
    tolerance: float,
    max_iterations: int,
) -> float:
    """Validate numerical solver configuration."""
    if method not in ("newton", "bisection"):
        raise ValueError("Method must be 'newton' or 'bisection'.")

    tolerance_array = validate_positive(
        tolerance,
        "Tolerance",
    )

    if tolerance_array.ndim != 0:
        raise ValueError("Tolerance must be a scalar.")

    tolerance = float(tolerance_array)

    if tolerance >= 1.0:
        raise ValueError("Tolerance must be less than 1.")

    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations <= 0
    ):
        raise ValueError("Maximum iterations must be a positive integer.")

    return tolerance


def solve_wave_number(
    period: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    method: str = "newton",
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> float | np.ndarray:
    """Solve the linear wave dispersion relation for k.

    Parameters
    ----------
    period : array_like
        Wave period T, in seconds. Positive.
    depth : array_like
        Still-water depth h, in metres. Positive.
    gravity : array_like, optional
        Gravitational acceleration g, in m/s^2.
    method : {"newton", "bisection"}, optional
        Safeguarded Newton-Raphson or bisection.
    tolerance : float, optional
        Relative dimensionless residual tolerance.
        Must be between zero and one, exclusive.
    max_iterations : int, optional
        Maximum number of solver evaluations.

    Returns
    -------
    float or numpy.ndarray
        Positive wave-number magnitude k, in rad/m.

    Raises
    ------
    ValueError
        If physical inputs or solver options are invalid.
    RuntimeError
        If the solver does not converge.

    Notes
    -----
    Solves:

        x*tanh(x) = mu

    where x = k*h and mu = omega**2*h/g.

    Convergence criterion:

        abs(x*tanh(x) - mu) / mu <= tolerance

    Newton steps outside the root bracket are replaced
    by bisection steps.

    Supports NumPy broadcasting. Every array element must
    converge before the function returns.

    The result is based on linear gravity wave theory,
    without current or surface tension.
    """
    tolerance = _validate_solver_options(
        method,
        tolerance,
        max_iterations,
    )

    period = validate_positive(period, "Wave period")
    depth = validate_positive(depth, "Water depth")
    gravity = validate_positive(gravity, "Gravity")

    period, depth, gravity = np.broadcast_arrays(
        period,
        depth,
        gravity,
    )

    omega = 2.0 * np.pi / period

    with np.errstate(
        over="ignore",
        under="ignore",
        invalid="ignore",
    ):
        mu = omega**2 * depth / gravity

    if np.any(~np.isfinite(mu)) or np.any(mu <= 0):
        raise ValueError("Inputs exceed the supported numerical range.")

    # The limiting solutions are:
    # Deep water: x = mu
    # Shallow water: x = sqrt(mu)
    #
    # Twice the larger limiting value provides an
    # upper bracket for ordinary positive inputs.
    estimate = np.maximum(mu, np.sqrt(mu))

    lower = np.zeros_like(mu)
    upper = 2.0 * estimate

    if np.any(~np.isfinite(upper)):
        raise ValueError("Unable to construct a finite root bracket.")

    if np.any(_dimensionless_residual(upper, mu) < 0):
        raise RuntimeError("Unable to bracket the dispersion root.")

    x = estimate.copy()

    for _ in range(max_iterations):
        residual = _dimensionless_residual(x, mu)

        converged = np.abs(residual) / mu <= tolerance

        if np.all(converged):
            result = x / depth

            if np.any(~np.isfinite(result)) or np.any(result <= 0):
                raise ValueError("Wave number exceeds numerical range.")

            return format_output(result)

        active = ~converged

        lower = np.where(
            active & (residual < 0),
            x,
            lower,
        )

        upper = np.where(
            active & (residual > 0),
            x,
            upper,
        )

        midpoint = lower + 0.5 * (upper - lower)

        if method == "newton":
            derivative = _dimensionless_derivative(x)

            with np.errstate(
                divide="ignore",
                invalid="ignore",
                over="ignore",
            ):
                candidate = x - residual / derivative

            valid_step = (
                np.isfinite(candidate) & (candidate > lower) & (candidate < upper)
            )

            next_x = np.where(
                valid_step,
                candidate,
                midpoint,
            )

        else:
            next_x = midpoint

        # Preserve array elements that have converged.
        x = np.where(active, next_x, x)

    raise RuntimeError(
        f"Wave dispersion solver did not converge within {max_iterations} iterations."
    )


def solve_wavelength(
    period: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    method: str = "newton",
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> float | np.ndarray:
    """Calculate wavelength from period and water depth.

    Parameters
    ----------
    period : array_like
        Wave period T, in seconds.
    depth : array_like
        Still-water depth h, in metres.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.
    method : {"newton", "bisection"}, optional
        Numerical root-finding method.
    tolerance : float, optional
        Relative residual tolerance.
    max_iterations : int, optional
        Maximum solver evaluations.

    Returns
    -------
    float or numpy.ndarray
        Wavelength lambda, in metres.

    Notes
    -----
    Solves the linear dispersion relation for k and
    calculates lambda = 2*pi/k.

    Uses the same assumptions as solve_wave_number.
    """
    k = solve_wave_number(
        period,
        depth,
        gravity,
        method=method,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )

    return wavelength(k)


def dispersion_angular_frequency(
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Calculate angular frequency from the dispersion relation.

    Parameters
    ----------
    wave_number : array_like
        Wave-number magnitude k, in rad/m. Positive.
    depth : array_like
        Still-water depth h, in metres. Positive.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.

    Returns
    -------
    float or numpy.ndarray
        Angular frequency omega, in rad/s.

    Notes
    -----
    Equation:

        omega = sqrt(g*k*tanh(k*h))

    Assumes linear surface gravity waves.
    """
    k = validate_positive(wave_number, "Wave number")
    h = validate_positive(depth, "Water depth")
    g = validate_positive(gravity, "Gravity")

    omega = np.sqrt(g * k * np.tanh(k * h))

    return format_output(omega)


def dispersion_period(
    wavelength: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Calculate wave period from wavelength and water depth.

    Parameters
    ----------
    wavelength : array_like
        Wavelength lambda, in metres. Positive.
    depth : array_like
        Still-water depth h, in metres. Positive.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.

    Returns
    -------
    float or numpy.ndarray
        Wave period T, in seconds.

    Notes
    -----
    Equations:

        k = 2*pi/lambda
        omega = sqrt(g*k*tanh(k*h))
        T = 2*pi/omega

    Assumes linear surface gravity waves.
    """
    k = wave_number(wavelength)

    omega = dispersion_angular_frequency(
        k,
        depth,
        gravity,
    )

    return format_output(2.0 * np.pi / omega)


def deep_water_wave_number(
    period: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Calculate the deep-water wave-number approximation.

    Parameters
    ----------
    period : array_like
        Wave period T, in seconds. Positive.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.

    Returns
    -------
    float or numpy.ndarray
        Approximate wave number k, in rad/m.

    Notes
    -----
    Equation: k = omega**2/g.

    Assumes kh is sufficiently large that tanh(kh)
    can be approximated by one.

    Applicability is not checked because water depth
    is not supplied.
    """
    omega = angular_frequency(period)
    g = validate_positive(gravity, "Gravity")

    return format_output(omega**2 / g)


def deep_water_wavelength(
    period: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Calculate the deep-water wavelength approximation.

    Parameters
    ----------
    period : array_like
        Wave period T, in seconds. Positive.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.

    Returns
    -------
    float or numpy.ndarray
        Approximate wavelength, in metres.

    Notes
    -----
    Equation: lambda = g*T**2/(2*pi).

    Valid in the deep-water limit. Applicability
    must be assessed separately.
    """
    period = validate_positive(period, "Wave period")
    gravity = validate_positive(gravity, "Gravity")

    return format_output(gravity * period**2 / (2.0 * np.pi))


def shallow_water_wave_number(
    period: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Calculate the shallow-water wave-number approximation.

    Parameters
    ----------
    period : array_like
        Wave period T, in seconds. Positive.
    depth : array_like
        Still-water depth h, in metres. Positive.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.

    Returns
    -------
    float or numpy.ndarray
        Approximate wave number k, in rad/m.

    Notes
    -----
    Equation: k = omega/sqrt(g*h).

    Assumes kh is sufficiently small that tanh(kh)
    can be approximated by kh.

    Applicability must be assessed separately.
    """
    omega = angular_frequency(period)
    h = validate_positive(depth, "Water depth")
    g = validate_positive(gravity, "Gravity")

    return format_output(omega / np.sqrt(g * h))


def shallow_water_wavelength(
    period: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Calculate the shallow-water wavelength approximation.

    Parameters
    ----------
    period : array_like
        Wave period T, in seconds. Positive.
    depth : array_like
        Still-water depth h, in metres. Positive.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.

    Returns
    -------
    float or numpy.ndarray
        Approximate wavelength, in metres.

    Notes
    -----
    Equation: lambda = T*sqrt(g*h).

    Valid in the shallow-water limit. This function
    does not check the relative water depth.
    """
    period = validate_positive(period, "Wave period")
    depth = validate_positive(depth, "Water depth")
    gravity = validate_positive(gravity, "Gravity")

    return format_output(period * np.sqrt(gravity * depth))
