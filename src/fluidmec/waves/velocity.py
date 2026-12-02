"""Phase and group velocities of linear surface gravity waves.

Governing equations
-------------------
omega**2 = g*k*tanh(k*h)

Phase velocity:

    cp = omega/k
    cp = sqrt(g*tanh(k*h)/k)

Group velocity:

    cg = d(omega)/dk
    cg = n*cp

Group velocity factor:

    n = 0.5*(1 + 2*k*h/sinh(2*k*h))

Assumptions
-----------
- Linear, small-amplitude surface gravity waves.
- Incompressible, inviscid and irrotational fluid.
- Constant local water depth.
- No background current.
- Negligible surface tension and dissipation.
- Positive wave-number magnitude and frequency.

All dimensional inputs and outputs use SI units.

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

from .dispersion import solve_wave_number


def phase_velocity_from_wave_number(
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Calculate finite-depth phase velocity from wave number.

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
        Phase velocity in m/s.

    Notes
    -----
    Equation:

        cp = sqrt(g*tanh(k*h)/k)

    Assumes linear surface gravity waves without current.
    Supports NumPy broadcasting.

    Examples
    --------
    >>> phase_velocity_from_wave_number(0.1, 20.0)
    9.724...
    """
    k = validate_positive(wave_number, "Wave number")
    h = validate_positive(depth, "Water depth")
    g = validate_positive(gravity, "Gravity")

    result = np.sqrt(g * (np.tanh(k * h) / k))

    return format_output(result)


def phase_velocity_from_period(
    period: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    method: str = "newton",
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> float | np.ndarray:
    """Calculate finite-depth phase velocity from wave period.

    Parameters
    ----------
    period : array_like
        Wave period T, in seconds. Positive.
    depth : array_like
        Still-water depth h, in metres. Positive.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.
    method : {"newton", "bisection"}, optional
        Dispersion solver method.
    tolerance : float, optional
        Relative dispersion residual tolerance.
    max_iterations : int, optional
        Maximum dispersion solver evaluations.

    Returns
    -------
    float or numpy.ndarray
        Phase velocity in m/s.

    Notes
    -----
    Solves the linear dispersion relation for k and
    evaluates cp = omega/k using the dispersion equation.

    Uses the assumptions of linear surface gravity waves.
    """
    k = solve_wave_number(
        period,
        depth,
        gravity,
        method=method,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )

    return phase_velocity_from_wave_number(
        k,
        depth,
        gravity,
    )


def group_velocity_factor(
    dimensionless_depth: ArrayLike,
) -> float | np.ndarray:
    """Calculate the dimensionless group velocity factor.

    Parameters
    ----------
    dimensionless_depth : array_like
        Dimensionless water depth kh. Non-negative.

    Returns
    -------
    float or numpy.ndarray
        Group velocity factor n = cg/cp.
        Values lie between 0.5 and 1.

    Notes
    -----
    Equation:

        n = 0.5*(1 + 2*kh/sinh(2*kh))

    The shallow-water limit at kh = 0 is defined as n = 1.

    An exponential reformulation avoids overflow in sinh.
    NumPy expm1 reduces cancellation for small arguments.

    For kh >= 20, the correction to 0.5 is below ordinary
    double-precision floating-point resolution.

    Examples
    --------
    >>> group_velocity_factor(0.0)
    1.0
    >>> group_velocity_factor(100.0)
    0.5
    """
    kh = validate_non_negative(
        dimensionless_depth,
        "Dimensionless water depth",
    )

    # Restrict exponential evaluation to a safe range.
    # Larger arguments are already at the deep-water limit.
    y = 2.0 * np.minimum(kh, 20.0)

    numerator = 2.0 * y * np.exp(-y)
    denominator = -np.expm1(-2.0 * y)

    # The analytical limit of y/sinh(y) at y=0 is one.
    ratio = np.divide(
        numerator,
        denominator,
        out=np.ones_like(y),
        where=y > 0.0,
    )

    ratio = np.where(kh >= 20.0, 0.0, ratio)

    result = 0.5 * (1.0 + ratio)

    # Protect physical bounds against floating-point roundoff.
    result = np.clip(result, 0.5, 1.0)

    return format_output(result)


def group_velocity(
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Calculate finite-depth group velocity.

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
        Group velocity in m/s.

    Notes
    -----
    Equation:

        cg = n*cp

    where:

        n = 0.5*(1 + 2*kh/sinh(2*kh))

    Group velocity is the wave-envelope propagation
    velocity and the energy transport velocity under
    linear, conservative wave theory without current.

    It is not the fluid particle velocity.
    """
    k = validate_positive(wave_number, "Wave number")
    h = validate_positive(depth, "Water depth")
    g = validate_positive(gravity, "Gravity")

    cp = phase_velocity_from_wave_number(k, h, g)
    n = group_velocity_factor(k * h)

    return format_output(n * cp)


def group_velocity_from_period(
    period: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    method: str = "newton",
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> float | np.ndarray:
    """Calculate finite-depth group velocity from wave period.

    Parameters
    ----------
    period : array_like
        Wave period T, in seconds. Positive.
    depth : array_like
        Still-water depth h, in metres. Positive.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.
    method : {"newton", "bisection"}, optional
        Dispersion solver method.
    tolerance : float, optional
        Relative dispersion residual tolerance.
    max_iterations : int, optional
        Maximum dispersion solver evaluations.

    Returns
    -------
    float or numpy.ndarray
        Group velocity in m/s.

    Notes
    -----
    Solves the linear dispersion relation for k,
    then calculates cg = n*cp.

    Uses linear wave theory without background current.
    """
    k = solve_wave_number(
        period,
        depth,
        gravity,
        method=method,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )

    return group_velocity(k, depth, gravity)


def deep_water_phase_velocity(
    period: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Calculate the deep-water phase velocity approximation.

    Parameters
    ----------
    period : array_like
        Wave period T, in seconds. Positive.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.

    Returns
    -------
    float or numpy.ndarray
        Approximate phase velocity in m/s.

    Notes
    -----
    Equation: cp = g*T/(2*pi).

    Assumes sufficiently large kh. Applicability must
    be assessed separately because depth is not supplied.
    """
    t = validate_positive(period, "Wave period")
    g = validate_positive(gravity, "Gravity")

    return format_output(g * t / (2.0 * np.pi))


def deep_water_group_velocity(
    period: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Calculate the deep-water group velocity approximation.

    Parameters
    ----------
    period : array_like
        Wave period T, in seconds. Positive.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.

    Returns
    -------
    float or numpy.ndarray
        Approximate group velocity in m/s.

    Notes
    -----
    Equation: cg = g*T/(4*pi).

    In the deep-water limit, group velocity is half
    the phase velocity. Applicability is not checked.
    """
    cp = deep_water_phase_velocity(period, gravity)

    return format_output(0.5 * cp)


def shallow_water_phase_velocity(
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Calculate the shallow-water phase velocity approximation.

    Parameters
    ----------
    depth : array_like
        Still-water depth h, in metres. Positive.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.

    Returns
    -------
    float or numpy.ndarray
        Approximate phase velocity in m/s.

    Notes
    -----
    Equation: cp = sqrt(g*h).

    Assumes kh is sufficiently small. Wave period
    does not appear in the limiting equation.

    Applicability must be assessed separately.
    """
    h = validate_positive(depth, "Water depth")
    g = validate_positive(gravity, "Gravity")

    return format_output(np.sqrt(g * h))


def shallow_water_group_velocity(
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """Calculate the shallow-water group velocity approximation.

    Parameters
    ----------
    depth : array_like
        Still-water depth h, in metres. Positive.
    gravity : array_like, optional
        Gravitational acceleration, in m/s^2.

    Returns
    -------
    float or numpy.ndarray
        Approximate group velocity in m/s.

    Notes
    -----
    Equation: cg = cp = sqrt(g*h).

    Linear shallow-water gravity waves are
    non-dispersive in the limiting approximation.
    """
    return shallow_water_phase_velocity(depth, gravity)


def wave_travel_time(
    distance: ArrayLike,
    velocity: ArrayLike,
) -> float | np.ndarray:
    """Calculate wave propagation time at constant speed.

    Parameters
    ----------
    distance : array_like
        Propagation distance in metres. Non-negative.
    velocity : array_like
        Constant propagation speed in m/s. Positive.

    Returns
    -------
    float or numpy.ndarray
        Travel time in seconds.

    Notes
    -----
    Equation: t = distance/velocity.

    Use phase velocity for crest propagation and group
    velocity for wave-envelope or energy propagation.

    Assumes constant speed along the propagation path.
    Variable-depth propagation requires integration
    of the reciprocal local speed along the path.

    Examples
    --------
    >>> wave_travel_time(1000.0, 10.0)
    100.0
    """
    d = validate_non_negative(distance, "Distance")
    c = validate_positive(velocity, "Propagation velocity")

    return format_output(d / c)
