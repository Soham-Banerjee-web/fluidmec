"""Linear Airy wave theory for finite-depth surface gravity waves.

Coordinate convention
---------------------
x : Horizontal position, positive in the propagation direction.
z : Vertical position, positive upwards.
z = 0 : Still-water level.
z = -h : Impermeable horizontal seabed.

Governing equations
-------------------
theta = k*x - omega*t + phase_offset

eta = a*cos(theta)

phi = (g*a/omega)*C(z)*sin(theta)

psi = (g*a/omega)*S(z)*cos(theta)

C(z) = cosh(k*(z+h))/cosh(k*h)

S(z) = sinh(k*(z+h))/cosh(k*h)

omega**2 = g*k*tanh(k*h)

Velocity convention
-------------------
u = d(phi)/dx = d(psi)/dz
w = d(phi)/dz = -d(psi)/dx

Assumptions
-----------
- Linear, small-amplitude surface gravity waves.
- Two-dimensional progressive wave propagation.
- Incompressible, inviscid and irrotational fluid.
- Constant water depth and horizontal impermeable seabed.
- No background current.
- Negligible surface tension and dissipation.
- Free-surface boundary conditions linearised at z = 0.

All dimensional inputs and outputs use SI units.
Angles are expressed in radians.

The functions support NumPy broadcasting. They do not
independently establish whether linear theory is appropriate
for a particular wave amplitude or environmental condition.

References
----------
Dean, R. G. and Dalrymple, R. A. (1991).
Water Wave Mechanics for Engineers and Scientists.
World Scientific.
"""

import numpy as np
from numpy.typing import ArrayLike

from fluidmec.core._validation import (
    as_float_array,
    format_output,
    validate_non_negative,
    validate_positive,
)
from fluidmec.core.constants import ENGINEERING_GRAVITY

from .dispersion import (
    dispersion_angular_frequency,
    solve_wave_number,
)
from .parameters import angular_frequency


def _validate_vertical_coordinates(
    z: ArrayLike,
    depth: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate coordinates within the mean water column."""
    z = as_float_array(z, "Vertical coordinate")
    h = validate_positive(depth, "Water depth")

    z, h = np.broadcast_arrays(z, h)

    if np.any(z > 0.0) or np.any(z < -h):
        raise ValueError("Vertical coordinate must satisfy -depth <= z <= 0.")

    return z, h


def _finite_result(
    result: ArrayLike,
    name: str,
) -> float | np.ndarray:
    """Reject non-finite calculated results."""
    result = np.asarray(result, dtype=float)

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} exceeds the supported numerical range.")

    return format_output(result)


def wave_phase(
    x: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    angular_frequency: ArrayLike,
    phase_offset: ArrayLike = 0.0,
) -> float | np.ndarray:
    """Calculate the phase of a progressive sinusoidal wave.

    Parameters
    ----------
    x : array_like
        Horizontal position in metres.
    time : array_like
        Time in seconds.
    wave_number : array_like
        Positive wave-number magnitude in rad/m.
    angular_frequency : array_like
        Positive angular frequency in rad/s.
    phase_offset : array_like, optional
        Initial phase offset in radians.

    Returns
    -------
    float or numpy.ndarray
        Unwrapped wave phase in radians.

    Notes
    -----
    Equation:

        theta = k*x - omega*t + phase_offset

    Positive k and omega describe propagation in the
    positive x direction.

    This general phase function does not independently
    enforce the gravity-wave dispersion relation.
    """
    x = as_float_array(x, "Horizontal position")
    t = as_float_array(time, "Time")
    k = validate_positive(wave_number, "Wave number")
    omega = validate_positive(
        angular_frequency,
        "Angular frequency",
    )
    offset = as_float_array(phase_offset, "Phase offset")

    with np.errstate(over="ignore", invalid="ignore"):
        result = k * x - omega * t + offset

    return _finite_result(result, "Wave phase")


def surface_elevation(
    amplitude: ArrayLike,
    x: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    angular_frequency: ArrayLike,
    phase_offset: ArrayLike = 0.0,
) -> float | np.ndarray:
    """Calculate sinusoidal free-surface elevation.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude in metres.
        Wave amplitude equals half the wave height.
    x : array_like
        Horizontal position in metres.
    time : array_like
        Time in seconds.
    wave_number : array_like
        Positive wave number in rad/m.
    angular_frequency : array_like
        Positive angular frequency in rad/s.
    phase_offset : array_like, optional
        Initial phase offset in radians.

    Returns
    -------
    float or numpy.ndarray
        Surface elevation relative to still water, in metres.

    Notes
    -----
    Equation:

        eta = a*cos(k*x - omega*t + phase_offset)

    The wave-number and frequency inputs must be
    physically consistent for gravity-wave applications.
    """
    a = validate_non_negative(amplitude, "Wave amplitude")

    theta = wave_phase(
        x,
        time,
        wave_number,
        angular_frequency,
        phase_offset,
    )

    return format_output(a * np.cos(theta))


def surface_elevation_from_period(
    amplitude: ArrayLike,
    x: ArrayLike,
    time: ArrayLike,
    period: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
    method: str = "newton",
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> float | np.ndarray:
    """Calculate finite-depth surface elevation from period.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude in metres.
    x : array_like
        Horizontal position in metres.
    time : array_like
        Time in seconds.
    period : array_like
        Positive wave period in seconds.
    depth : array_like
        Positive still-water depth in metres.
    gravity : array_like, optional
        Positive gravitational acceleration in m/s^2.
    phase_offset : array_like, optional
        Initial phase in radians.
    method : {"newton", "bisection"}, optional
        Dispersion solver method.
    tolerance : float, optional
        Relative dispersion residual tolerance.
    max_iterations : int, optional
        Maximum dispersion solver evaluations.

    Returns
    -------
    float or numpy.ndarray
        Surface elevation in metres.

    Notes
    -----
    Wave number is obtained from the finite-depth
    linear dispersion relation.
    """
    k = solve_wave_number(
        period,
        depth,
        gravity,
        method=method,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )

    omega = angular_frequency(period)

    return surface_elevation(
        amplitude,
        x,
        time,
        k,
        omega,
        phase_offset,
    )


def cosh_depth_factor(
    wave_number: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
) -> float | np.ndarray:
    """Calculate the stable hyperbolic cosine depth factor.

    Parameters
    ----------
    wave_number : array_like
        Positive wave number in rad/m.
    z : array_like
        Vertical coordinate in metres, satisfying -h <= z <= 0.
    depth : array_like
        Positive still-water depth in metres.

    Returns
    -------
    float or numpy.ndarray
        Dimensionless cosine depth attenuation factor.

    Notes
    -----
    Governing expression:

        C = cosh(k*(z+h))/cosh(k*h)

    Stable exponential formulation:

        C = exp(k*z)*(1 + exp(-2*k*(z+h)))
            / (1 + exp(-2*k*h))

    All exponential arguments are non-positive within
    the mean water column.

    At z = 0, C = 1.
    """
    k = validate_positive(wave_number, "Wave number")
    z, h = _validate_vertical_coordinates(z, depth)

    with np.errstate(over="ignore", under="ignore"):
        q = k * (z + h)
        b = k * h

        numerator = 1.0 + np.exp(-2.0 * q)
        denominator = 1.0 + np.exp(-2.0 * b)

        result = np.exp(k * z) * numerator / denominator

    return _finite_result(result, "Cosine depth factor")


def sinh_depth_factor(
    wave_number: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
) -> float | np.ndarray:
    """Calculate the stable hyperbolic sine depth factor.

    Parameters
    ----------
    wave_number : array_like
        Positive wave number in rad/m.
    z : array_like
        Vertical coordinate in metres, satisfying -h <= z <= 0.
    depth : array_like
        Positive still-water depth in metres.

    Returns
    -------
    float or numpy.ndarray
        Dimensionless sine depth attenuation factor.

    Notes
    -----
    Governing expression:

        S = sinh(k*(z+h))/cosh(k*h)

    Stable exponential formulation:

        S = exp(k*z)*(1 - exp(-2*k*(z+h)))
            / (1 + exp(-2*k*h))

    NumPy expm1 is used to reduce cancellation
    close to the seabed.

    At z = -h, S = 0.
    At z = 0, S = tanh(k*h).
    """
    k = validate_positive(wave_number, "Wave number")
    z, h = _validate_vertical_coordinates(z, depth)

    with np.errstate(over="ignore", under="ignore"):
        q = k * (z + h)
        b = k * h

        numerator = -np.expm1(-2.0 * q)
        denominator = 1.0 + np.exp(-2.0 * b)

        result = np.exp(k * z) * numerator / denominator

    return _finite_result(result, "Sine depth factor")


def velocity_potential(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
) -> float | np.ndarray:
    """Calculate the finite-depth Airy wave velocity potential.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude in metres.
    x : array_like
        Horizontal position in metres.
    z : array_like
        Vertical position in metres, within -h <= z <= 0.
    time : array_like
        Time in seconds.
    wave_number : array_like
        Positive wave number in rad/m.
    depth : array_like
        Positive still-water depth in metres.
    gravity : array_like, optional
        Positive gravitational acceleration in m/s^2.
    phase_offset : array_like, optional
        Initial phase in radians.

    Returns
    -------
    float or numpy.ndarray
        Velocity potential in m^2/s.

    Notes
    -----
    Equation:

        phi = (g*a/omega)*C(z)*sin(theta)

    where omega satisfies the linear dispersion relation.

    The potential convention is u = d(phi)/dx
    and w = d(phi)/dz.

    Assumes linear, inviscid, irrotational gravity waves
    without background current.
    """
    a = validate_non_negative(amplitude, "Wave amplitude")
    g = validate_positive(gravity, "Gravity")

    omega = dispersion_angular_frequency(
        wave_number,
        depth,
        g,
    )

    omega = validate_positive(omega, "Angular frequency")

    theta = wave_phase(
        x,
        time,
        wave_number,
        omega,
        phase_offset,
    )

    c = cosh_depth_factor(wave_number, z, depth)

    with np.errstate(over="ignore", invalid="ignore"):
        result = (g * a / omega) * c * np.sin(theta)

    return _finite_result(result, "Velocity potential")


def velocity_potential_from_period(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    period: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
    method: str = "newton",
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> float | np.ndarray:
    """Calculate the Airy velocity potential from wave period.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude in metres.
    x, z : array_like
        Horizontal and vertical coordinates in metres.
        Vertical coordinates must satisfy -h <= z <= 0.
    time : array_like
        Time in seconds.
    period : array_like
        Positive wave period in seconds.
    depth : array_like
        Positive still-water depth in metres.
    gravity : array_like, optional
        Gravitational acceleration in m/s^2.
    phase_offset : array_like, optional
        Initial phase in radians.
    method : {"newton", "bisection"}, optional
        Dispersion solver method.
    tolerance : float, optional
        Relative dispersion residual tolerance.
    max_iterations : int, optional
        Maximum dispersion solver evaluations.

    Returns
    -------
    float or numpy.ndarray
        Velocity potential in m^2/s.

    Notes
    -----
    Uses the dispersion solver to determine wave number.
    The angular frequency in the potential is evaluated
    from the resulting wave number.
    """
    k = solve_wave_number(
        period,
        depth,
        gravity,
        method=method,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )

    return velocity_potential(
        amplitude,
        x,
        z,
        time,
        k,
        depth,
        gravity,
        phase_offset=phase_offset,
    )


def stream_function(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
) -> float | np.ndarray:
    """Calculate the finite-depth Airy wave stream function.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude in metres.
    x : array_like
        Horizontal position in metres.
    z : array_like
        Vertical position in metres, within -h <= z <= 0.
    time : array_like
        Time in seconds.
    wave_number : array_like
        Positive wave number in rad/m.
    depth : array_like
        Positive still-water depth in metres.
    gravity : array_like, optional
        Gravitational acceleration in m/s^2.
    phase_offset : array_like, optional
        Initial phase in radians.

    Returns
    -------
    float or numpy.ndarray
        Stream function in m^2/s.

    Notes
    -----
    Equation:

        psi = (g*a/omega)*S(z)*cos(theta)

    Convention:

        u = d(psi)/dz
        w = -d(psi)/dx

    The stream function is zero at the seabed.
    Instantaneous streamlines are not particle trajectories
    in this unsteady flow.
    """
    a = validate_non_negative(amplitude, "Wave amplitude")
    g = validate_positive(gravity, "Gravity")

    omega = dispersion_angular_frequency(
        wave_number,
        depth,
        g,
    )

    omega = validate_positive(omega, "Angular frequency")

    theta = wave_phase(
        x,
        time,
        wave_number,
        omega,
        phase_offset,
    )

    s = sinh_depth_factor(wave_number, z, depth)

    with np.errstate(over="ignore", invalid="ignore"):
        result = (g * a / omega) * s * np.cos(theta)

    return _finite_result(result, "Stream function")


def stream_function_from_period(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    period: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
    method: str = "newton",
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> float | np.ndarray:
    """Calculate the Airy stream function from wave period.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude in metres.
    x, z : array_like
        Horizontal and vertical coordinates in metres.
        Vertical coordinates must satisfy -h <= z <= 0.
    time : array_like
        Time in seconds.
    period : array_like
        Positive wave period in seconds.
    depth : array_like
        Positive still-water depth in metres.
    gravity : array_like, optional
        Gravitational acceleration in m/s^2.
    phase_offset : array_like, optional
        Initial phase in radians.
    method : {"newton", "bisection"}, optional
        Dispersion solver method.
    tolerance : float, optional
        Relative dispersion residual tolerance.
    max_iterations : int, optional
        Maximum dispersion solver evaluations.

    Returns
    -------
    float or numpy.ndarray
        Stream function in m^2/s.

    Notes
    -----
    Uses the finite-depth dispersion solver.
    """
    k = solve_wave_number(
        period,
        depth,
        gravity,
        method=method,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )

    return stream_function(
        amplitude,
        x,
        z,
        time,
        k,
        depth,
        gravity,
        phase_offset=phase_offset,
    )


def surface_elevation_time_derivative(
    amplitude: ArrayLike,
    x: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    angular_frequency: ArrayLike,
    phase_offset: ArrayLike = 0.0,
) -> float | np.ndarray:
    """Calculate the time derivative of surface elevation.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude in metres.
    x : array_like
        Horizontal position in metres.
    time : array_like
        Time in seconds.
    wave_number : array_like
        Positive wave number in rad/m.
    angular_frequency : array_like
        Positive angular frequency in rad/s.
    phase_offset : array_like, optional
        Initial phase in radians.

    Returns
    -------
    float or numpy.ndarray
        Surface elevation time derivative in m/s.

    Notes
    -----
    Equation:

        d(eta)/dt = a*omega*sin(theta)

    Under the linear kinematic free-surface condition,
    this equals vertical fluid velocity evaluated at z = 0.
    """
    a = validate_non_negative(amplitude, "Wave amplitude")

    omega = validate_positive(
        angular_frequency,
        "Angular frequency",
    )

    theta = wave_phase(
        x,
        time,
        wave_number,
        omega,
        phase_offset,
    )

    with np.errstate(over="ignore", invalid="ignore"):
        result = a * omega * np.sin(theta)

    return _finite_result(
        result,
        "Surface elevation time derivative",
    )
