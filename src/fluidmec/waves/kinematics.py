"""First-order particle kinematics beneath linear progressive gravity waves.

This module evaluates Eulerian fluid velocity, first-order acceleration,
and approximate Lagrangian orbital displacement using Airy wave theory.

Coordinate convention
---------------------
x : horizontal coordinate, positive in the propagation direction.
z : vertical coordinate, positive upwards from still water level.
h : positive water depth, with the seabed located at z = -h.

Physical assumptions
--------------------
- Incompressible, inviscid and irrotational fluid.
- Small-amplitude, two-dimensional progressive gravity waves.
- Constant water depth and an impermeable horizontal seabed.
- No background current or surface tension.
- First-order linearisation of the free-surface boundary conditions.
- Convective acceleration and second-order Stokes drift are neglected.

All dimensional inputs and outputs use SI units. NumPy broadcasting
is supported throughout the public API.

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

from .airy import cosh_depth_factor, sinh_depth_factor, wave_phase
from .dispersion import dispersion_angular_frequency

ScalarOrArray = float | np.ndarray
ComponentPair = tuple[ScalarOrArray, ScalarOrArray]


def _finite_output(
    value: ArrayLike,
    name: str,
) -> ScalarOrArray:
    """Return a finite scalar or array, rejecting numerical overflow."""
    result = np.asarray(value, dtype=float)

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} exceeds the supported numerical range.")

    return format_output(result)


def _orbital_components(
    amplitude: ArrayLike,
    wave_number: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate orbital semi-axes using stable Airy depth factors."""
    a = validate_non_negative(amplitude, "Wave amplitude")
    k = validate_positive(wave_number, "Wave number")
    h = validate_positive(depth, "Water depth")

    c = cosh_depth_factor(k, z, h)
    s = sinh_depth_factor(k, z, h)

    with np.errstate(
        over="ignore",
        under="ignore",
        divide="ignore",
        invalid="ignore",
    ):
        kh = k * h
        denominator = np.tanh(kh)

        if np.any(denominator <= 0.0):
            raise ValueError(
                "Dimensionless water depth is below the supported numerical range."
            )

        horizontal = a * (c / denominator)
        vertical = a * (s / denominator)

    horizontal = _finite_output(horizontal, "Horizontal orbital amplitude")
    vertical = _finite_output(vertical, "Vertical orbital amplitude")

    horizontal, vertical = np.broadcast_arrays(horizontal, vertical)

    return horizontal, vertical


def _kinematic_state(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike,
    phase_offset: ArrayLike,
) -> tuple[np.ndarray, ...]:
    """Return broadcast-compatible orbital and phase quantities."""
    g = validate_positive(gravity, "Gravity")

    omega = validate_positive(
        dispersion_angular_frequency(wave_number, depth, g),
        "Angular frequency",
    )

    horizontal, vertical = _orbital_components(amplitude, wave_number, z, depth)

    theta = wave_phase(x, time, wave_number, omega, phase_offset)

    return tuple(
        np.broadcast_arrays(
            horizontal,
            vertical,
            omega,
            np.sin(theta),
            np.cos(theta),
        )
    )


def horizontal_orbital_amplitude(
    amplitude: ArrayLike,
    wave_number: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
) -> ScalarOrArray:
    """Calculate the horizontal particle orbital semi-axis.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude a [m].
    wave_number : array_like
        Positive angular wave number k [rad/m].
    z : array_like
        Mean vertical particle coordinate [m], satisfying -h <= z <= 0.
    depth : array_like
        Positive still-water depth h [m].

    Returns
    -------
    float or ndarray
        Horizontal displacement amplitude Ax [m].

    Notes
    -----
    Ax = a*cosh(k*(z+h))/sinh(k*h).

    Stable exponential depth factors are used instead of directly
    evaluating potentially overflowing hyperbolic functions.
    """
    horizontal, _ = _orbital_components(amplitude, wave_number, z, depth)

    return format_output(horizontal)


def vertical_orbital_amplitude(
    amplitude: ArrayLike,
    wave_number: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
) -> ScalarOrArray:
    """Calculate the vertical particle orbital semi-axis.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude a [m].
    wave_number : array_like
        Positive angular wave number k [rad/m].
    z : array_like
        Mean vertical coordinate [m], satisfying -h <= z <= 0.
    depth : array_like
        Positive water depth h [m].

    Returns
    -------
    float or ndarray
        Vertical displacement amplitude Az [m].

    Notes
    -----
    Az = a*sinh(k*(z+h))/sinh(k*h).

    Az is zero at the impermeable seabed and equals a at the
    still-water level, within floating-point accuracy.
    """
    _, vertical = _orbital_components(amplitude, wave_number, z, depth)

    return format_output(vertical)


def particle_velocity(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
) -> ComponentPair:
    """Calculate horizontal and vertical Eulerian fluid velocities.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude a [m].
    x : array_like
        Horizontal evaluation coordinate [m].
    z : array_like
        Vertical coordinate [m], satisfying -h <= z <= 0.
    time : array_like
        Evaluation time [s].
    wave_number : array_like
        Positive wave number k [rad/m].
    depth : array_like
        Positive water depth h [m].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    phase_offset : array_like, optional
        Initial wave phase offset [rad].

    Returns
    -------
    tuple of float or ndarray
        Horizontal velocity u and vertical velocity w [m/s].

    Notes
    -----
    theta = k*x - omega*t + phase_offset.
    u = omega*Ax*cos(theta).
    w = omega*Az*sin(theta).

    Angular frequency is calculated from the linear dispersion relation.
    Evaluation is restricted to the mean water column.
    """
    ax, az, omega, sine, cosine = _kinematic_state(
        amplitude,
        x,
        z,
        time,
        wave_number,
        depth,
        gravity,
        phase_offset,
    )

    with np.errstate(over="ignore", invalid="ignore"):
        u = ax * omega * cosine
        w = az * omega * sine

    return (
        _finite_output(u, "Horizontal particle velocity"),
        _finite_output(w, "Vertical particle velocity"),
    )


def horizontal_particle_velocity(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
) -> ScalarOrArray:
    """Calculate the horizontal Eulerian velocity u [m/s].

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude [m].
    x, z : array_like
        Horizontal and vertical coordinates [m].
        The vertical coordinate must satisfy -depth <= z <= 0.
    time : array_like
        Evaluation time [s].
    wave_number : array_like
        Positive wave number [rad/m].
    depth : array_like
        Positive water depth [m].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    phase_offset : array_like, optional
        Initial phase offset [rad].

    Returns
    -------
    float or ndarray
        u = omega*Ax*cos(theta), in m/s.

    See Also
    --------
    particle_velocity : Evaluate both velocity components.
    """
    u, _ = particle_velocity(
        amplitude,
        x,
        z,
        time,
        wave_number,
        depth,
        gravity,
        phase_offset=phase_offset,
    )

    return u


def vertical_particle_velocity(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
) -> ScalarOrArray:
    """Calculate the vertical Eulerian velocity w [m/s].

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude [m].
    x, z : array_like
        Horizontal and vertical coordinates [m].
        The vertical coordinate must satisfy -depth <= z <= 0.
    time : array_like
        Evaluation time [s].
    wave_number : array_like
        Positive wave number [rad/m].
    depth : array_like
        Positive water depth [m].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    phase_offset : array_like, optional
        Initial phase offset [rad].

    Returns
    -------
    float or ndarray
        w = omega*Az*sin(theta), in m/s.

    Notes
    -----
    Vertical velocity is zero at the impermeable seabed.
    """
    _, w = particle_velocity(
        amplitude,
        x,
        z,
        time,
        wave_number,
        depth,
        gravity,
        phase_offset=phase_offset,
    )

    return w


def particle_acceleration(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
) -> ComponentPair:
    """Calculate first-order horizontal and vertical accelerations.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude [m].
    x, z : array_like
        Horizontal and vertical evaluation coordinates [m].
        The vertical coordinate must satisfy -depth <= z <= 0.
    time : array_like
        Evaluation time [s].
    wave_number : array_like
        Positive wave number [rad/m].
    depth : array_like
        Positive water depth [m].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    phase_offset : array_like, optional
        Initial phase offset [rad].

    Returns
    -------
    tuple of float or ndarray
        Horizontal and vertical accelerations [m/s^2].

    Notes
    -----
    ax = omega^2*Ax*sin(theta).
    az = -omega^2*Az*cos(theta).

    These are local time derivatives of the Eulerian velocity.
    They approximate material acceleration to first order in
    wave amplitude. Convective acceleration is not included.
    """
    ax, az, omega, sine, cosine = _kinematic_state(
        amplitude,
        x,
        z,
        time,
        wave_number,
        depth,
        gravity,
        phase_offset,
    )

    with np.errstate(over="ignore", invalid="ignore"):
        horizontal = (ax * omega) * omega * sine
        vertical = -(az * omega) * omega * cosine

    return (
        _finite_output(horizontal, "Horizontal acceleration"),
        _finite_output(vertical, "Vertical acceleration"),
    )


def horizontal_particle_acceleration(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
) -> ScalarOrArray:
    """Calculate first-order horizontal acceleration [m/s^2].

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude [m].
    x, z : array_like
        Evaluation coordinates [m], with -depth <= z <= 0.
    time : array_like
        Evaluation time [s].
    wave_number : array_like
        Positive wave number [rad/m].
    depth : array_like
        Positive water depth [m].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    phase_offset : array_like, optional
        Initial phase offset [rad].

    Returns
    -------
    float or ndarray
        Horizontal local acceleration du/dt [m/s^2].

    See Also
    --------
    particle_acceleration : Evaluate both acceleration components.
    """
    horizontal, _ = particle_acceleration(
        amplitude,
        x,
        z,
        time,
        wave_number,
        depth,
        gravity,
        phase_offset=phase_offset,
    )

    return horizontal


def vertical_particle_acceleration(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
) -> ScalarOrArray:
    """Calculate first-order vertical acceleration [m/s^2].

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude [m].
    x, z : array_like
        Evaluation coordinates [m], with -depth <= z <= 0.
    time : array_like
        Evaluation time [s].
    wave_number : array_like
        Positive wave number [rad/m].
    depth : array_like
        Positive water depth [m].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    phase_offset : array_like, optional
        Initial phase offset [rad].

    Returns
    -------
    float or ndarray
        Vertical local acceleration dw/dt [m/s^2].

    Notes
    -----
    Vertical acceleration is zero at the mean seabed.
    Convective acceleration is neglected.
    """
    _, vertical = particle_acceleration(
        amplitude,
        x,
        z,
        time,
        wave_number,
        depth,
        gravity,
        phase_offset=phase_offset,
    )

    return vertical


def particle_displacement(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
) -> ComponentPair:
    """Calculate first-order displacement from mean particle position.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude [m].
    x, z : array_like
        Mean particle coordinates [m], with -depth <= z <= 0.
    time : array_like
        Evaluation time [s].
    wave_number : array_like
        Positive wave number [rad/m].
    depth : array_like
        Positive water depth [m].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    phase_offset : array_like, optional
        Initial phase offset [rad].

    Returns
    -------
    tuple of float or ndarray
        Horizontal displacement xi and vertical displacement zeta [m].

    Notes
    -----
    xi = -Ax*sin(theta).
    zeta = Az*cos(theta).

    The integration constants are chosen to produce zero-mean
    displacements over one complete wave period.

    This is a first-order analytical orbital approximation, not
    numerical integration of the full Lagrangian particle equations.
    Stokes drift is excluded.
    """
    ax, az, _, sine, cosine = _kinematic_state(
        amplitude,
        x,
        z,
        time,
        wave_number,
        depth,
        gravity,
        phase_offset,
    )

    return (
        _finite_output(-ax * sine, "Horizontal displacement"),
        _finite_output(az * cosine, "Vertical displacement"),
    )


def particle_position(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
) -> ComponentPair:
    """Calculate approximate first-order particle coordinates.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude [m].
    x, z : array_like
        Mean particle coordinates [m], with -depth <= z <= 0.
    time : array_like
        Evaluation time [s].
    wave_number : array_like
        Positive wave number [rad/m].
    depth : array_like
        Positive water depth [m].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    phase_offset : array_like, optional
        Initial phase offset [rad].

    Returns
    -------
    tuple of float or ndarray
        Instantaneous first-order coordinates xp and zp [m].

    Notes
    -----
    xp = x + xi.
    zp = z + zeta.

    The returned coordinates are not clipped to the mean water
    column. In particular, surface particles may move above z = 0.

    The approximation does not enforce nonlinear free-surface
    geometry or detect particle crossings outside its validity range.
    """
    xi, zeta = particle_displacement(
        amplitude,
        x,
        z,
        time,
        wave_number,
        depth,
        gravity,
        phase_offset=phase_offset,
    )

    with np.errstate(over="ignore", invalid="ignore"):
        xp = as_float_array(x, "Horizontal coordinate") + xi
        zp = as_float_array(z, "Vertical coordinate") + zeta

    return (
        _finite_output(xp, "Horizontal particle position"),
        _finite_output(zp, "Vertical particle position"),
    )


def orbital_velocity_amplitudes(
    amplitude: ArrayLike,
    wave_number: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> ComponentPair:
    """Calculate maximum absolute component velocities over a cycle.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude [m].
    wave_number : array_like
        Positive wave number [rad/m].
    z : array_like
        Vertical coordinate [m], with -depth <= z <= 0.
    depth : array_like
        Positive water depth [m].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].

    Returns
    -------
    tuple of float or ndarray
        Horizontal and vertical velocity amplitudes [m/s].

    Notes
    -----
    Umax = omega*Ax.
    Wmax = omega*Az.

    The two component maxima generally occur at different phases.
    They must not be combined as simultaneous velocity components.
    """
    ax, az = _orbital_components(amplitude, wave_number, z, depth)

    omega = validate_positive(
        dispersion_angular_frequency(wave_number, depth, gravity),
        "Angular frequency",
    )

    with np.errstate(over="ignore", invalid="ignore"):
        u_max = ax * omega
        w_max = az * omega

    return (
        _finite_output(u_max, "Horizontal velocity amplitude"),
        _finite_output(w_max, "Vertical velocity amplitude"),
    )


def orbital_acceleration_amplitudes(
    amplitude: ArrayLike,
    wave_number: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> ComponentPair:
    """Calculate maximum absolute first-order accelerations.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude [m].
    wave_number : array_like
        Positive wave number [rad/m].
    z : array_like
        Vertical coordinate [m], with -depth <= z <= 0.
    depth : array_like
        Positive water depth [m].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].

    Returns
    -------
    tuple of float or ndarray
        Horizontal and vertical acceleration amplitudes [m/s^2].

    Notes
    -----
    Ax_acceleration = omega^2*Ax.
    Az_acceleration = omega^2*Az.

    The results exclude nonlinear convective acceleration.
    """
    u_max, w_max = orbital_velocity_amplitudes(
        amplitude, wave_number, z, depth, gravity
    )

    omega = validate_positive(
        dispersion_angular_frequency(wave_number, depth, gravity),
        "Angular frequency",
    )

    with np.errstate(over="ignore", invalid="ignore"):
        ax_max = np.asarray(u_max) * omega
        az_max = np.asarray(w_max) * omega

    return (
        _finite_output(ax_max, "Horizontal acceleration amplitude"),
        _finite_output(az_max, "Vertical acceleration amplitude"),
    )
