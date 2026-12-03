
"""Hydrodynamic loading under prescribed wave and current conditions.

This module uses linear wave kinematics and steady-current
superposition. Current-modified wave dispersion and nonlinear
wave-current coupling are not included.

All dimensional inputs and outputs use SI units.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from fluidmec.core._validation import (
    as_float_array,
    format_output,
    validate_non_negative,
    validate_positive,
)
from fluidmec.core.constants import (
    ENGINEERING_GRAVITY,
    SEAWATER_DENSITY,
)
from fluidmec.waves import (
    horizontal_particle_acceleration,
    horizontal_particle_velocity,
    solve_wave_number,
)

from .morison import (
    drag_force_per_unit_length,
    morison_force_components,
)


def combined_velocity(
    wave_velocity: ArrayLike,
    current_velocity: ArrayLike = 0.0,
) -> float | np.ndarray:
    r"""Calculate combined signed wave and current velocity [m/s].

    .. math::
        u = u_w + U_c

    Inputs must represent velocity components along
    the same coordinate direction.
    """
    uw = as_float_array(wave_velocity, "wave_velocity")
    uc = as_float_array(current_velocity, "current_velocity")

    return format_output(uw + uc)


def combined_acceleration(
    wave_acceleration: ArrayLike,
    current_velocity: ArrayLike = 0.0,
) -> float | np.ndarray:
    """Return combined local acceleration [m/s^2].

    The prescribed current is steady and therefore has
    zero local time derivative.

    Current velocity determines the broadcast shape but
    does not directly change the local acceleration.

    Advective acceleration is not included.
    """
    aw = as_float_array(
        wave_acceleration, "wave_acceleration"
    )
    uc = as_float_array(
        current_velocity, "current_velocity"
    )

    aw, _ = np.broadcast_arrays(aw, uc)

    return format_output(aw.copy())


def current_velocity_ratio(
    wave_velocity_amplitude: ArrayLike,
    current_velocity: ArrayLike,
) -> float | np.ndarray:
    r"""Calculate signed current-to-wave velocity ratio.

    .. math::
        R_c = U_c / U_m

    Wave velocity amplitude must be strictly positive.
    """
    um = as_float_array(
        wave_velocity_amplitude,
        "wave_velocity_amplitude",
    )
    uc = as_float_array(
        current_velocity, "current_velocity"
    )

    validate_positive(um, "wave_velocity_amplitude")

    return format_output(uc / um)


def velocity_extrema(
    wave_velocity_amplitude: ArrayLike,
    current_velocity: ArrayLike = 0.0,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Return minimum and maximum signed velocity [m/s].

    Assumes a complete sinusoidal wave cycle.

    Returns
    -------
    tuple
        Minimum velocity and maximum velocity.
    """
    um = as_float_array(
        wave_velocity_amplitude,
        "wave_velocity_amplitude",
    )
    uc = as_float_array(
        current_velocity, "current_velocity"
    )

    validate_non_negative(um, "wave_velocity_amplitude")

    return (
        format_output(uc - um),
        format_output(uc + um),
    )


def peak_absolute_velocity(
    wave_velocity_amplitude: ArrayLike,
    current_velocity: ArrayLike = 0.0,
) -> float | np.ndarray:
    r"""Calculate maximum absolute velocity over a wave cycle.

    .. math::
        |u|_{max} = U_m + |U_c|

    Returns velocity in m/s.
    """
    minimum, maximum = velocity_extrema(
        wave_velocity_amplitude=wave_velocity_amplitude,
        current_velocity=current_velocity,
    )

    return format_output(
        np.maximum(
            np.abs(minimum),
            np.abs(maximum),
        )
    )


def flow_reversal_regime(
    wave_velocity_amplitude: ArrayLike,
    current_velocity: ArrayLike = 0.0,
    *,
    tolerance: float = 1e-12,
) -> str | np.ndarray:
    """Classify flow direction over a sinusoidal wave cycle.

    Parameters
    ----------
    wave_velocity_amplitude : array_like
        Non-negative wave velocity amplitude [m/s].
    current_velocity : array_like
        Signed steady current velocity [m/s].
    tolerance : float
        Absolute velocity classification tolerance [m/s].

    Returns
    -------
    str or ndarray
        no_flow, reversing_flow, touches_zero,
        unidirectional_positive or unidirectional_negative.
    """
    um = as_float_array(
        wave_velocity_amplitude,
        "wave_velocity_amplitude",
    )
    uc = as_float_array(
        current_velocity, "current_velocity"
    )
    tol = as_float_array(tolerance, "tolerance")

    validate_non_negative(um, "wave_velocity_amplitude")

    if tol.ndim != 0 or float(tol) < 0.0:
        raise ValueError(
            "tolerance must be a non-negative scalar."
        )

    magnitude = np.abs(uc)
    no_flow = (um <= tol) & (magnitude <= tol)

    result = np.where(
        no_flow,
        "no_flow",
        np.where(
            magnitude < um - tol,
            "reversing_flow",
            np.where(
                np.abs(magnitude - um) <= tol,
                "touches_zero",
                np.where(
                    uc > 0.0,
                    "unidirectional_positive",
                    "unidirectional_negative",
                ),
            ),
        ),
    )

    if result.ndim == 0:
        return str(result.item())

    return result


def power_law_current_profile(
    surface_velocity: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
    *,
    exponent: ArrayLike = 1.0 / 7.0,
) -> float | np.ndarray:
    r"""Calculate a prescribed power-law current profile [m/s].

    .. math::
        U_c(z) = U_s ((z+h)/h)^p

    Parameters
    ----------
    surface_velocity : array_like
        Signed current velocity at still water level [m/s].
    z : array_like
        Elevation relative to still water level [m].
    depth : array_like
        Positive water depth [m].
    exponent : array_like
        Positive empirical profile exponent.

    Notes
    -----
    Valid only within the mean water column:
    -depth <= z <= 0.

    The profile is empirical and is not a turbulence model.
    """
    us = as_float_array(
        surface_velocity, "surface_velocity"
    )
    elevation = as_float_array(z, "z")
    h = as_float_array(depth, "depth")
    p = as_float_array(exponent, "exponent")

    validate_positive(h, "depth")
    validate_positive(p, "exponent")

    if np.any((elevation < -h) | (elevation > 0.0)):
        raise ValueError(
            "z must lie within the mean water column "
            "[-depth, 0]."
        )

    relative_height = (elevation + h) / h

    return format_output(
        us * np.power(relative_height, p)
    )


def drag_amplification_factor(
    wave_velocity_amplitude: ArrayLike,
    current_velocity: ArrayLike = 0.0,
) -> float | np.ndarray:
    r"""Return peak absolute drag amplification.

    .. math::
        A_D = (1 + |U_c/U_m|)^2

    Assumes unchanged density, diameter and positive
    drag coefficient between the two loading cases.

    Wave velocity amplitude must be strictly positive.
    """
    ratio = current_velocity_ratio(
        wave_velocity_amplitude=wave_velocity_amplitude,
        current_velocity=current_velocity,
    )

    return format_output(
        (1.0 + np.abs(ratio)) ** 2
    )


def wave_current_drag(
    wave_velocity: ArrayLike,
    current_velocity: ArrayLike,
    diameter: ArrayLike,
    drag_coefficient: ArrayLike = 1.0,
    density: ArrayLike = SEAWATER_DENSITY,
) -> float | np.ndarray:
    """Calculate signed combined drag force per length [N/m].

    The wave and current velocities are added before
    applying the nonlinear Morison drag equation.
    """
    velocity = combined_velocity(
        wave_velocity=wave_velocity,
        current_velocity=current_velocity,
    )

    return drag_force_per_unit_length(
        velocity=velocity,
        diameter=diameter,
        drag_coefficient=drag_coefficient,
        density=density,
    )


def peak_wave_current_drag(
    wave_velocity_amplitude: ArrayLike,
    current_velocity: ArrayLike,
    diameter: ArrayLike,
    drag_coefficient: ArrayLike = 1.0,
    density: ArrayLike = SEAWATER_DENSITY,
) -> float | np.ndarray:
    """Calculate peak absolute combined drag [N/m].

    Assumes sinusoidal wave velocity, steady current and
    constant hydrodynamic coefficients.

    This is the drag peak, not the total Morison force peak.
    """
    peak_velocity = peak_absolute_velocity(
        wave_velocity_amplitude=wave_velocity_amplitude,
        current_velocity=current_velocity,
    )

    return drag_force_per_unit_length(
        velocity=peak_velocity,
        diameter=diameter,
        drag_coefficient=drag_coefficient,
        density=density,
    )


def wave_current_force_components(
    wave_velocity: ArrayLike,
    wave_acceleration: ArrayLike,
    current_velocity: ArrayLike,
    diameter: ArrayLike,
    drag_coefficient: ArrayLike = 1.0,
    inertia_coefficient: ArrayLike = 2.0,
    density: ArrayLike = SEAWATER_DENSITY,
) -> tuple[
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
]:
    """Calculate combined wave-current Morison forces.

    Returns
    -------
    tuple
        Signed drag, inertia and total force per unit
        length [N/m].

    Notes
    -----
    Uses local wave acceleration and prescribed steady
    current. Does not include advective acceleration.
    """
    velocity = combined_velocity(
        wave_velocity=wave_velocity,
        current_velocity=current_velocity,
    )

    acceleration = combined_acceleration(
        wave_acceleration=wave_acceleration,
        current_velocity=current_velocity,
    )

    return morison_force_components(
        velocity=velocity,
        acceleration=acceleration,
        diameter=diameter,
        drag_coefficient=drag_coefficient,
        inertia_coefficient=inertia_coefficient,
        density=density,
    )


def wave_current_force_from_period(
    wave_height: ArrayLike,
    period: ArrayLike,
    depth: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    current_velocity: ArrayLike,
    diameter: ArrayLike,
    drag_coefficient: ArrayLike = 1.0,
    inertia_coefficient: ArrayLike = 2.0,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
    method: str = "newton",
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> tuple[
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
]:
    """Calculate wave-current loading from wave parameters.

    Parameters
    ----------
    wave_height : array_like
        Regular wave height [m].
    period : array_like
        Wave period [s].
    depth : array_like
        Water depth [m].
    x : array_like
        Horizontal position [m].
    z : array_like
        Elevation relative to still water level [m].
    time : array_like
        Time [s].
    current_velocity : array_like
        Prescribed signed current velocity [m/s].
    diameter : array_like
        Cylinder diameter [m].
    drag_coefficient : array_like
        Morison drag coefficient.
    inertia_coefficient : array_like
        Morison inertia coefficient.
    density : array_like
        Fluid density [kg/m^3].
    gravity : array_like
        Gravitational acceleration [m/s^2].
    phase_offset : array_like
        Wave phase offset [rad].

    Returns
    -------
    tuple
        Drag, inertia and total force per length [N/m].

    Notes
    -----
    Wave number is calculated using still-water dispersion.
    Current-induced changes to wave propagation are neglected.
    """
    height = as_float_array(
        wave_height, "wave_height"
    )

    validate_non_negative(height, "wave_height")

    amplitude = height / 2.0

    k = solve_wave_number(
        period=period,
        depth=depth,
        gravity=gravity,
        method=method,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )

    velocity = horizontal_particle_velocity(
        amplitude=amplitude,
        x=x,
        z=z,
        time=time,
        wave_number=k,
        depth=depth,
        gravity=gravity,
        phase_offset=phase_offset,
    )

    acceleration = horizontal_particle_acceleration(
        amplitude=amplitude,
        x=x,
        z=z,
        time=time,
        wave_number=k,
        depth=depth,
        gravity=gravity,
        phase_offset=phase_offset,
    )

    return wave_current_force_components(
        wave_velocity=velocity,
        wave_acceleration=acceleration,
        current_velocity=current_velocity,
        diameter=diameter,
        drag_coefficient=drag_coefficient,
        inertia_coefficient=inertia_coefficient,
        density=density,
    )
