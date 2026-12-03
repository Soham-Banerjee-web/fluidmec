
"""Distributed hydrodynamic loading on straight circular members.

All physical quantities use SI units. Cartesian vectors
use the final array axis. Integration is performed over
actual submerged structural member length.
"""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral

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
from fluidmec.hydrodynamics.orientation import (
    member_length,
    member_unit_vector,
    vector_morison_force_components,
)
from fluidmec.waves import (
    particle_acceleration,
    particle_velocity,
    solve_wave_number,
)

__all__ = [
    "member_coordinates",
    "submerged_member_interval",
    "submerged_member_length",
    "submerged_member_endpoints",
    "trapezoidal_weights",
    "simpson_weights",
    "gauss_legendre_weights",
    "integrate_distributed_load",
    "integrate_member_loading",
    "wave_current_member_force",
]


def _scalar(value: ArrayLike, name: str) -> float:
    """Validate a finite scalar."""
    array = as_float_array(value, name)

    if array.ndim != 0:
        raise ValueError(f"{name} must be a scalar.")

    return float(array)


def _positive_scalar(
    value: ArrayLike,
    name: str,
) -> float:
    """Validate a strictly positive scalar."""
    result = _scalar(value, name)
    validate_positive(result, name)
    return result


def _non_negative_scalar(
    value: ArrayLike,
    name: str,
) -> float:
    """Validate a nonnegative scalar."""
    result = _scalar(value, name)
    validate_non_negative(result, name)
    return result


def _endpoints(
    start: ArrayLike,
    end: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate one straight structural member."""
    start = as_float_array(start, "start")
    end = as_float_array(end, "end")

    if start.shape != (3,) or end.shape != (3,):
        raise ValueError(
            "start and end must each have shape (3,)."
        )

    length = member_length(start, end)

    if not np.isfinite(length):
        raise ValueError("Member length must be finite.")

    return start, end


def _point_count(
    points: int,
    minimum: int,
) -> int:
    """Validate a quadrature point count."""
    if (
        isinstance(points, bool)
        or not isinstance(points, Integral)
        or points < minimum
    ):
        raise ValueError(
            f"points must be an integer >= {minimum}."
        )

    return int(points)


def _integration_bounds(
    lower: float,
    upper: float,
) -> tuple[float, float]:
    """Validate increasing integration limits."""
    lower = _scalar(lower, "lower")
    upper = _scalar(upper, "upper")

    if upper < lower:
        raise ValueError(
            "upper must be greater than or equal to lower."
        )

    return lower, upper


def member_coordinates(
    start: ArrayLike,
    end: ArrayLike,
    fraction: ArrayLike,
) -> np.ndarray:
    """Calculate Cartesian coordinates along a member.

    Parameters
    ----------
    start, end : array_like
        Member endpoints in metres, shape (3,).
    fraction : array_like
        Normalised member coordinate between zero and one.

    Returns
    -------
    ndarray
        Cartesian coordinates in metres, shape (..., 3).
    """
    start, end = _endpoints(start, end)
    fraction = as_float_array(fraction, "fraction")

    if np.any((fraction < 0) | (fraction > 1)):
        raise ValueError(
            "fraction must lie between zero and one."
        )

    return start + fraction[..., None] * (end - start)


def submerged_member_interval(
    start: ArrayLike,
    end: ArrayLike,
    depth: float,
    *,
    water_level: float = 0.0,
) -> tuple[float, float] | None:
    """Find the normalised submerged member interval.

    Parameters
    ----------
    start, end : array_like
        Member endpoints in metres.
    depth : float
        Water depth in metres.
    water_level : float
        Global elevation of the mean water surface.

    Returns
    -------
    tuple of float or None
        Increasing normalised integration limits.
        None indicates no positive submerged length.

    Notes
    -----
    The seabed elevation is water_level - depth.
    Horizontal members on either boundary are included.
    """
    start, end = _endpoints(start, end)

    depth = _positive_scalar(depth, "depth")
    surface = _scalar(water_level, "water_level")
    bed = surface - depth

    za = float(start[2])
    zb = float(end[2])
    dz = zb - za

    if dz == 0:
        if bed <= za <= surface:
            return 0.0, 1.0
        return None

    crossing_bed = (bed - za) / dz
    crossing_surface = (surface - za) / dz

    lower = max(
        0.0,
        min(crossing_bed, crossing_surface),
    )

    upper = min(
        1.0,
        max(crossing_bed, crossing_surface),
    )

    if upper <= lower:
        return None

    return float(lower), float(upper)


def submerged_member_length(
    start: ArrayLike,
    end: ArrayLike,
    depth: float,
    *,
    water_level: float = 0.0,
) -> float:
    """Calculate actual submerged member length in metres."""
    interval = submerged_member_interval(
        start,
        end,
        depth,
        water_level=water_level,
    )

    if interval is None:
        return 0.0

    lower, upper = interval

    return float(
        member_length(start, end) * (upper - lower)
    )


def submerged_member_endpoints(
    start: ArrayLike,
    end: ArrayLike,
    depth: float,
    *,
    water_level: float = 0.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the endpoints of the submerged member portion."""
    interval = submerged_member_interval(
        start,
        end,
        depth,
        water_level=water_level,
    )

    if interval is None:
        return None

    coordinates = member_coordinates(
        start,
        end,
        interval,
    )

    return coordinates[0], coordinates[1]


def trapezoidal_weights(
    lower: float,
    upper: float,
    points: int = 101,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate composite trapezoidal nodes and weights.

    points includes both interval endpoints.
    """
    lower, upper = _integration_bounds(lower, upper)
    points = _point_count(points, 2)

    nodes = np.linspace(lower, upper, points)

    spacing = (upper - lower) / (points - 1)

    weights = np.full(points, spacing)
    weights[[0, -1]] *= 0.5

    return nodes, weights


def simpson_weights(
    lower: float,
    upper: float,
    points: int = 101,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate composite Simpson nodes and weights.

    An odd number of points is required, corresponding
    to an even number of intervals.
    """
    lower, upper = _integration_bounds(lower, upper)
    points = _point_count(points, 3)

    if points % 2 == 0:
        raise ValueError(
            "Simpson integration requires odd points."
        )

    nodes = np.linspace(lower, upper, points)

    spacing = (upper - lower) / (points - 1)

    weights = np.ones(points)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    weights *= spacing / 3.0

    return nodes, weights


def gauss_legendre_weights(
    lower: float,
    upper: float,
    points: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate Gauss-Legendre nodes and weights.

    NumPy's polynomial quadrature implementation is used.
    The supported point count is limited to 100.
    """
    lower, upper = _integration_bounds(lower, upper)
    points = _point_count(points, 1)

    if points > 100:
        raise ValueError(
            "Gauss-Legendre points must not exceed 100."
        )

    nodes, weights = np.polynomial.legendre.leggauss(
        points
    )

    half = (upper - lower) / 2.0
    midpoint = lower + half

    return (
        midpoint + half * nodes,
        half * weights,
    )


def _quadrature(
    lower: float,
    upper: float,
    points: int,
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Select a supported numerical quadrature rule."""
    methods = {
        "trapezoidal": trapezoidal_weights,
        "simpson": simpson_weights,
        "gauss": gauss_legendre_weights,
    }

    if method not in methods:
        raise ValueError(
            "method must be trapezoidal, simpson or gauss."
        )

    return methods[method](lower, upper, points)


def integrate_distributed_load(
    load: ArrayLike,
    weights: ArrayLike,
    *,
    axis: int = 0,
) -> float | np.ndarray:
    """Integrate sampled scalar or vector distributed loads.

    Parameters
    ----------
    load : array_like
        Distributed loads, normally in N/m.
    weights : array_like
        One-dimensional physical quadrature weights in m.
    axis : int
        Integration axis of the load array.

    Returns
    -------
    float or ndarray
        Integrated loads, normally in N.
    """
    load = as_float_array(load, "load")
    weights = as_float_array(weights, "weights")

    if weights.ndim != 1 or weights.size == 0:
        raise ValueError(
            "weights must be a nonempty 1D array."
        )

    validate_non_negative(weights, "weights")

    if (
        load.ndim == 0
        or isinstance(axis, bool)
        or not isinstance(axis, Integral)
        or not -load.ndim <= axis < load.ndim
    ):
        raise ValueError("Invalid integration axis.")

    axis = int(axis) % load.ndim

    if load.shape[axis] != weights.size:
        raise ValueError(
            "Load integration axis must match weights."
        )

    moved = np.moveaxis(load, axis, 0)

    result = np.tensordot(
        weights,
        moved,
        axes=(0, 0),
    )

    return format_output(result)


def integrate_member_loading(
    start: ArrayLike,
    end: ArrayLike,
    load_function: Callable,
    *,
    points: int = 33,
    method: str = "gauss",
    interval: tuple[float, float] = (0.0, 1.0),
) -> float | np.ndarray:
    """Integrate a callable distributed load along a member.

    Parameters
    ----------
    start, end : array_like
        Member endpoints in metres.
    load_function : callable
        Receives coordinates with shape (points, 3).
        Must return loads with the integration points
        along its first axis.
    points : int
        Number of quadrature evaluation points.
    method : str
        trapezoidal, simpson or gauss.
    interval : tuple of float
        Normalised integration limits inside [0, 1].

    Returns
    -------
    float or ndarray
        Integrated scalar or vector load.
    """
    start, end = _endpoints(start, end)

    if not callable(load_function):
        raise ValueError("load_function must be callable.")

    lower, upper = _integration_bounds(*interval)

    if lower < 0 or upper > 1:
        raise ValueError(
            "interval must lie inside [0, 1]."
        )

    nodes, weights = _quadrature(
        lower,
        upper,
        points,
        method,
    )

    coordinates = member_coordinates(
        start,
        end,
        nodes,
    )

    physical_weights = (
        weights * member_length(start, end)
    )

    load = load_function(coordinates)

    return integrate_distributed_load(
        load,
        physical_weights,
        axis=0,
    )


def wave_current_member_force(
    start: ArrayLike,
    end: ArrayLike,
    *,
    wave_height: float,
    period: float,
    depth: float,
    time: ArrayLike,
    diameter: float,
    current_velocity: float = 0.0,
    current_exponent: float | None = None,
    wave_direction: float = 0.0,
    current_direction: float = 0.0,
    drag_coefficient: float = 1.0,
    inertia_coefficient: float = 2.0,
    density: float = SEAWATER_DENSITY,
    gravity: float = ENGINEERING_GRAVITY,
    phase_offset: float = 0.0,
    points: int = 33,
    method: str = "gauss",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate wave-current Morison loading over one member.

    Parameters
    ----------
    start, end : array_like
        Global member endpoints in metres.
    wave_height : float
        Regular wave height in metres.
    period : float
        Wave period in seconds.
    depth : float
        Mean water depth in metres.
    time : array_like
        Scalar or array of times in seconds.
    diameter : float
        Constant circular member diameter in metres.
    current_velocity : float
        Signed uniform current speed, or surface speed
        when current_exponent is supplied, in m/s.
    current_exponent : float or None
        Positive exponent for a power-law current profile.
        None selects a uniform current.
    wave_direction, current_direction : float
        Horizontal propagation directions in degrees,
        measured from positive x towards positive y.
    drag_coefficient, inertia_coefficient : float
        Nonnegative Morison coefficients.
    density : float
        Fluid density in kg/m^3.
    gravity : float
        Gravitational acceleration in m/s^2.
    phase_offset : float
        Wave phase offset in radians.
    points : int
        Number of quadrature evaluation points.
    method : str
        Numerical integration method.

    Returns
    -------
    tuple of ndarray
        Integrated drag, inertia and total forces in N.
        Each array has shape time.shape + (3,).

    Notes
    -----
    Uses linear Airy kinematics, still-water dispersion,
    prescribed steady current and fixed circular members.
    Only the mean submerged member portion is integrated.
    """
    start, end = _endpoints(start, end)

    height = _non_negative_scalar(
        wave_height, "wave_height"
    )
    period = _positive_scalar(period, "period")
    depth = _positive_scalar(depth, "depth")
    diameter = _positive_scalar(diameter, "diameter")
    density = _positive_scalar(density, "density")
    gravity = _positive_scalar(gravity, "gravity")

    cd = _non_negative_scalar(
        drag_coefficient, "drag_coefficient"
    )
    cm = _non_negative_scalar(
        inertia_coefficient, "inertia_coefficient"
    )

    current = _scalar(
        current_velocity, "current_velocity"
    )

    phase = _scalar(phase_offset, "phase_offset")

    wave_angle = np.deg2rad(
        _scalar(wave_direction, "wave_direction")
    )
    current_angle = np.deg2rad(
        _scalar(current_direction, "current_direction")
    )

    if current_exponent is not None:
        current_exponent = _positive_scalar(
            current_exponent,
            "current_exponent",
        )

    time = as_float_array(time, "time")

    # Validate quadrature even for completely dry members.
    _quadrature(0.0, 1.0, points, method)

    interval = submerged_member_interval(
        start, end, depth
    )

    if interval is None:
        zero = np.zeros(time.shape + (3,))
        return zero.copy(), zero.copy(), zero.copy()

    nodes, weights = _quadrature(
        *interval,
        points,
        method,
    )

    coordinates = member_coordinates(
        start, end, nodes
    )

    physical_weights = (
        weights * member_length(start, end)
    )

    direction = member_unit_vector(start, end)

    wave_axis = np.array(
        [
            np.cos(wave_angle),
            np.sin(wave_angle),
            0.0,
        ]
    )

    current_axis = np.array(
        [
            np.cos(current_angle),
            np.sin(current_angle),
            0.0,
        ]
    )

    vertical = np.array([0.0, 0.0, 1.0])

    x_wave = coordinates @ wave_axis

    # Clipping removes tiny endpoint round-off errors.
    z = np.clip(coordinates[:, 2], -depth, 0.0)

    spatial_shape = (nodes.size,) + (1,) * time.ndim

    x_wave = x_wave.reshape(spatial_shape)
    z = z.reshape(spatial_shape)

    t = time[None, ...]

    k = solve_wave_number(
        period=period,
        depth=depth,
        gravity=gravity,
    )

    u, w = particle_velocity(
        amplitude=height / 2.0,
        x=x_wave,
        z=z,
        time=t,
        wave_number=k,
        depth=depth,
        gravity=gravity,
        phase_offset=phase,
    )

    ax, az = particle_acceleration(
        amplitude=height / 2.0,
        x=x_wave,
        z=z,
        time=t,
        wave_number=k,
        depth=depth,
        gravity=gravity,
        phase_offset=phase,
    )

    if current_exponent is None:
        profile = np.full_like(z, current)
    else:
        relative_depth = np.clip(
            (z + depth) / depth,
            0.0,
            1.0,
        )

        profile = current * (
            relative_depth**current_exponent
        )

    velocity = (
        np.asarray(u)[..., None] * wave_axis
        + np.asarray(w)[..., None] * vertical
        + profile[..., None] * current_axis
    )

    acceleration = (
        np.asarray(ax)[..., None] * wave_axis
        + np.asarray(az)[..., None] * vertical
    )

    drag, inertia, _ = vector_morison_force_components(
        velocity=velocity,
        acceleration=acceleration,
        direction=direction,
        diameter=diameter,
        drag_coefficient=cd,
        inertia_coefficient=cm,
        density=density,
    )

    total_drag = integrate_distributed_load(
        drag,
        physical_weights,
    )

    total_inertia = integrate_distributed_load(
        inertia,
        physical_weights,
    )

    return (
        total_drag,
        total_inertia,
        total_drag + total_inertia,
    )
