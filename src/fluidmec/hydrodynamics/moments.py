"""Base shear and overturning moments for offshore members.

All physical quantities use SI units.

Cartesian vectors occupy the final array axis.
Moments follow the right-hand rule.
Returned loads are applied loads, not support reactions.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from fluidmec.core._validation import (
    as_float_array,
    format_output,
)
from fluidmec.core.constants import (
    ENGINEERING_GRAVITY,
    SEAWATER_DENSITY,
)
from fluidmec.hydrodynamics.distributed import (
    _endpoints,
    _non_negative_scalar,
    _positive_scalar,
    _quadrature,
    _scalar,
    integrate_distributed_load,
    member_coordinates,
    submerged_member_interval,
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
    "moment_of_force",
    "transfer_moment",
    "base_shear",
    "vertical_resultant",
    "overturning_moment",
    "torsional_moment",
    "moment_force_contributions",
    "effective_lever_arm",
    "resultant_line_of_action",
    "integrate_distributed_moment",
    "integrate_member_force_moment",
    "wave_current_member_force_moment",
]


def _vector(
    value: ArrayLike,
    name: str,
) -> np.ndarray:
    """Validate Cartesian vectors."""
    result = as_float_array(value, name)

    if result.ndim == 0 or result.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (..., 3).")

    return result


def _reference_point(
    value: ArrayLike,
) -> np.ndarray:
    """Validate one global reference point."""
    result = _vector(value, "reference")

    if result.shape != (3,):
        raise ValueError("reference must have shape (3,).")

    return result


def moment_of_force(
    position: ArrayLike,
    force: ArrayLike,
    *,
    reference: ArrayLike = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Calculate a Cartesian moment in N m.

    Parameters
    ----------
    position : array_like
        Global force application position in metres.
    force : array_like
        Applied force vector in newtons.
    reference : array_like
        Moment reference point in metres.

    Returns
    -------
    ndarray
        Moment vector, following the right-hand rule.
    """
    position = _vector(position, "position")
    force = _vector(force, "force")
    reference = _reference_point(reference)

    return np.cross(
        position - reference,
        force,
    )


def transfer_moment(
    moment: ArrayLike,
    force: ArrayLike,
    *,
    old_reference: ArrayLike,
    new_reference: ArrayLike,
) -> np.ndarray:
    """Transfer a resultant moment to a new reference.

    The resultant force remains unchanged.
    """
    moment = _vector(moment, "moment")
    force = _vector(force, "force")

    old = _reference_point(old_reference)
    new = _reference_point(new_reference)

    return moment + np.cross(old - new, force)


def base_shear(
    force: ArrayLike,
) -> float | np.ndarray:
    """Return the horizontal resultant force in N."""
    force = _vector(force, "force")

    return format_output(np.hypot(force[..., 0], force[..., 1]))


def vertical_resultant(
    force: ArrayLike,
) -> float | np.ndarray:
    """Return the signed vertical force in N."""
    force = _vector(force, "force")

    return format_output(force[..., 2])


def overturning_moment(
    moment: ArrayLike,
) -> float | np.ndarray:
    """Return the horizontal moment magnitude in N m."""
    moment = _vector(moment, "moment")

    return format_output(np.hypot(moment[..., 0], moment[..., 1]))


def torsional_moment(
    moment: ArrayLike,
) -> float | np.ndarray:
    """Return the signed moment about the vertical axis."""
    moment = _vector(moment, "moment")

    return format_output(moment[..., 2])


def moment_force_contributions(
    position: ArrayLike,
    force: ArrayLike,
    *,
    reference: ArrayLike = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separate horizontal and vertical force moments.

    Returns
    -------
    tuple of ndarray
        Horizontal-force moment, vertical-force moment,
        and total moment, in N m.
    """
    force = _vector(force, "force")

    horizontal = force.copy()
    horizontal[..., 2] = 0.0

    vertical = np.zeros_like(force)
    vertical[..., 2] = force[..., 2]

    mh = moment_of_force(
        position,
        horizontal,
        reference=reference,
    )

    mv = moment_of_force(
        position,
        vertical,
        reference=reference,
    )

    return mh, mv, mh + mv


def effective_lever_arm(
    force: ArrayLike,
    moment: ArrayLike,
) -> float | np.ndarray:
    """Calculate the perpendicular central-axis distance.

    The moment component parallel to the resultant
    force is excluded.

    Zero resultant force has no defined lever arm.
    """
    position, _ = resultant_line_of_action(
        force,
        moment,
    )

    distance = np.hypot(
        np.hypot(position[..., 0], position[..., 1]),
        position[..., 2],
    )

    return format_output(distance)


def resultant_line_of_action(
    force: ArrayLike,
    moment: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Determine the resultant central axis.

    Parameters
    ----------
    force : array_like
        Resultant force in N.
    moment : array_like
        Resultant moment about the reference in N m.

    Returns
    -------
    position : ndarray
        Closest point on the central axis relative
        to the moment reference, in metres.
    residual_couple : ndarray
        Moment parallel to the force, in N m.

    Notes
    -----
    A zero resultant force does not define a central
    axis. Such inputs raise ValueError.
    """
    force = _vector(force, "force")
    moment = _vector(moment, "moment")

    force, moment = np.broadcast_arrays(force, moment)

    magnitude = np.hypot(
        np.hypot(force[..., 0], force[..., 1]),
        force[..., 2],
    )

    if np.any(magnitude == 0):
        raise ValueError("Zero force has no defined line of action.")

    direction = force / magnitude[..., None]

    position = np.cross(direction, moment) / magnitude[..., None]

    parallel = np.sum(
        moment * direction,
        axis=-1,
        keepdims=True,
    )

    residual_couple = parallel * direction

    return position, residual_couple


def integrate_distributed_moment(
    positions: ArrayLike,
    loads: ArrayLike,
    weights: ArrayLike,
    *,
    reference: ArrayLike = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Integrate sampled moment densities.

    Parameters
    ----------
    positions : array_like
        Global integration coordinates, shape (n, 3).
    loads : array_like
        Distributed force vectors in N/m,
        shape (n, ..., 3).
    weights : array_like
        Physical quadrature weights in metres.
    reference : array_like
        Global moment reference point.

    Returns
    -------
    ndarray
        Integrated moment in N m, shape (..., 3).
    """
    positions = _vector(positions, "positions")
    loads = _vector(loads, "loads")
    reference = _reference_point(reference)

    if positions.ndim != 2:
        raise ValueError("positions must have shape (n, 3).")

    if loads.ndim < 2 or loads.shape[0] != positions.shape[0]:
        raise ValueError("loads must have shape (n, ..., 3).")

    shape = (positions.shape[0],) + (1,) * (loads.ndim - 2) + (3,)

    lever_arms = (positions - reference).reshape(shape)

    moment_density = np.cross(
        lever_arms,
        loads,
    )

    return integrate_distributed_load(
        moment_density,
        weights,
        axis=0,
    )


def integrate_member_force_moment(
    start: ArrayLike,
    end: ArrayLike,
    load_function: Callable,
    *,
    reference: ArrayLike = (0.0, 0.0, 0.0),
    points: int = 33,
    method: str = "gauss",
    interval: tuple[float, float] = (0.0, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate a callable vector load along a member.

    The callable receives coordinates of shape (n, 3)
    and returns distributed loads of shape (n, ..., 3).

    Returns
    -------
    force : ndarray
        Integrated force in N.
    moment : ndarray
        Integrated moment in N m.
    """
    start, end = _endpoints(start, end)
    reference = _reference_point(reference)

    if not callable(load_function):
        raise ValueError("load_function must be callable.")

    lower = _scalar(interval[0], "lower")
    upper = _scalar(interval[1], "upper")

    if not 0 <= lower <= upper <= 1:
        raise ValueError("interval must lie inside [0, 1].")

    nodes, weights = _quadrature(
        lower,
        upper,
        points,
        method,
    )

    coordinates = member_coordinates(start, end, nodes)

    weights = weights * member_length(start, end)

    loads = _vector(
        load_function(coordinates),
        "loads",
    )

    moment = integrate_distributed_moment(
        coordinates,
        loads,
        weights,
        reference=reference,
    )

    force = integrate_distributed_load(loads, weights)

    return force, moment


def wave_current_member_force_moment(
    start: ArrayLike,
    end: ArrayLike,
    *,
    wave_height: float,
    period: float,
    depth: float,
    time: ArrayLike,
    diameter: float,
    reference: ArrayLike = (0.0, 0.0, 0.0),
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
) -> dict[str, np.ndarray]:
    """Calculate integrated Morison forces and moments.

    Uses mean submerged geometry, linear Airy waves,
    prescribed steady currents and fixed members.

    Wave and current directions are in degrees.
    Phase offset is in radians.

    Returns
    -------
    dict
        drag_force, inertia_force, total_force in N.

        drag_moment, inertia_moment, total_moment,
        horizontal_force_moment and
        vertical_force_moment in N m.

        Every array has shape time.shape + (3,).
    """
    start, end = _endpoints(start, end)
    reference = _reference_point(reference)

    height = _non_negative_scalar(wave_height, "wave_height")
    period = _positive_scalar(period, "period")
    depth = _positive_scalar(depth, "depth")
    diameter = _positive_scalar(diameter, "diameter")
    density = _positive_scalar(density, "density")
    gravity = _positive_scalar(gravity, "gravity")

    cd = _non_negative_scalar(drag_coefficient, "drag_coefficient")
    cm = _non_negative_scalar(inertia_coefficient, "inertia_coefficient")

    current = _scalar(current_velocity, "current_velocity")

    phase = _scalar(phase_offset, "phase_offset")

    wave_angle = np.deg2rad(_scalar(wave_direction, "wave_direction"))

    current_angle = np.deg2rad(_scalar(current_direction, "current_direction"))

    if current_exponent is not None:
        current_exponent = _positive_scalar(
            current_exponent,
            "current_exponent",
        )

    time = as_float_array(time, "time")

    keys = (
        "drag_force",
        "inertia_force",
        "total_force",
        "drag_moment",
        "inertia_moment",
        "total_moment",
        "horizontal_force_moment",
        "vertical_force_moment",
    )

    # Validate the numerical method even for dry members.
    _quadrature(0.0, 1.0, points, method)

    interval = submerged_member_interval(start, end, depth)

    if interval is None:
        return {key: np.zeros(time.shape + (3,)) for key in keys}

    nodes, weights = _quadrature(
        *interval,
        points,
        method,
    )

    coordinates = member_coordinates(start, end, nodes)

    weights = weights * member_length(start, end)

    direction = member_unit_vector(start, end)

    wave_axis = np.array([np.cos(wave_angle), np.sin(wave_angle), 0.0])

    current_axis = np.array(
        [
            np.cos(current_angle),
            np.sin(current_angle),
            0.0,
        ]
    )

    vertical = np.array([0.0, 0.0, 1.0])

    spatial_shape = (nodes.size,) + (1,) * time.ndim

    x = (coordinates @ wave_axis).reshape(spatial_shape)

    z = np.clip(
        coordinates[:, 2],
        -depth,
        0.0,
    ).reshape(spatial_shape)

    t = time[None, ...]

    k = solve_wave_number(
        period=period,
        depth=depth,
        gravity=gravity,
    )

    u, w = particle_velocity(
        amplitude=height / 2,
        x=x,
        z=z,
        time=t,
        wave_number=k,
        depth=depth,
        gravity=gravity,
        phase_offset=phase,
    )

    ax, az = particle_acceleration(
        amplitude=height / 2,
        x=x,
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

        profile = current * relative_depth**current_exponent

    velocity = (
        np.asarray(u)[..., None] * wave_axis
        + np.asarray(w)[..., None] * vertical
        + profile[..., None] * current_axis
    )

    acceleration = (
        np.asarray(ax)[..., None] * wave_axis + np.asarray(az)[..., None] * vertical
    )

    drag, inertia, total = vector_morison_force_components(
        velocity=velocity,
        acceleration=acceleration,
        direction=direction,
        diameter=diameter,
        drag_coefficient=cd,
        inertia_coefficient=cm,
        density=density,
    )

    drag_force = integrate_distributed_load(drag, weights)

    inertia_force = integrate_distributed_load(inertia, weights)

    drag_moment = integrate_distributed_moment(
        coordinates,
        drag,
        weights,
        reference=reference,
    )

    inertia_moment = integrate_distributed_moment(
        coordinates,
        inertia,
        weights,
        reference=reference,
    )

    horizontal_load = total.copy()
    horizontal_load[..., 2] = 0.0

    vertical_load = np.zeros_like(total)
    vertical_load[..., 2] = total[..., 2]

    horizontal_moment = integrate_distributed_moment(
        coordinates,
        horizontal_load,
        weights,
        reference=reference,
    )

    vertical_moment = integrate_distributed_moment(
        coordinates,
        vertical_load,
        weights,
        reference=reference,
    )

    return {
        "drag_force": drag_force,
        "inertia_force": inertia_force,
        "total_force": drag_force + inertia_force,
        "drag_moment": drag_moment,
        "inertia_moment": inertia_moment,
        "total_moment": drag_moment + inertia_moment,
        "horizontal_force_moment": horizontal_moment,
        "vertical_force_moment": vertical_moment,
    }
