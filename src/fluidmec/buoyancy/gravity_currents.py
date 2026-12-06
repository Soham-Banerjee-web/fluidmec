"""Gravity currents and idealized lock-exchange flows."""

import numpy as np

from fluidmec.core._validation import format_output

from .fundamentals import (
    _finite,
    _non_negative,
    _positive,
)


def gravity_current_reduced_gravity(
    current_density,
    ambient_density,
    gravity=9.81,
):
    """Return magnitude of reduced gravity in m/s²."""
    rc = _positive(current_density, "current_density")
    ra = _positive(ambient_density, "ambient_density")
    g = _non_negative(gravity, "gravity")

    return format_output(g * np.abs(rc - ra) / ra)


def gravity_current_velocity_scale(
    reduced_gravity,
    current_depth,
):
    """Return characteristic gravity current speed."""
    gp = _non_negative(reduced_gravity, "reduced_gravity")
    h = _positive(current_depth, "current_depth")

    return format_output(np.sqrt(gp * h))


def densimetric_froude_number(
    velocity,
    reduced_gravity,
    current_depth,
):
    """Return magnitude of densimetric Froude number."""
    u = _finite(velocity, "velocity")
    gp = _positive(reduced_gravity, "reduced_gravity")
    h = _positive(current_depth, "current_depth")

    return format_output(np.abs(u) / np.sqrt(gp * h))


def gravity_current_front_velocity(
    reduced_gravity,
    current_depth,
    froude_number=1.0,
):
    """Return front speed using a prescribed Froude number."""
    fr = _non_negative(froude_number, "froude_number")

    scale = gravity_current_velocity_scale(reduced_gravity, current_depth)

    return format_output(fr * scale)


def benjamin_froude_number(
    current_depth,
    total_depth,
):
    """Return Benjamin's idealized finite-depth Froude number."""
    h = _positive(current_depth, "current_depth")
    H = _positive(total_depth, "total_depth")

    ratio = h / H

    if np.any(ratio >= 1):
        raise ValueError("Current depth must be below total depth.")

    return format_output(np.sqrt((1 - ratio) * (2 - ratio) / (1 + ratio)))


def benjamin_front_velocity(
    reduced_gravity,
    current_depth,
    total_depth,
):
    """Return idealized Benjamin gravity current speed."""
    fr = benjamin_froude_number(current_depth, total_depth)

    return gravity_current_front_velocity(reduced_gravity, current_depth, fr)


def lock_exchange_front_velocity(
    reduced_gravity,
    total_depth,
    coefficient=0.5,
):
    """Return idealized full-depth lock-exchange front speed."""
    gp = _non_negative(reduced_gravity, "reduced_gravity")
    h = _positive(total_depth, "total_depth")
    c = _non_negative(coefficient, "coefficient")

    return format_output(c * np.sqrt(gp * h))


def gravity_current_front_position(
    time,
    front_velocity,
    initial_position=0.0,
):
    """Return front position during constant-speed propagation."""
    t = _non_negative(time, "time")
    u = _finite(front_velocity, "front_velocity")
    x0 = _finite(initial_position, "initial_position")

    return format_output(x0 + u * t)


def gravity_current_travel_time(
    distance,
    front_velocity,
):
    """Return travel time for constant positive front speed."""
    x = _non_negative(distance, "distance")
    u = _positive(front_velocity, "front_velocity")

    return format_output(x / u)


def gravity_current_volume_per_width(
    current_length,
    current_depth,
):
    """Return rectangular current volume per unit width."""
    length = _non_negative(current_length, "current_length")
    depth = _non_negative(current_depth, "current_depth")

    return format_output(length * depth)


def gravity_current_bulk_richardson_number(
    reduced_gravity,
    current_depth,
    velocity,
):
    """Return bulk Richardson number based on speed."""
    gp = _non_negative(reduced_gravity, "reduced_gravity")
    h = _positive(current_depth, "current_depth")
    u = _finite(velocity, "velocity")

    if np.any(u == 0):
        raise ValueError("Velocity must be nonzero.")

    return format_output(gp * h / u**2)


def gravity_current_reynolds_number(
    velocity,
    current_depth,
    kinematic_viscosity=1e-6,
):
    """Return Reynolds number based on current depth."""
    u = _finite(velocity, "velocity")
    h = _positive(current_depth, "current_depth")
    nu = _positive(kinematic_viscosity, "kinematic_viscosity")

    return format_output(np.abs(u) * h / nu)
