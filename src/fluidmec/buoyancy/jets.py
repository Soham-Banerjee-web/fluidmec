"""Integral scales and idealized turbulent round jets."""

import numpy as np

from fluidmec.core._validation import format_output

from .fundamentals import (
    _finite,
    _non_negative,
    _positive,
)


def jet_nozzle_area(diameter):
    """Return circular nozzle area in m²."""
    d = _positive(diameter, "diameter")

    return format_output(np.pi * d**2 / 4)


def jet_volume_flux(diameter, velocity):
    """Return top-hat nozzle volume flux in m³/s."""
    u = _non_negative(velocity, "velocity")

    return format_output(jet_nozzle_area(diameter) * u)


def jet_momentum_flux(diameter, velocity):
    """Return kinematic momentum flux in m⁴/s²."""
    u = _non_negative(velocity, "velocity")

    return format_output(jet_nozzle_area(diameter) * u**2)


def jet_buoyancy_flux(diameter, velocity, buoyancy):
    """Return signed buoyancy flux in m⁴/s³."""
    b = _finite(buoyancy, "buoyancy")

    return format_output(jet_volume_flux(diameter, velocity) * b)


def jet_source_froude_number(
    velocity,
    diameter,
    reduced_gravity,
):
    """Return source densimetric Froude number."""
    u = _non_negative(velocity, "velocity")
    d = _positive(diameter, "diameter")
    gp = _positive(reduced_gravity, "reduced_gravity")

    return format_output(u / np.sqrt(gp * d))


def jet_momentum_length_scale(
    momentum_flux,
    buoyancy_flux,
):
    """Return momentum-to-buoyancy transition length."""
    m = _non_negative(momentum_flux, "momentum_flux")
    b = np.abs(_finite(buoyancy_flux, "buoyancy_flux"))

    if np.any(b == 0):
        raise ValueError("Buoyancy flux must be nonzero.")

    return format_output(m**0.75 / np.sqrt(b))


def jet_spreading_radius(
    distance,
    spreading_rate=0.1,
    initial_radius=0.0,
):
    """Return radius from a prescribed linear spreading law."""
    z = _non_negative(distance, "distance")
    s = _non_negative(spreading_rate, "spreading_rate")
    r0 = _non_negative(initial_radius, "initial_radius")

    return format_output(r0 + s * z)


def jet_centerline_velocity(
    distance,
    momentum_flux,
    decay_coefficient=6.0,
):
    """Return empirical self-similar centerline velocity."""
    z = _positive(distance, "distance")
    m = _non_negative(momentum_flux, "momentum_flux")
    c = _positive(decay_coefficient, "decay_coefficient")

    return format_output(c * np.sqrt(m) / z)


def jet_gaussian_velocity(
    radial_position,
    centerline_velocity,
    width,
):
    """Return Gaussian axial velocity with e-folding width."""
    r = _finite(radial_position, "radial_position")
    u = _finite(centerline_velocity, "centerline_velocity")
    w = _positive(width, "width")

    return format_output(u * np.exp(-((r / w) ** 2)))


def jet_gaussian_volume_flux(
    centerline_velocity,
    width,
):
    """Return integrated Gaussian volume flux."""
    u = _non_negative(centerline_velocity, "centerline_velocity")
    w = _positive(width, "width")

    return format_output(np.pi * u * w**2)


def jet_gaussian_momentum_flux(
    centerline_velocity,
    width,
):
    """Return integrated Gaussian kinematic momentum flux."""
    u = _non_negative(centerline_velocity, "centerline_velocity")
    w = _positive(width, "width")

    return format_output(0.5 * np.pi * u**2 * w**2)


def jet_dilution_ratio(
    volume_flux,
    source_volume_flux,
):
    """Return volume-flux dilution ratio."""
    q = _non_negative(volume_flux, "volume_flux")
    q0 = _positive(source_volume_flux, "source_volume_flux")

    return format_output(q / q0)
