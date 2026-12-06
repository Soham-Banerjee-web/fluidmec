"""Self-similar axisymmetric turbulent pure plumes."""

import numpy as np

from fluidmec.core._validation import format_output

from .fundamentals import (
    _non_negative,
    _positive,
)


def _plume_scales(distance, buoyancy_flux, entrainment):
    z = _positive(distance, "distance")
    f = _positive(buoyancy_flux, "buoyancy_flux")
    a = _positive(entrainment, "entrainment")

    radius = 6 * a * z / 5

    momentum = (9 * a * np.sqrt(np.pi) / 10) ** (2 / 3) * f ** (2 / 3) * z ** (4 / 3)

    volume = np.sqrt(np.pi) * radius * np.sqrt(momentum)

    return radius, momentum, volume


def pure_plume_radius(distance, entrainment=0.1):
    """Return top-hat pure plume radius."""
    z = _positive(distance, "distance")
    a = _positive(entrainment, "entrainment")

    return format_output(6 * a * z / 5)


def pure_plume_momentum_flux(
    distance,
    buoyancy_flux,
    entrainment=0.1,
):
    """Return pure plume kinematic momentum flux."""
    _, m, _ = _plume_scales(distance, buoyancy_flux, entrainment)

    return format_output(m)


def pure_plume_volume_flux(
    distance,
    buoyancy_flux,
    entrainment=0.1,
):
    """Return pure plume volume flux."""
    _, _, q = _plume_scales(distance, buoyancy_flux, entrainment)

    return format_output(q)


def pure_plume_velocity(
    distance,
    buoyancy_flux,
    entrainment=0.1,
):
    """Return top-hat mean axial plume velocity."""
    _, m, q = _plume_scales(distance, buoyancy_flux, entrainment)

    return format_output(m / q)


def pure_plume_buoyancy(
    distance,
    buoyancy_flux,
    entrainment=0.1,
):
    """Return mean plume buoyancy in m/s²."""
    _, _, q = _plume_scales(distance, buoyancy_flux, entrainment)

    return format_output(np.asarray(buoyancy_flux, dtype=float) / q)


def plume_entrainment_velocity(
    plume_velocity,
    entrainment=0.1,
):
    """Return radial entrainment velocity magnitude."""
    w = _non_negative(plume_velocity, "plume_velocity")
    a = _positive(entrainment, "entrainment")

    return format_output(a * w)


def plume_volume_flux_gradient(
    momentum_flux,
    entrainment=0.1,
):
    """Return dQ/dz for a top-hat axisymmetric plume."""
    m = _non_negative(momentum_flux, "momentum_flux")
    a = _positive(entrainment, "entrainment")

    return format_output(2 * a * np.sqrt(np.pi * m))


def plume_momentum_flux_gradient(
    volume_flux,
    momentum_flux,
    buoyancy_flux,
):
    """Return dM/dz for a positively buoyant plume."""
    q = _positive(volume_flux, "volume_flux")
    m = _positive(momentum_flux, "momentum_flux")
    f = _non_negative(buoyancy_flux, "buoyancy_flux")

    return format_output(f * q / m)


def plume_top_hat_radius(
    volume_flux,
    momentum_flux,
):
    """Recover top-hat radius from integral fluxes."""
    q = _positive(volume_flux, "volume_flux")
    m = _positive(momentum_flux, "momentum_flux")

    return format_output(q / np.sqrt(np.pi * m))


def plume_top_hat_velocity(
    volume_flux,
    momentum_flux,
):
    """Recover top-hat mean velocity."""
    q = _positive(volume_flux, "volume_flux")
    m = _non_negative(momentum_flux, "momentum_flux")

    return format_output(m / q)


def plume_top_hat_buoyancy(
    volume_flux,
    buoyancy_flux,
):
    """Recover nonnegative mean buoyancy."""
    q = _positive(volume_flux, "volume_flux")
    f = _non_negative(buoyancy_flux, "buoyancy_flux")

    return format_output(f / q)


def plume_local_richardson_number(
    volume_flux,
    momentum_flux,
    buoyancy_flux,
):
    """Return top-hat radius-based Richardson number."""
    q = _positive(volume_flux, "volume_flux")
    m = _positive(momentum_flux, "momentum_flux")
    f = _non_negative(buoyancy_flux, "buoyancy_flux")

    return format_output(f * q**2 / (np.sqrt(np.pi) * m**2.5))
