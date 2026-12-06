"""Integral source parameters for forced buoyant plumes."""

import numpy as np

from fluidmec.core._validation import format_output

from .fundamentals import (
    _finite,
    _non_negative,
    _positive,
)


def plume_source_volume_flux(area, velocity):
    """Return top-hat source volume flux."""
    a = _positive(area, "area")
    u = _non_negative(velocity, "velocity")

    return format_output(a * u)


def plume_source_momentum_flux(area, velocity):
    """Return top-hat kinematic momentum flux."""
    a = _positive(area, "area")
    u = _non_negative(velocity, "velocity")

    return format_output(a * u**2)


def plume_source_buoyancy_flux(volume_flux, buoyancy):
    """Return signed source buoyancy flux."""
    q = _non_negative(volume_flux, "volume_flux")
    b = _finite(buoyancy, "buoyancy")

    return format_output(q * b)


def plume_thermal_buoyancy(
    temperature_anomaly,
    thermal_expansion=2e-4,
    gravity=9.81,
):
    """Return linear thermal buoyancy."""
    dt = _finite(temperature_anomaly, "temperature_anomaly")
    alpha = _non_negative(thermal_expansion, "thermal_expansion")
    g = _non_negative(gravity, "gravity")

    return format_output(g * alpha * dt)


def plume_thermal_buoyancy_flux(
    heat_input,
    ambient_density=1000.0,
    specific_heat=4186.0,
    thermal_expansion=2e-4,
    gravity=9.81,
):
    """Return thermal buoyancy flux from heat input in watts."""
    heat = _finite(heat_input, "heat_input")
    rho = _positive(ambient_density, "ambient_density")
    cp = _positive(specific_heat, "specific_heat")
    alpha = _non_negative(thermal_expansion, "thermal_expansion")
    g = _non_negative(gravity, "gravity")

    return format_output(g * alpha * heat / (rho * cp))


def plume_characteristic_length(
    momentum_flux,
    buoyancy_flux,
):
    """Return momentum-buoyancy length scale."""
    m = _non_negative(momentum_flux, "momentum_flux")
    f = _positive(buoyancy_flux, "buoyancy_flux")

    return format_output(m**0.75 / np.sqrt(f))


def plume_source_length(
    volume_flux,
    momentum_flux,
):
    """Return source volume-momentum length scale."""
    q = _non_negative(volume_flux, "volume_flux")
    m = _positive(momentum_flux, "momentum_flux")

    return format_output(q / np.sqrt(m))


def plume_stratification_length(
    buoyancy_flux,
    buoyancy_frequency,
):
    """Return dimensional stratification length scale."""
    f = _non_negative(buoyancy_flux, "buoyancy_flux")
    n = _positive(buoyancy_frequency, "buoyancy_frequency")

    return format_output((f / n**3) ** 0.25)


def plume_momentum_stratification_length(
    momentum_flux,
    buoyancy_frequency,
):
    """Return dimensional momentum-stratification length."""
    m = _non_negative(momentum_flux, "momentum_flux")
    n = _positive(buoyancy_frequency, "buoyancy_frequency")

    return format_output(m**0.25 / np.sqrt(n))


def plume_buoyancy_flux_gradient(
    volume_flux,
    buoyancy_frequency_squared,
):
    """Return dF/dz in a continuously stratified ambient."""
    q = _non_negative(volume_flux, "volume_flux")
    n2 = _non_negative(
        buoyancy_frequency_squared,
        "buoyancy_frequency_squared",
    )

    return format_output(-n2 * q)


def plume_source_parameter(
    volume_flux,
    momentum_flux,
    buoyancy_flux,
    entrainment=0.1,
):
    """Return normalized top-hat source flux parameter."""
    q = _positive(volume_flux, "volume_flux")
    m = _positive(momentum_flux, "momentum_flux")
    f = _non_negative(buoyancy_flux, "buoyancy_flux")
    a = _positive(entrainment, "entrainment")

    return format_output(5 * f * q**2 / (8 * a * np.sqrt(np.pi) * m**2.5))


def plume_source_regime(
    source_parameter,
    tolerance=0.05,
):
    """Classify idealized forced, pure and lazy plume sources."""
    gamma = _non_negative(source_parameter, "source_parameter")
    tol = _non_negative(tolerance, "tolerance")

    if np.any(tol >= 1):
        raise ValueError("Tolerance must be below one.")

    result = np.where(
        gamma < 1 - tol,
        "forced",
        np.where(gamma > 1 + tol, "lazy", "pure"),
    )

    return result.item() if result.ndim == 0 else result
