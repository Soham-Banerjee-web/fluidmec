"""Bedload sediment transport models.

All dimensional quantities use SI units.
Transport rates represent sediment solid volume unless
explicitly converted to bulk deposited volume.
"""

import numpy as np

from fluidmec.core._validation import format_output
from fluidmec.sediment.properties import (
    _non_negative,
    _positive,
    submerged_relative_density,
)
from fluidmec.sediment.shields import (
    excess_shields_parameter,
    shields_parameter,
)


def _transport_scale(
    diameter,
    particle_density,
    fluid_density,
    gravity,
):
    """Return the dimensional bedload transport scale."""
    d = _positive(diameter, "diameter")
    g = _positive(gravity, "gravity")

    r = submerged_relative_density(
        particle_density,
        fluid_density,
    )

    r = _positive(r, "submerged_relative_density")

    return np.sqrt(r * g * d**3)


def bedload_transport_parameter(
    shields,
    critical_shields=0.047,
    coefficient=8.0,
    exponent=1.5,
):
    """Calculate a generalised dimensionless bedload rate."""
    a = _positive(coefficient, "coefficient")
    n = _positive(exponent, "exponent")

    excess = excess_shields_parameter(
        shields,
        critical_shields,
    )

    return format_output(a * np.asarray(excess) ** n)


def meyer_peter_muller_transport(
    shields,
    critical_shields=0.047,
):
    """Calculate conventional MPM dimensionless transport."""
    return bedload_transport_parameter(
        shields,
        critical_shields=critical_shields,
        coefficient=8.0,
        exponent=1.5,
    )


def wong_parker_transport(shields):
    """Calculate Wong-Parker dimensionless transport."""
    return bedload_transport_parameter(
        shields,
        critical_shields=0.0495,
        coefficient=3.97,
        exponent=1.5,
    )


def volumetric_bedload_rate(
    transport_parameter,
    diameter,
    particle_density,
    fluid_density,
    gravity=9.81,
):
    """Calculate solid volume transport per width in m2/s."""
    phi = _non_negative(
        transport_parameter,
        "transport_parameter",
    )

    scale = _transport_scale(
        diameter,
        particle_density,
        fluid_density,
        gravity,
    )

    return format_output(phi * scale)


def dimensionless_bedload_rate(
    volumetric_rate,
    diameter,
    particle_density,
    fluid_density,
    gravity=9.81,
):
    """Convert dimensional bedload rate to dimensionless form."""
    qb = _non_negative(
        volumetric_rate,
        "volumetric_rate",
    )

    scale = _transport_scale(
        diameter,
        particle_density,
        fluid_density,
        gravity,
    )

    return format_output(qb / scale)


def bedload_mass_rate(
    volumetric_rate,
    particle_density,
):
    """Calculate sediment mass transport per width in kg/m/s."""
    qb = _non_negative(
        volumetric_rate,
        "volumetric_rate",
    )

    rho_p = _positive(
        particle_density,
        "particle_density",
    )

    return format_output(rho_p * qb)


def total_bedload_discharge(
    volumetric_rate,
    channel_width,
):
    """Calculate total solid volume discharge in m3/s."""
    qb = _non_negative(
        volumetric_rate,
        "volumetric_rate",
    )

    width = _positive(
        channel_width,
        "channel_width",
    )

    return format_output(qb * width)


def total_bedload_mass_discharge(
    volumetric_rate,
    channel_width,
    particle_density,
):
    """Calculate total sediment mass discharge in kg/s."""
    discharge = total_bedload_discharge(
        volumetric_rate,
        channel_width,
    )

    rho_p = _positive(
        particle_density,
        "particle_density",
    )

    return format_output(discharge * rho_p)


def cumulative_bedload_volume(
    volumetric_discharge,
    duration,
):
    """Calculate transported solid volume in m3."""
    discharge = _non_negative(
        volumetric_discharge,
        "volumetric_discharge",
    )

    t = _non_negative(duration, "duration")

    return format_output(discharge * t)


def cumulative_bedload_mass(
    mass_discharge,
    duration,
):
    """Calculate transported sediment mass in kg."""
    discharge = _non_negative(
        mass_discharge,
        "mass_discharge",
    )

    t = _non_negative(duration, "duration")

    return format_output(discharge * t)


def bulk_sediment_volume(
    solid_volume,
    porosity,
):
    """Calculate bulk volume including pore space in m3."""
    volume = _non_negative(
        solid_volume,
        "solid_volume",
    )

    p = _non_negative(porosity, "porosity")

    if np.any(p >= 1.0):
        raise ValueError("porosity must satisfy 0 <= porosity < 1.")

    return format_output(volume / (1.0 - p))


def bedload_transport_analysis(
    bed_stress,
    diameter,
    particle_density,
    fluid_density,
    channel_width,
    duration=0.0,
    porosity=0.4,
    gravity=9.81,
    model="mpm",
):
    """Return integrated bedload transport diagnostics.

    Assumes uniform transport across the channel width
    and constant transport throughout the duration.
    """
    theta = shields_parameter(
        bed_stress,
        diameter,
        particle_density,
        fluid_density,
        gravity,
    )

    if model == "mpm":
        theta_cr = 0.047
        phi = meyer_peter_muller_transport(theta)

    elif model == "wong_parker":
        theta_cr = 0.0495
        phi = wong_parker_transport(theta)

    else:
        raise ValueError(f"Unknown bedload model: {model}")

    qb = volumetric_bedload_rate(
        phi,
        diameter,
        particle_density,
        fluid_density,
        gravity,
    )

    discharge = total_bedload_discharge(
        qb,
        channel_width,
    )

    mass_discharge = total_bedload_mass_discharge(
        qb,
        channel_width,
        particle_density,
    )

    volume = cumulative_bedload_volume(
        discharge,
        duration,
    )

    mass = cumulative_bedload_mass(
        mass_discharge,
        duration,
    )

    return {
        "model": model,
        "shields_parameter": theta,
        "critical_shields_parameter": theta_cr,
        "excess_shields_parameter": excess_shields_parameter(theta, theta_cr),
        "transport_parameter": phi,
        "volumetric_bedload_rate": qb,
        "mass_rate_per_width": bedload_mass_rate(qb, particle_density),
        "volumetric_discharge": discharge,
        "mass_discharge": mass_discharge,
        "cumulative_solid_volume": volume,
        "cumulative_mass": mass,
        "equivalent_bulk_volume": bulk_sediment_volume(volume, porosity),
    }
