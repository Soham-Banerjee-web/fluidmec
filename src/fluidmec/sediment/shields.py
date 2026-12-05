"""Bed shear stress and incipient sediment motion.

Applicable to non-cohesive sediment under current-induced
bed shear stress. Dimensional quantities use SI units.
"""

import numpy as np

from fluidmec.core._validation import format_output
from fluidmec.sediment.properties import (
    _non_negative,
    _positive,
    dimensionless_particle_diameter,
)


def _stress_scale(
    diameter,
    particle_density,
    fluid_density,
    gravity,
):
    """Return the characteristic sediment stress scale."""
    d = _positive(diameter, "diameter")
    rho_p = _positive(particle_density, "particle_density")
    rho = _positive(fluid_density, "fluid_density")
    g = _positive(gravity, "gravity")

    difference = _positive(rho_p - rho, "density_difference")

    return difference * g * d


def bed_shear_stress(shear_velocity, fluid_density):
    """Calculate bed shear stress magnitude in Pa."""
    u = _non_negative(shear_velocity, "shear_velocity")
    rho = _positive(fluid_density, "fluid_density")

    return format_output(rho * u**2)


def shear_velocity(bed_stress, fluid_density):
    """Calculate shear velocity in m/s."""
    tau = _non_negative(bed_stress, "bed_stress")
    rho = _positive(fluid_density, "fluid_density")

    return format_output(np.sqrt(tau / rho))


def shields_parameter(
    bed_stress,
    diameter,
    particle_density,
    fluid_density,
    gravity=9.81,
):
    """Calculate the dimensionless Shields parameter."""
    tau = _non_negative(bed_stress, "bed_stress")

    scale = _stress_scale(
        diameter,
        particle_density,
        fluid_density,
        gravity,
    )

    return format_output(tau / scale)


def critical_shields_parameter(dimensionless_diameter):
    """Calculate critical Shields using Soulsby-Whitehouse."""
    ds = _positive(
        dimensionless_diameter,
        "dimensionless_diameter",
    )

    theta_cr = 0.30 / (1.0 + 1.2 * ds) - 0.055 * np.expm1(-0.020 * ds)

    return format_output(theta_cr)


def critical_bed_shear_stress(
    diameter,
    particle_density,
    fluid_density,
    kinematic_viscosity,
    gravity=9.81,
):
    """Calculate critical bed shear stress in Pa."""
    ds = dimensionless_particle_diameter(
        diameter,
        particle_density,
        fluid_density,
        kinematic_viscosity,
        gravity,
    )

    theta_cr = critical_shields_parameter(ds)

    scale = _stress_scale(
        diameter,
        particle_density,
        fluid_density,
        gravity,
    )

    return format_output(theta_cr * scale)


def critical_shear_velocity(
    diameter,
    particle_density,
    fluid_density,
    kinematic_viscosity,
    gravity=9.81,
):
    """Calculate critical shear velocity in m/s."""
    tau_cr = critical_bed_shear_stress(
        diameter,
        particle_density,
        fluid_density,
        kinematic_viscosity,
        gravity,
    )

    return shear_velocity(tau_cr, fluid_density)


def shear_reynolds_number(
    shear_velocity,
    diameter,
    kinematic_viscosity,
):
    """Calculate the particle shear Reynolds number."""
    u = _non_negative(shear_velocity, "shear_velocity")
    d = _positive(diameter, "diameter")
    nu = _positive(
        kinematic_viscosity,
        "kinematic_viscosity",
    )

    return format_output(u * d / nu)


def sediment_mobility_ratio(shields, critical_shields):
    """Calculate applied Shields divided by critical Shields."""
    theta = _non_negative(shields, "shields")
    theta_cr = _positive(critical_shields, "critical_shields")

    return format_output(theta / theta_cr)


def excess_shields_parameter(shields, critical_shields):
    """Calculate non-negative excess Shields parameter."""
    theta = _non_negative(shields, "shields")
    theta_cr = _positive(critical_shields, "critical_shields")

    return format_output(np.maximum(theta - theta_cr, 0.0))


def excess_bed_shear_stress(bed_stress, critical_stress):
    """Calculate non-negative excess bed stress in Pa."""
    tau = _non_negative(bed_stress, "bed_stress")
    tau_cr = _positive(critical_stress, "critical_stress")

    return format_output(np.maximum(tau - tau_cr, 0.0))


def sediment_motion_status(
    shields,
    critical_shields,
    tolerance=1e-8,
):
    """Classify sediment motion relative to its threshold."""
    ratio = np.asarray(sediment_mobility_ratio(shields, critical_shields))

    if (
        not np.isscalar(tolerance)
        or not np.isfinite(tolerance)
        or not 0 <= tolerance < 1
    ):
        raise ValueError("tolerance must be a scalar in [0, 1).")

    result = np.where(
        np.abs(ratio - 1.0) <= tolerance,
        "threshold",
        np.where(ratio > 1.0, "mobile", "stable"),
    )

    if result.ndim == 0:
        return str(result.item())

    return result


def incipient_motion_analysis(
    bed_stress,
    diameter,
    particle_density,
    fluid_density,
    kinematic_viscosity,
    gravity=9.81,
):
    """Return integrated sediment mobility diagnostics."""
    theta = shields_parameter(
        bed_stress,
        diameter,
        particle_density,
        fluid_density,
        gravity,
    )

    ds = dimensionless_particle_diameter(
        diameter,
        particle_density,
        fluid_density,
        kinematic_viscosity,
        gravity,
    )

    theta_cr = critical_shields_parameter(ds)

    tau_cr = critical_bed_shear_stress(
        diameter,
        particle_density,
        fluid_density,
        kinematic_viscosity,
        gravity,
    )

    u_star = shear_velocity(bed_stress, fluid_density)

    return {
        "dimensionless_diameter": ds,
        "shields_parameter": theta,
        "critical_shields_parameter": theta_cr,
        "critical_bed_shear_stress": tau_cr,
        "shear_velocity": u_star,
        "critical_shear_velocity": shear_velocity(tau_cr, fluid_density),
        "shear_reynolds_number": shear_reynolds_number(
            u_star, diameter, kinematic_viscosity
        ),
        "mobility_ratio": sediment_mobility_ratio(theta, theta_cr),
        "excess_shields_parameter": excess_shields_parameter(theta, theta_cr),
        "excess_bed_shear_stress": excess_bed_shear_stress(bed_stress, tau_cr),
        "motion_status": sediment_motion_status(theta, theta_cr),
    }
