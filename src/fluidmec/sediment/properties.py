"""Physical and dimensionless properties of sediment particles.

All dimensional inputs and outputs use SI units.
Particle geometry assumes an equivalent spherical diameter.
"""

import numpy as np

from fluidmec.core._validation import (
    as_float_array,
    format_output,
    validate_non_negative,
    validate_positive,
)


def _positive(value, name):
    """Convert and validate a finite positive input."""
    array = as_float_array(value, name)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values.")
    validate_positive(array, name)
    return array


def _non_negative(value, name):
    """Convert and validate a finite non-negative input."""
    array = as_float_array(value, name)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values.")
    validate_non_negative(array, name)
    return array


def relative_density(particle_density, fluid_density):
    """Return the particle-to-fluid density ratio."""
    rho_p = _positive(particle_density, "particle_density")
    rho = _positive(fluid_density, "fluid_density")

    return format_output(rho_p / rho)


def submerged_relative_density(particle_density, fluid_density):
    """Return the submerged relative density, (rho_p - rho) / rho."""
    rho_p = _positive(particle_density, "particle_density")
    rho = _positive(fluid_density, "fluid_density")

    return format_output((rho_p - rho) / rho)


def particle_volume(diameter):
    """Return the volume of a spherical particle in m├é┬│."""
    d = _positive(diameter, "diameter")

    return format_output(np.pi * d**3 / 6.0)


def particle_projected_area(diameter):
    """Return the projected area of a spherical particle in m├é┬▓."""
    d = _positive(diameter, "diameter")

    return format_output(np.pi * d**2 / 4.0)


def particle_mass(diameter, particle_density):
    """Return the mass of a spherical particle in kg."""
    rho_p = _positive(particle_density, "particle_density")
    volume = particle_volume(diameter)

    return format_output(rho_p * volume)


def submerged_particle_weight(
    diameter,
    particle_density,
    fluid_density,
    gravity=9.81,
):
    """Return the signed submerged particle weight in N.

    Positive values indicate downward effective weight.
    Negative values indicate net upward buoyancy.
    """
    rho_p = _positive(particle_density, "particle_density")
    rho = _positive(fluid_density, "fluid_density")
    g = _positive(gravity, "gravity")
    volume = particle_volume(diameter)

    return format_output((rho_p - rho) * g * volume)


def particle_reynolds_number(
    velocity,
    diameter,
    kinematic_viscosity,
):
    """Return the Reynolds number based on particle diameter."""
    u = as_float_array(velocity, "velocity")

    if not np.all(np.isfinite(u)):
        raise ValueError("velocity must contain finite values.")

    d = _positive(diameter, "diameter")
    nu = _positive(kinematic_viscosity, "kinematic_viscosity")

    return format_output(np.abs(u) * d / nu)


def dimensionless_particle_diameter(
    diameter,
    particle_density,
    fluid_density,
    kinematic_viscosity,
    gravity=9.81,
):
    """Return dimensionless particle diameter, D_star.

    Defined here for particles denser than the surrounding fluid.
    """
    d = _positive(diameter, "diameter")
    nu = _positive(kinematic_viscosity, "kinematic_viscosity")
    g = _positive(gravity, "gravity")

    r = submerged_relative_density(
        particle_density,
        fluid_density,
    )
    r = _positive(r, "submerged_relative_density")

    return format_output(d * np.cbrt(r * g / nu**2))
