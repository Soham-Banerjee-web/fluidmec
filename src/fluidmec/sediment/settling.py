"""Terminal settling velocity models for sediment particles.

Models assume isolated particles in a stationary Newtonian fluid.
Positive velocities represent downward settling.

Hindered settling, turbulence, particle interactions and droplet
deformation are not represented.
"""

import numpy as np

from fluidmec.core._validation import format_output
from fluidmec.sediment.properties import (
    _non_negative,
    _positive,
    submerged_relative_density,
)


def _settling_density_ratio(particle_density, fluid_density):
    """Validate that the particle is denser than the fluid."""
    r = submerged_relative_density(
        particle_density,
        fluid_density,
    )
    return _positive(r, "submerged_relative_density")


def stokes_settling_velocity(
    diameter,
    particle_density,
    fluid_density,
    kinematic_viscosity,
    gravity=9.81,
):
    """Return Stokes terminal settling velocity in m/s.

    Applicable to isolated rigid spheres in creeping flow,
    where the particle Reynolds number is much less than one.
    """
    d = _positive(diameter, "diameter")
    nu = _positive(kinematic_viscosity, "kinematic_viscosity")
    g = _positive(gravity, "gravity")
    r = _settling_density_ratio(
        particle_density,
        fluid_density,
    )

    velocity = r * g * d**2 / (18.0 * nu)

    return format_output(velocity)


def newton_settling_velocity(
    diameter,
    particle_density,
    fluid_density,
    drag_coefficient=0.44,
    gravity=9.81,
):
    """Return terminal settling velocity for prescribed drag.

    The default drag coefficient is an approximate value for
    rigid spheres in an appropriate inertial flow regime.
    """
    d = _positive(diameter, "diameter")
    cd = _positive(drag_coefficient, "drag_coefficient")
    g = _positive(gravity, "gravity")
    r = _settling_density_ratio(
        particle_density,
        fluid_density,
    )

    velocity = np.sqrt(4.0 * r * g * d / (3.0 * cd))

    return format_output(velocity)


def ferguson_church_settling_velocity(
    diameter,
    particle_density,
    fluid_density,
    kinematic_viscosity,
    c1=18.0,
    c2=1.0,
    gravity=9.81,
):
    """Return Ferguson-Church settling velocity in m/s.

    The default empirical coefficients represent natural
    sediment rather than perfectly smooth spheres.

    Reference
    ---------
    Ferguson, R. I. and Church, M. (2004).
    A Simple Universal Equation for Grain Settling Velocity.
    Journal of Sedimentary Research, 74(6), 933-937.
    """
    d = _positive(diameter, "diameter")
    nu = _positive(kinematic_viscosity, "kinematic_viscosity")
    g = _positive(gravity, "gravity")

    c1 = _positive(c1, "c1")
    c2 = _positive(c2, "c2")

    r = _settling_density_ratio(
        particle_density,
        fluid_density,
    )

    numerator = r * g * d**2
    denominator = c1 * nu + np.sqrt(0.75 * c2 * r * g * d**3)

    return format_output(numerator / denominator)


def settling_time(distance, settling_velocity):
    """Return settling time in seconds.

    Assumes constant terminal settling velocity over the
    entire vertical travel distance.
    """
    h = _non_negative(distance, "distance")
    ws = _positive(settling_velocity, "settling_velocity")

    return format_output(h / ws)
