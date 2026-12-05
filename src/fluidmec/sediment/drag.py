"""Drag correlations for isolated rigid spherical particles."""

import numpy as np

from fluidmec.core._validation import format_output
from fluidmec.sediment.properties import (
    _non_negative,
    _positive,
    particle_projected_area,
    particle_reynolds_number,
    submerged_particle_weight,
    submerged_relative_density,
)

_MAX_REYNOLDS = 2e5


def particle_flow_regime(reynolds_number):
    """Classify the approximate particle flow regime."""
    re = _non_negative(reynolds_number, "reynolds_number")

    result = np.where(
        re <= 0.1,
        "creeping",
        np.where(re < 1000.0, "intermediate", "inertial"),
    )

    if result.ndim == 0:
        return str(result.item())

    return result


def stokes_drag_coefficient(reynolds_number):
    """Return the Stokes drag coefficient, 24/Re."""
    re = _positive(reynolds_number, "reynolds_number")

    return format_output(24.0 / re)


def schiller_naumann_drag_coefficient(reynolds_number):
    """Return Schiller-Naumann drag for 0 < Re <= 1000."""
    re = _positive(reynolds_number, "reynolds_number")

    if np.any(re > 1000.0):
        raise ValueError("Schiller-Naumann requires Re <= 1000.")

    cd = 24.0 / re * (1.0 + 0.15 * re**0.687)

    return format_output(cd)


def sphere_drag_coefficient(reynolds_number):
    """Return piecewise sphere drag for 0 < Re <= 200000.

    The correlation has a small discontinuity at Re=1000.
    """
    re = _positive(reynolds_number, "reynolds_number")

    if np.any(re > _MAX_REYNOLDS):
        raise ValueError("Sphere drag model requires Re <= 200000.")

    cd = np.where(
        re < 1000.0,
        24.0 / re * (1.0 + 0.15 * re**0.687),
        0.44,
    )

    return format_output(cd)


def particle_drag_force(
    velocity,
    diameter,
    fluid_density,
    kinematic_viscosity,
    model="sphere",
):
    """Return signed drag force in N, opposing particle motion."""
    u = np.asarray(velocity, dtype=float)

    if not np.all(np.isfinite(u)):
        raise ValueError("velocity must be finite.")

    d = _positive(diameter, "diameter")
    rho = _positive(fluid_density, "fluid_density")
    nu = _positive(
        kinematic_viscosity,
        "kinematic_viscosity",
    )

    u, d, rho, nu = np.broadcast_arrays(u, d, rho, nu)

    if model == "stokes":
        force = -3.0 * np.pi * rho * nu * d * u
        return format_output(force)

    models = {
        "sphere": sphere_drag_coefficient,
        "schiller_naumann": schiller_naumann_drag_coefficient,
    }

    if model not in models:
        raise ValueError(f"Unknown drag model: {model}")

    re = np.asarray(particle_reynolds_number(u, d, nu))

    force = np.zeros_like(u, dtype=float)
    moving = re > 0.0

    if np.any(moving):
        cd = models[model](re[moving])
        area = particle_projected_area(d[moving])

        force[moving] = -0.5 * rho[moving] * cd * area * u[moving] * np.abs(u[moving])

    return format_output(force)


def particle_net_force(
    velocity,
    diameter,
    particle_density,
    fluid_density,
    kinematic_viscosity,
    gravity=9.81,
    model="sphere",
):
    """Return signed net force, positive downward."""
    weight = submerged_particle_weight(
        diameter,
        particle_density,
        fluid_density,
        gravity,
    )

    drag = particle_drag_force(
        velocity,
        diameter,
        fluid_density,
        kinematic_viscosity,
        model=model,
    )

    return format_output(np.asarray(weight) + np.asarray(drag))


def particle_archimedes_number(
    diameter,
    particle_density,
    fluid_density,
    kinematic_viscosity,
    gravity=9.81,
):
    """Return the Archimedes number for dense particles."""
    d = _positive(diameter, "diameter")
    nu = _positive(
        kinematic_viscosity,
        "kinematic_viscosity",
    )
    g = _positive(gravity, "gravity")

    r = submerged_relative_density(
        particle_density,
        fluid_density,
    )

    r = _positive(r, "submerged_relative_density")

    return format_output(g * r * d**3 / nu**2)
