"""Numerical terminal settling velocity solvers."""

import numpy as np

from fluidmec.core._validation import format_output
from fluidmec.sediment.drag import (
    particle_drag_force,
    particle_flow_regime,
    particle_net_force,
)
from fluidmec.sediment.properties import (
    _non_negative,
    _positive,
    particle_reynolds_number,
    submerged_particle_weight,
    submerged_relative_density,
)


def terminal_velocity_residual(
    velocity,
    diameter,
    particle_density,
    fluid_density,
    kinematic_viscosity,
    gravity=9.81,
    model="sphere",
):
    """Return the terminal velocity force residual in N."""
    w = _non_negative(velocity, "velocity")

    return particle_net_force(
        w,
        diameter,
        particle_density,
        fluid_density,
        kinematic_viscosity,
        gravity=gravity,
        model=model,
    )


def iterative_settling_velocity(
    diameter,
    particle_density,
    fluid_density,
    kinematic_viscosity,
    gravity=9.81,
    model="sphere",
    rtol=1e-8,
    max_iterations=200,
):
    """Solve terminal settling velocity using bisection.

    Supports scalar inputs and broadcast-compatible arrays.

    Convergence is based on the residual relative to the
    submerged particle weight.

    Raises RuntimeError if the force balance cannot be
    satisfied within the requested tolerance.
    """
    d = _positive(diameter, "diameter")
    rho_p = _positive(
        particle_density,
        "particle_density",
    )
    rho = _positive(fluid_density, "fluid_density")
    nu = _positive(
        kinematic_viscosity,
        "kinematic_viscosity",
    )
    g = _positive(gravity, "gravity")

    r = submerged_relative_density(rho_p, rho)
    _positive(r, "submerged_relative_density")

    if not np.isscalar(rtol):
        raise ValueError("rtol must be a scalar.")

    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("rtol must be between zero and one.")

    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer.")

    if model not in {
        "sphere",
        "stokes",
        "schiller_naumann",
    }:
        raise ValueError(f"Unknown drag model: {model}")

    d, rho_p, rho, nu, g = np.broadcast_arrays(d, rho_p, rho, nu, g)

    weight = np.asarray(submerged_particle_weight(d, rho_p, rho, g))

    if np.any(~np.isfinite(weight)) or np.any(weight <= 0):
        raise ValueError("Submerged weight must be finite and positive.")

    lower = np.zeros_like(d)

    # Stokes velocity is an upper bound for these
    # correlations over their supported Reynolds ranges.
    upper = (rho_p - rho) / rho * g * d**2 / (18.0 * nu)

    if model == "sphere":
        upper = np.minimum(
            upper,
            np.nextafter(2e5 * nu / d, 0.0),
        )
    elif model == "schiller_naumann":
        upper = np.minimum(
            upper,
            np.nextafter(1000.0 * nu / d, 0.0),
        )

    if np.any(~np.isfinite(upper)) or np.any(upper <= 0):
        raise ValueError("Invalid upper velocity bound.")

    def residual(velocity):
        force = terminal_velocity_residual(
            velocity,
            d,
            rho_p,
            rho,
            nu,
            gravity=g,
            model=model,
        )

        return np.asarray(force) / weight

    upper_residual = residual(upper)

    if np.any(upper_residual > rtol):
        raise ValueError(
            "Terminal velocity lies outside the supported "
            "range of the selected drag correlation."
        )

    solution = upper.copy()
    converged = np.abs(upper_residual) <= rtol

    if np.all(converged):
        return format_output(solution)

    for _ in range(max_iterations):
        midpoint = lower + 0.5 * (upper - lower)
        value = residual(midpoint)

        newly_converged = ~converged & (np.abs(value) <= rtol)

        solution = np.where(
            newly_converged,
            midpoint,
            solution,
        )

        converged = converged | newly_converged

        if np.all(converged):
            return format_output(solution)

        lower = np.where(
            ~converged & (value > 0),
            midpoint,
            lower,
        )

        upper = np.where(
            ~converged & (value <= 0),
            midpoint,
            upper,
        )

    raise RuntimeError(
        "Settling solver failed to satisfy force balance. "
        "Check the drag model, tolerance and iteration limit."
    )


def settling_force_balance(
    diameter,
    particle_density,
    fluid_density,
    kinematic_viscosity,
    gravity=9.81,
    model="sphere",
    rtol=1e-8,
    max_iterations=200,
):
    """Solve settling velocity and return force diagnostics."""
    velocity = iterative_settling_velocity(
        diameter,
        particle_density,
        fluid_density,
        kinematic_viscosity,
        gravity=gravity,
        model=model,
        rtol=rtol,
        max_iterations=max_iterations,
    )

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

    residual = np.asarray(weight) + np.asarray(drag)

    re = particle_reynolds_number(
        velocity,
        diameter,
        kinematic_viscosity,
    )

    relative_residual = np.abs(residual) / np.asarray(weight)

    return {
        "settling_velocity": velocity,
        "reynolds_number": re,
        "flow_regime": particle_flow_regime(re),
        "submerged_weight": weight,
        "drag_force": drag,
        "residual": format_output(residual),
        "relative_residual": format_output(relative_residual),
    }
