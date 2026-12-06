"""Numerical integration of idealized buoyancy-driven flows."""

import numpy as np

from fluidmec.core._validation import format_output

from .fundamentals import (
    _finite,
    _non_negative,
    _positive,
)


def _scalar(value, name, validator):
    result = validator(value, name)

    if np.ndim(result) != 0:
        raise ValueError(f"{name} must be scalar.")

    return float(result)


def buoyancy_euler_step(state, derivative, step):
    """Return one explicit Euler integration step."""
    y = _finite(state, "state")
    dy = _finite(derivative, "derivative")
    dt = _positive(step, "step")

    return format_output(y + dt * dy)


def buoyancy_rk4_step(rhs, coordinate, state, step):
    """Return one classical fourth-order Runge-Kutta step."""
    x = _scalar(coordinate, "coordinate", _finite)
    h = _scalar(step, "step", _positive)
    y = np.asarray(_finite(state, "state"))

    k1 = np.asarray(rhs(x, y), dtype=float)
    k2 = np.asarray(rhs(x + h / 2, y + h * k1 / 2))
    k3 = np.asarray(rhs(x + h / 2, y + h * k2 / 2))
    k4 = np.asarray(rhs(x + h, y + h * k3))

    result = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    if not np.all(np.isfinite(result)):
        raise ValueError("Nonfinite integration result.")

    return format_output(result)


def plume_integral_rhs(
    state,
    entrainment=0.1,
    buoyancy_frequency_squared=0.0,
):
    """Return derivatives of Q, M and F with height."""
    y = np.asarray(_finite(state, "state"))

    if y.shape != (3,):
        raise ValueError("State must contain Q, M and F.")

    q, m, f = y

    if q <= 0 or m <= 0:
        raise ValueError("Q and M must be positive.")

    a = _scalar(entrainment, "entrainment", _positive)
    n2 = _scalar(
        buoyancy_frequency_squared,
        "buoyancy_frequency_squared",
        _non_negative,
    )

    return np.array(
        [
            2 * a * np.sqrt(np.pi * m),
            f * q / m,
            -n2 * q,
        ]
    )


def solve_integral_plume(
    height,
    source_volume_flux,
    source_momentum_flux,
    source_buoyancy_flux,
    entrainment=0.1,
    buoyancy_frequency_squared=0.0,
):
    """Integrate plume flux equations using fixed-grid RK4."""
    z = np.asarray(_finite(height, "height"))

    if z.ndim != 1 or z.size < 2:
        raise ValueError("Height must be a 1D grid.")

    if np.any(np.diff(z) <= 0):
        raise ValueError("Height must increase strictly.")

    initial = np.array(
        [
            _scalar(
                source_volume_flux,
                "source_volume_flux",
                _positive,
            ),
            _scalar(
                source_momentum_flux,
                "source_momentum_flux",
                _positive,
            ),
            _scalar(
                source_buoyancy_flux,
                "source_buoyancy_flux",
                _finite,
            ),
        ]
    )

    states = np.empty((z.size, 3))
    states[0] = initial

    def rhs(_, state):
        return plume_integral_rhs(
            state,
            entrainment,
            buoyancy_frequency_squared,
        )

    for i, dz in enumerate(np.diff(z)):
        states[i + 1] = buoyancy_rk4_step(rhs, z[i], states[i], dz)

        if np.any(states[i + 1, :2] <= 0):
            raise ValueError(
                "Plume momentum or volume flux exhausted. "
                "Reduce the integration domain or step."
            )

    q, m, f = states.T

    return {
        "height": z,
        "volume_flux": q,
        "momentum_flux": m,
        "buoyancy_flux": f,
        "velocity": m / q,
        "radius": q / np.sqrt(np.pi * m),
        "buoyancy": f / q,
    }


def gravity_current_slumping_distance(
    time,
    reduced_gravity,
    current_depth,
    froude_number=1.0,
):
    """Return constant-speed slumping distance."""
    t = _non_negative(time, "time")
    gp = _non_negative(reduced_gravity, "reduced_gravity")
    h = _positive(current_depth, "current_depth")
    fr = _non_negative(froude_number, "froude_number")

    return format_output(t * fr * np.sqrt(gp * h))


def gravity_current_inertial_position(
    time,
    reduced_gravity,
    volume_per_width,
    froude_number=1.0,
    initial_length=0.0,
):
    """Return idealized constant-volume planar front position."""
    t = _non_negative(time, "time")
    gp = _non_negative(reduced_gravity, "reduced_gravity")
    v = _positive(volume_per_width, "volume_per_width")
    fr = _non_negative(froude_number, "froude_number")
    x0 = _non_negative(initial_length, "initial_length")

    return format_output((x0**1.5 + 1.5 * fr * np.sqrt(gp * v) * t) ** (2 / 3))


def gravity_current_inertial_velocity(
    position,
    reduced_gravity,
    volume_per_width,
    froude_number=1.0,
):
    """Return planar constant-volume inertial front speed."""
    x = _positive(position, "position")
    gp = _non_negative(reduced_gravity, "reduced_gravity")
    v = _positive(volume_per_width, "volume_per_width")
    fr = _non_negative(froude_number, "froude_number")

    return format_output(fr * np.sqrt(gp * v / x))


def gravity_current_mean_depth(
    volume_per_width,
    current_length,
):
    """Return depth from planar volume conservation."""
    v = _non_negative(volume_per_width, "volume_per_width")
    x = _positive(current_length, "current_length")

    return format_output(v / x)


def buoyancy_advection_cfl(
    velocity,
    time_step,
    cell_width,
):
    """Return advective Courant number."""
    u = _finite(velocity, "velocity")
    dt = _non_negative(time_step, "time_step")
    dx = _positive(cell_width, "cell_width")

    return format_output(np.abs(u) * dt / dx)


def buoyancy_diffusion_number(
    diffusivity,
    time_step,
    cell_width,
):
    """Return explicit diffusion stability number."""
    k = _non_negative(diffusivity, "diffusivity")
    dt = _non_negative(time_step, "time_step")
    dx = _positive(cell_width, "cell_width")

    return format_output(k * dt / dx**2)


def buoyancy_stable_time_step(
    velocity,
    diffusivity,
    cell_width,
    safety_factor=0.8,
):
    """Return sufficient 1D explicit upwind-diffusion step."""
    u = _finite(velocity, "velocity")
    k = _non_negative(diffusivity, "diffusivity")
    dx = _positive(cell_width, "cell_width")
    s = _scalar(safety_factor, "safety_factor", _positive)

    if s > 1:
        raise ValueError("Safety factor must not exceed one.")

    rate = np.abs(u) / dx + 2 * k / dx**2

    maximum = float(np.max(rate))

    return np.inf if maximum == 0 else s / maximum


def solve_buoyancy_advection_diffusion(
    initial_buoyancy,
    velocity,
    diffusivity,
    cell_width,
    time_step,
    n_steps,
):
    """Solve 1D periodic buoyancy transport explicitly."""
    b = np.asarray(_finite(initial_buoyancy, "initial_buoyancy")).copy()

    if b.ndim != 1 or b.size < 3:
        raise ValueError("At least three cells are required.")

    u = _scalar(velocity, "velocity", _finite)
    k = _scalar(diffusivity, "diffusivity", _non_negative)
    dx = _scalar(cell_width, "cell_width", _positive)
    dt = _scalar(time_step, "time_step", _positive)

    if (
        isinstance(n_steps, (bool, np.bool_))
        or not isinstance(n_steps, (int, np.integer))
        or n_steps < 1
    ):
        raise ValueError("n_steps must be a positive integer.")

    c = abs(u) * dt / dx
    d = k * dt / dx**2

    if c + 2 * d > 1 + 1e-12:
        raise ValueError("Explicit stability condition violated.")

    history = np.empty((n_steps + 1, b.size))
    history[0] = b

    for i in range(n_steps):
        left = np.roll(b, 1)
        right = np.roll(b, -1)

        gradient = b - left if u >= 0 else b - right

        b = b - c * gradient + d * (left - 2 * b + right)

        history[i + 1] = b

    inventory = np.sum(history, axis=1) * dx

    return {
        "time": np.arange(n_steps + 1) * dt,
        "buoyancy": history,
        "inventory": inventory,
        "conservation_residual": inventory - inventory[0],
        "cfl": c,
        "diffusion_number": d,
    }
