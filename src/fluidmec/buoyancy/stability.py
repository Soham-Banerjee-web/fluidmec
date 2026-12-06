"""Buoyancy oscillations and stratified-flow stability.

Elevation and vertical velocity are positive upwards.
All dimensional quantities use SI units.

The parcel model assumes constant squared buoyancy
frequency, negligible mixing and Boussinesq inertia.
"""

import numpy as np

from fluidmec.core._validation import format_output

from .fundamentals import (
    _finite,
    _non_negative,
    _positive,
)
from .stratification import buoyancy_gradient


def brunt_vaisala_frequency_squared(
    density_gradient,
    reference_density,
    gravity=9.81,
):
    """Return signed squared buoyancy frequency in s^-2.

    Positive values indicate stable density stratification.
    Negative values indicate convective instability.
    """
    return buoyancy_gradient(
        density_gradient,
        reference_density,
        gravity,
    )


def brunt_vaisala_frequency(
    density_gradient,
    reference_density,
    gravity=9.81,
):
    """Return real buoyancy angular frequency in rad/s.

    Neutral stratification returns zero. Unstable
    stratification is rejected because its frequency
    is imaginary in the oscillator formulation.
    """
    n2 = brunt_vaisala_frequency_squared(
        density_gradient,
        reference_density,
        gravity,
    )

    n2 = _non_negative(
        n2, "squared_buoyancy_frequency"
    )

    return format_output(np.sqrt(n2))


def buoyancy_oscillation_period(frequency):
    """Return buoyancy oscillation period in seconds.

    Frequency is a nonnegative angular frequency in rad/s.
    Zero frequency returns infinity, representing the
    absence of a finite oscillation period.
    """
    n = _non_negative(frequency, "frequency")

    result = np.full_like(n, np.inf, dtype=float)

    np.divide(
        2 * np.pi,
        n,
        out=result,
        where=n > 0,
    )

    return format_output(result)


def convective_growth_rate(frequency_squared):
    """Return convective exponential growth rate in s^-1.

    Negative squared frequency produces a positive growth
    rate. Stable and neutral conditions return zero.
    """
    n2 = _finite(
        frequency_squared, "frequency_squared"
    )

    return format_output(
        np.sqrt(np.maximum(-n2, 0.0))
    )


def restoring_acceleration(
    displacement,
    frequency_squared,
):
    """Return signed vertical acceleration in m/s^2.

    Positive acceleration is upward. Negative squared
    frequency produces acceleration away from equilibrium.
    """
    eta = _finite(displacement, "displacement")
    n2 = _finite(
        frequency_squared, "frequency_squared"
    )

    return format_output(-n2 * eta)


def restoring_force(
    displacement,
    frequency_squared,
    reference_density,
    parcel_volume,
):
    """Return signed Boussinesq parcel force in newtons.

    The inertial mass is reference density times volume.
    """
    rho0 = _positive(
        reference_density, "reference_density"
    )
    volume = _positive(
        parcel_volume, "parcel_volume"
    )

    acceleration = restoring_acceleration(
        displacement, frequency_squared
    )

    return format_output(
        rho0 * volume * acceleration
    )


def _parcel_state(
    time,
    initial_displacement,
    initial_velocity,
    frequency_squared,
):
    """Return analytical displacement and velocity arrays."""
    t = _non_negative(time, "time")
    eta0 = _finite(
        initial_displacement, "initial_displacement"
    )
    w0 = _finite(
        initial_velocity, "initial_velocity"
    )
    n2 = _finite(
        frequency_squared, "frequency_squared"
    )

    t, eta0, w0, n2 = np.broadcast_arrays(
        t, eta0, w0, n2
    )

    eta = np.empty_like(t, dtype=float)
    w = np.empty_like(t, dtype=float)

    stable = n2 > 0
    neutral = n2 == 0
    unstable = n2 < 0

    n = np.sqrt(n2[stable])
    ts = t[stable]
    phase = n * ts

    # sinc(x) = sin(pi*x)/(pi*x).
    # This avoids division by small buoyancy frequencies.
    eta[stable] = (
        eta0[stable] * np.cos(phase)
        + w0[stable] * ts
        * np.sinc(phase / np.pi)
    )

    w[stable] = (
        -n * eta0[stable] * np.sin(phase)
        + w0[stable] * np.cos(phase)
    )

    eta[neutral] = (
        eta0[neutral] + w0[neutral] * t[neutral]
    )
    w[neutral] = w0[neutral]

    sigma = np.sqrt(-n2[unstable])
    tu = t[unstable]
    phase = sigma * tu

    try:
        with np.errstate(over="raise", invalid="raise"):
            sinhc = np.ones_like(phase)

            np.divide(
                np.sinh(phase),
                phase,
                out=sinhc,
                where=phase != 0,
            )

            eta[unstable] = (
                eta0[unstable] * np.cosh(phase)
                + w0[unstable] * tu * sinhc
            )

            w[unstable] = (
                sigma * eta0[unstable] * np.sinh(phase)
                + w0[unstable] * np.cosh(phase)
            )
    except FloatingPointError as exc:
        raise ValueError(
            "Unstable parcel solution exceeds numerical range."
        ) from exc

    if not np.all(np.isfinite(eta)):
        raise ValueError("Non-finite parcel displacement.")

    if not np.all(np.isfinite(w)):
        raise ValueError("Non-finite parcel velocity.")

    return eta, w


def parcel_displacement(
    time,
    initial_displacement,
    initial_velocity,
    frequency_squared,
):
    """Return analytical parcel displacement in metres.

    Supports stable, neutral and unstable constant
    stratification. Time must be nonnegative.
    """
    eta, _ = _parcel_state(
        time,
        initial_displacement,
        initial_velocity,
        frequency_squared,
    )

    return format_output(eta)


def parcel_vertical_velocity(
    time,
    initial_displacement,
    initial_velocity,
    frequency_squared,
):
    """Return analytical vertical parcel velocity in m/s."""
    _, w = _parcel_state(
        time,
        initial_displacement,
        initial_velocity,
        frequency_squared,
    )

    return format_output(w)


def parcel_specific_energy(
    displacement,
    vertical_velocity,
    frequency_squared,
):
    """Return quadratic parcel energy invariant in J/kg.

    For unstable stratification the potential term is
    negative and the invariant is not positive definite.
    """
    eta = _finite(displacement, "displacement")
    w = _finite(
        vertical_velocity, "vertical_velocity"
    )
    n2 = _finite(
        frequency_squared, "frequency_squared"
    )

    return format_output(
        0.5 * w**2 + 0.5 * n2 * eta**2
    )


def gradient_richardson_number(
    frequency_squared,
    du_dz,
    dv_dz=0.0,
):
    """Return gradient Richardson number.

    Shear components are in s^-1.

    Zero shear with nonzero stratification returns
    signed infinity. Zero shear and zero stratification
    returns NaN because the ratio is undefined.
    """
    n2 = _finite(
        frequency_squared, "frequency_squared"
    )
    du = _finite(du_dz, "du_dz")
    dv = _finite(dv_dz, "dv_dz")

    n2, du, dv = np.broadcast_arrays(n2, du, dv)

    shear = np.hypot(du, dv)

    result = np.full_like(n2, np.nan, dtype=float)

    with np.errstate(over="ignore", under="ignore"):
        np.divide(
            n2,
            shear,
            out=result,
            where=shear > 0,
        )

        np.divide(
            result,
            shear,
            out=result,
            where=shear > 0,
        )

    result = np.where(
        (shear == 0) & (n2 > 0),
        np.inf,
        result,
    )

    result = np.where(
        (shear == 0) & (n2 < 0),
        -np.inf,
        result,
    )

    return format_output(result)


def richardson_stability_status(
    richardson_number,
    critical_value=0.25,
    tolerance=1e-10,
):
    """Classify local gradient Richardson screening.

    This is not a complete flow stability analysis.

    NaN denotes an undefined Richardson number.
    Signed infinity is supported for zero-shear limits.
    """
    ri = np.asarray(richardson_number, dtype=float)

    critical = _positive(
        critical_value, "critical_value"
    )

    tol = _non_negative(tolerance, "tolerance")

    if np.any(tol >= critical):
        raise ValueError(
            "tolerance must be smaller than critical_value."
        )

    result = np.select(
        [
            np.isnan(ri),
            ri < 0,
            np.abs(ri - critical) <= tol,
            ri > critical + tol,
        ],
        [
            "undefined",
            "convectively_unstable",
            "threshold",
            "above_threshold",
        ],
        default="criterion_not_met",
    )

    return (
        str(result.item())
        if result.ndim == 0
        else result
    )


def solve_buoyancy_oscillator(
    initial_displacement,
    initial_velocity,
    frequency_squared,
    duration,
    n_steps,
):
    """Integrate parcel motion using velocity Verlet.

    All physical parameters must be scalars. Duration
    must be positive and n_steps a positive integer.

    For stable stratification, the strict timestep
    condition sqrt(N^2)*dt < 2 is enforced.

    Returns time, displacement, velocity, acceleration,
    specific energy, energy error and timestep metadata.
    """
    values = [
        _finite(
            initial_displacement, "initial_displacement"
        ),
        _finite(
            initial_velocity, "initial_velocity"
        ),
        _finite(
            frequency_squared, "frequency_squared"
        ),
        _positive(duration, "duration"),
    ]

    if any(value.ndim != 0 for value in values):
        raise ValueError(
            "Oscillator parameters must be scalars."
        )

    eta0, w0, n2, duration = map(float, values)

    if (
        isinstance(n_steps, (bool, np.bool_))
        or not isinstance(n_steps, (int, np.integer))
        or n_steps < 1
    ):
        raise ValueError(
            "n_steps must be a positive integer."
        )

    dt = duration / n_steps

    if dt <= 0:
        raise ValueError("Timestep must be positive.")

    timestep_parameter = np.sqrt(abs(n2)) * dt

    if n2 > 0 and timestep_parameter >= 2:
        raise ValueError(
            "Stable oscillator requires sqrt(N^2)*dt < 2."
        )

    time = np.linspace(0.0, duration, n_steps + 1)

    eta = np.empty(n_steps + 1)
    w = np.empty(n_steps + 1)
    acceleration = np.empty(n_steps + 1)

    eta[0] = eta0
    w[0] = w0
    acceleration[0] = -n2 * eta0

    try:
        with np.errstate(over="raise", invalid="raise"):
            for i in range(n_steps):
                eta[i + 1] = (
                    eta[i]
                    + dt * w[i]
                    + 0.5 * dt**2 * acceleration[i]
                )

                acceleration[i + 1] = (
                    -n2 * eta[i + 1]
                )

                w[i + 1] = (
                    w[i]
                    + 0.5 * dt
                    * (acceleration[i] + acceleration[i + 1])
                )

            energy = parcel_specific_energy(
                eta, w, n2
            )

    except FloatingPointError as exc:
        raise ValueError(
            "Numerical oscillator exceeded floating-point range."
        ) from exc

    if not all(
        np.all(np.isfinite(array))
        for array in (eta, w, acceleration, energy)
    ):
        raise ValueError("Non-finite oscillator solution.")

    return {
        "time": time,
        "displacement": eta,
        "velocity": w,
        "acceleration": acceleration,
        "specific_energy": energy,
        "energy_error": energy - energy[0],
        "time_step": dt,
        "timestep_parameter": float(timestep_parameter),
    }
