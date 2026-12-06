"""Linear internal gravity waves in stratified fluids.

All dimensional inputs use SI units.
The upper layer is indexed 1 and the lower layer 2.

The two-layer model assumes stable or neutral density
stratification, rigid horizontal boundaries, inviscid
flow, no background current and small wave amplitude.
"""

import numpy as np

from fluidmec.core._validation import format_output

from .fundamentals import (
    _finite,
    _non_negative,
    _positive,
)


def _layers(
    upper_depth,
    lower_depth,
    upper_density,
    lower_density,
    gravity,
):
    """Validate and broadcast two-layer parameters."""
    h1 = _positive(upper_depth, "upper_depth")
    h2 = _positive(lower_depth, "lower_depth")
    r1 = _positive(upper_density, "upper_density")
    r2 = _positive(lower_density, "lower_density")
    g = _non_negative(gravity, "gravity")

    h1, h2, r1, r2, g = np.broadcast_arrays(
        h1, h2, r1, r2, g
    )

    if np.any(r2 < r1):
        raise ValueError(
            "Lower density must not be below upper density."
        )

    return h1, h2, r1, r2, g


def internal_effective_depth(
    upper_depth,
    lower_depth,
):
    """Return effective internal wave depth in metres."""
    h1 = _positive(upper_depth, "upper_depth")
    h2 = _positive(lower_depth, "lower_depth")

    return format_output(
        1.0 / (1.0 / h1 + 1.0 / h2)
    )


def internal_long_wave_speed(
    reduced_gravity,
    upper_depth,
    lower_depth,
):
    """Return Boussinesq long internal wave speed in m/s."""
    gp = _non_negative(
        reduced_gravity, "reduced_gravity"
    )

    he = internal_effective_depth(
        upper_depth, lower_depth
    )

    return format_output(np.sqrt(gp * he))


def two_layer_long_wave_speed(
    upper_depth,
    lower_depth,
    upper_density,
    lower_density,
    gravity=9.81,
):
    """Return full-density rigid-lid long-wave speed."""
    h1, h2, r1, r2, g = _layers(
        upper_depth,
        lower_depth,
        upper_density,
        lower_density,
        gravity,
    )

    return format_output(
        np.sqrt(
            g * (r2 - r1)
            / (r1 / h1 + r2 / h2)
        )
    )


def _dispersion_terms(
    wavenumber,
    upper_depth,
    lower_depth,
    upper_density,
    lower_density,
    gravity,
):
    """Return validated finite-depth dispersion terms."""
    k = _non_negative(
        wavenumber, "wavenumber"
    )

    h1, h2, r1, r2, g = _layers(
        upper_depth,
        lower_depth,
        upper_density,
        lower_density,
        gravity,
    )

    k, h1, h2, r1, r2, g = np.broadcast_arrays(
        k, h1, h2, r1, r2, g
    )

    x1 = k * h1
    x2 = k * h2

    t1 = np.tanh(x1)
    t2 = np.tanh(x2)

    # tanh(k*h)/k has a finite limit h at k=0.
    q1 = h1.copy()
    q2 = h2.copy()

    np.divide(t1, k, out=q1, where=k > 0)
    np.divide(t2, k, out=q2, where=k > 0)

    cp = np.sqrt(
        g * (r2 - r1)
        / (r1 / q1 + r2 / q2)
    )

    return k, x1, x2, t1, t2, q1, q2, r1, r2, cp


def internal_wave_angular_frequency(
    wavenumber,
    upper_depth,
    lower_depth,
    upper_density,
    lower_density,
    gravity=9.81,
):
    """Return finite-depth angular frequency in rad/s."""
    terms = _dispersion_terms(
        wavenumber,
        upper_depth,
        lower_depth,
        upper_density,
        lower_density,
        gravity,
    )

    return format_output(terms[0] * terms[-1])


def internal_wave_phase_velocity(
    wavenumber,
    upper_depth,
    lower_depth,
    upper_density,
    lower_density,
    gravity=9.81,
):
    """Return phase velocity, including the k=0 limit."""
    terms = _dispersion_terms(
        wavenumber,
        upper_depth,
        lower_depth,
        upper_density,
        lower_density,
        gravity,
    )

    return format_output(terms[-1])


def _group_factor(x, tangent):
    """Evaluate x*sech(x)^2/tanh(x) robustly."""
    result = np.ones_like(x, dtype=float)

    sech_squared = np.maximum(
        1.0 - tangent**2, 0.0
    )

    np.divide(
        x * sech_squared,
        tangent,
        out=result,
        where=tangent > 0,
    )

    return result


def internal_wave_group_velocity(
    wavenumber,
    upper_depth,
    lower_depth,
    upper_density,
    lower_density,
    gravity=9.81,
):
    """Return analytical group velocity in m/s."""
    terms = _dispersion_terms(
        wavenumber,
        upper_depth,
        lower_depth,
        upper_density,
        lower_density,
        gravity,
    )

    _, x1, x2, t1, t2, q1, q2, r1, r2, cp = terms

    weight1 = r1 / q1
    weight2 = r2 / q2

    correction = (
        weight1 * _group_factor(x1, t1)
        + weight2 * _group_factor(x2, t2)
    ) / (weight1 + weight2)

    return format_output(
        0.5 * cp * (1.0 + correction)
    )


def internal_wave_wavenumber(
    angular_frequency,
    upper_depth,
    lower_depth,
    upper_density,
    lower_density,
    gravity=9.81,
    rtol=1e-10,
    max_iterations=200,
):
    """Solve the rigid-lid dispersion relation by bisection.

    Physical parameters must be scalar. Angular frequency
    may be a scalar or array. Zero frequency returns zero
    wavenumber by convention.
    """
    layers = _layers(
        upper_depth,
        lower_depth,
        upper_density,
        lower_density,
        gravity,
    )

    if any(value.ndim != 0 for value in layers):
        raise ValueError(
            "Layer parameters must be scalars."
        )

    h1, h2, r1, r2, g = map(float, layers)

    omega = _non_negative(
        angular_frequency, "angular_frequency"
    )

    tolerance = _positive(rtol, "rtol")

    if tolerance.ndim != 0 or tolerance >= 1:
        raise ValueError("rtol must be a scalar in (0, 1).")

    if (
        isinstance(max_iterations, (bool, np.bool_))
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 1
    ):
        raise ValueError(
            "max_iterations must be a positive integer."
        )

    c0 = two_layer_long_wave_speed(
        h1, h2, r1, r2, g
    )

    result = np.zeros_like(omega, dtype=float)

    if c0 == 0:
        if np.any(omega > 0):
            raise ValueError(
                "No positive-frequency gravity wave exists."
            )
        return format_output(result)

    def frequency(k):
        return internal_wave_angular_frequency(
            k, h1, h2, r1, r2, g
        )

    for index in np.ndindex(omega.shape):
        target = float(omega[index])

        if target == 0:
            continue

        low = 0.0
        high = target / c0

        if not np.isfinite(high) or high <= 0:
            raise ValueError(
                "Initial wavenumber exceeds numerical range."
            )

        for _ in range(max_iterations):
            if frequency(high) >= target:
                break

            high *= 2.0

            if not np.isfinite(high):
                raise ValueError(
                    "Wavenumber bracket overflow."
                )
        else:
            raise RuntimeError(
                "Could not bracket internal wave root."
            )

        for _ in range(max_iterations):
            middle = low + 0.5 * (high - low)
            computed = frequency(middle)

            if abs(computed - target) <= tolerance * target:
                result[index] = middle
                break

            if computed < target:
                low = middle
            else:
                high = middle
        else:
            raise RuntimeError(
                "Internal wave solver did not converge."
            )

    return format_output(result)


def internal_wave_elevation(
    position,
    time,
    amplitude,
    wavenumber,
    angular_frequency,
    phase=0.0,
):
    """Return progressive interfacial elevation in metres."""
    x = _finite(position, "position")
    t = _finite(time, "time")
    a = _non_negative(amplitude, "amplitude")
    k = _non_negative(wavenumber, "wavenumber")
    omega = _non_negative(
        angular_frequency, "angular_frequency"
    )
    theta = _finite(phase, "phase")

    return format_output(
        a * np.cos(k * x - omega * t + theta)
    )


def internal_long_wave_velocities(
    elevation,
    wave_speed,
    upper_depth,
    lower_depth,
):
    """Return upper and lower layer-averaged velocities.

    Positive wave speed represents rightward propagation.
    A negative wave speed represents leftward propagation.
    """
    eta = _finite(elevation, "elevation")
    c = _finite(wave_speed, "wave_speed")
    h1 = _positive(upper_depth, "upper_depth")
    h2 = _positive(lower_depth, "lower_depth")

    eta, c, h1, h2 = np.broadcast_arrays(
        eta, c, h1, h2
    )

    return (
        format_output(-c * eta / h1),
        format_output(c * eta / h2),
    )


def internal_wave_energy(
    amplitude,
    upper_density,
    lower_density,
    gravity=9.81,
):
    """Return mean total linear wave energy in J/m^2."""
    a = _non_negative(amplitude, "amplitude")

    _, _, r1, r2, g = _layers(
        1.0, 1.0,
        upper_density,
        lower_density,
        gravity,
    )

    return format_output(
        0.5 * g * (r2 - r1) * a**2
    )


def internal_wave_energy_flux(
    amplitude,
    group_velocity,
    upper_density,
    lower_density,
    gravity=9.81,
):
    """Return signed mean energy flux in W/m."""
    cg = _finite(
        group_velocity, "group_velocity"
    )

    energy = internal_wave_energy(
        amplitude,
        upper_density,
        lower_density,
        gravity,
    )

    return format_output(energy * cg)


def continuous_internal_wave_frequency(
    horizontal_wavenumber,
    vertical_wavenumber,
    buoyancy_frequency,
):
    """Return nonrotating continuous-stratification frequency.

    Assumes constant real buoyancy frequency and an
    unbounded or locally plane-wave Boussinesq model.
    """
    kh = _non_negative(
        horizontal_wavenumber,
        "horizontal_wavenumber",
    )

    m = _finite(
        vertical_wavenumber,
        "vertical_wavenumber",
    )

    n = _non_negative(
        buoyancy_frequency,
        "buoyancy_frequency",
    )

    magnitude = np.hypot(kh, m)

    if np.any(magnitude == 0):
        raise ValueError(
            "Total wavenumber must be nonzero."
        )

    return format_output(
        n * (kh / magnitude)
    )
