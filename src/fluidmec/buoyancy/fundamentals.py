"""Fundamental density and buoyancy calculations in SI units.

Vertical forces and signed buoyancy are positive upwards.
Reduced gravity is a non-negative reference-density scale.
"""

import numpy as np

from fluidmec.core._validation import (
    as_float_array,
    format_output,
    validate_non_negative,
    validate_positive,
)


def _finite(value, name):
    """Convert numerical input and reject non-finite values."""
    array = as_float_array(value, name)

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values.")

    return array


def _positive(value, name):
    """Validate strictly positive physical quantities."""
    array = _finite(value, name)
    validate_positive(array, name)
    return array


def _non_negative(value, name):
    """Validate non-negative physical quantities."""
    array = _finite(value, name)
    validate_non_negative(array, name)
    return array


def _density_pair(parcel_density, ambient_density):
    """Validate and broadcast parcel and ambient densities."""
    parcel = _positive(parcel_density, "parcel_density")
    ambient = _positive(ambient_density, "ambient_density")

    return np.broadcast_arrays(parcel, ambient)


def density_anomaly(parcel_density, ambient_density):
    """Return parcel minus ambient density in kg/m^3.

    Parameters
    ----------
    parcel_density : array_like
        Positive parcel density in kg/m^3.
    ambient_density : array_like
        Positive ambient density in kg/m^3.

    Returns
    -------
    float or ndarray
        Signed density anomaly. Positive for denser parcels.
    """
    parcel, ambient = _density_pair(
        parcel_density, ambient_density
    )

    return format_output(parcel - ambient)


def relative_density_anomaly(
    parcel_density,
    ambient_density,
):
    """Return the signed ambient-relative density anomaly.

    Both densities must be positive and expressed in kg/m^3.
    The returned quantity is dimensionless.
    """
    parcel, ambient = _density_pair(
        parcel_density, ambient_density
    )

    return format_output((parcel - ambient) / ambient)


def reduced_gravity(
    parcel_density,
    ambient_density,
    gravity=9.81,
    reference_density=None,
):
    """Return non-negative reduced gravity in m/s^2.

    Parameters
    ----------
    parcel_density : array_like
        Positive parcel density in kg/m^3.
    ambient_density : array_like
        Positive ambient density in kg/m^3.
    gravity : array_like, optional
        Non-negative gravitational acceleration in m/s^2.
    reference_density : array_like or None, optional
        Positive reference density in kg/m^3. Defaults to
        ambient density.

    Returns
    -------
    float or ndarray
        Gravity times absolute density anomaly divided by
        reference density.
    """
    parcel, ambient = _density_pair(
        parcel_density, ambient_density
    )

    g = _non_negative(gravity, "gravity")

    reference = (
        ambient
        if reference_density is None
        else _positive(reference_density, "reference_density")
    )

    return format_output(
        g * np.abs(parcel - ambient) / reference
    )


def buoyancy(
    parcel_density,
    ambient_density,
    gravity=9.81,
    reference_density=None,
):
    """Return signed reference-density buoyancy in m/s^2.

    Positive values indicate upward buoyancy and negative
    values indicate downward buoyancy.

    This is a reference-density acceleration scale, not a
    complete dynamical model of parcel motion.
    """
    parcel, ambient = _density_pair(
        parcel_density, ambient_density
    )

    g = _non_negative(gravity, "gravity")

    reference = (
        ambient
        if reference_density is None
        else _positive(reference_density, "reference_density")
    )

    return format_output(
        g * (ambient - parcel) / reference
    )


def atwood_number(density_1, density_2):
    """Return the non-negative Atwood number.

    Both densities must be positive and use consistent units.
    The result is independent of the ordering of the inputs.
    """
    rho1 = _positive(density_1, "density_1")
    rho2 = _positive(density_2, "density_2")

    rho1, rho2 = np.broadcast_arrays(rho1, rho2)

    scale = np.maximum(rho1, rho2)
    first = rho1 / scale
    second = rho2 / scale

    return format_output(
        np.abs(first - second) / (first + second)
    )


def archimedes_force(
    ambient_density,
    volume,
    gravity=9.81,
):
    """Return upward hydrostatic buoyancy force in newtons.

    Ambient density is in kg/m^3, displaced volume in m^3,
    and gravitational acceleration in m/s^2.

    Assumes a uniform ambient density over the displaced
    volume and a hydrostatic surrounding fluid.
    """
    ambient = _positive(
        ambient_density, "ambient_density"
    )
    v = _non_negative(volume, "volume")
    g = _non_negative(gravity, "gravity")

    return format_output(ambient * g * v)


def parcel_weight(
    parcel_density,
    volume,
    gravity=9.81,
):
    """Return the non-negative parcel weight in newtons.

    Density is in kg/m^3, volume in m^3, and gravity in m/s^2.
    """
    parcel = _positive(
        parcel_density, "parcel_density"
    )
    v = _non_negative(volume, "volume")
    g = _non_negative(gravity, "gravity")

    return format_output(parcel * g * v)


def net_buoyancy_force(
    parcel_density,
    ambient_density,
    volume,
    gravity=9.81,
):
    """Return signed hydrostatic force minus weight in N.

    Positive values indicate an upward net force.
    Densities are in kg/m^3 and volume is in m^3.
    """
    parcel, ambient = _density_pair(
        parcel_density, ambient_density
    )

    v = _non_negative(volume, "volume")
    g = _non_negative(gravity, "gravity")

    return format_output(
        (ambient - parcel) * g * v
    )


def parcel_buoyancy_acceleration(
    parcel_density,
    ambient_density,
    gravity=9.81,
):
    """Return ideal hydrostatic net force per parcel mass.

    The result is signed upwards in m/s^2. This calculation
    excludes added mass, drag, entrainment and dynamic
    pressure effects.
    """
    parcel, ambient = _density_pair(
        parcel_density, ambient_density
    )

    g = _non_negative(gravity, "gravity")

    return format_output(
        g * (ambient - parcel) / parcel
    )


def buoyancy_velocity_scale(
    reduced_gravity_value,
    length,
):
    """Return sqrt(g' L), the buoyancy velocity scale in m/s.

    Reduced gravity must be non-negative in m/s^2 and
    characteristic length must be positive in metres.
    """
    gp = _non_negative(
        reduced_gravity_value, "reduced_gravity"
    )
    length = _positive(length, "length")

    return format_output(np.sqrt(gp * length))


def buoyancy_time_scale(
    reduced_gravity_value,
    length,
):
    """Return sqrt(L/g'), the buoyancy timescale in seconds.

    Zero reduced gravity returns positive infinity because
    no finite buoyancy-driven timescale exists.
    """
    gp = _non_negative(
        reduced_gravity_value, "reduced_gravity"
    )
    length = _positive(length, "length")

    gp, length = np.broadcast_arrays(gp, length)

    ratio = np.full(gp.shape, np.inf, dtype=float)

    np.divide(
        length,
        gp,
        out=ratio,
        where=gp > 0.0,
    )

    return format_output(np.sqrt(ratio))


def densimetric_froude_number(
    velocity,
    reduced_gravity_value,
    length,
):
    """Return the non-negative densimetric Froude number.

    Velocity is in m/s, reduced gravity in m/s^2 and length
    in metres. Reduced gravity and length must be positive.

    Zero reduced gravity is rejected because the
    buoyancy-based Froude number is undefined.
    """
    u = _finite(velocity, "velocity")

    gp = _positive(
        reduced_gravity_value, "reduced_gravity"
    )
    length = _positive(length, "length")

    return format_output(
        np.abs(u) / np.sqrt(gp * length)
    )
