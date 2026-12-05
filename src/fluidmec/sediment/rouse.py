"""Analytical Rouse suspended sediment concentration profiles.

All dimensional quantities use SI units.

Profiles are restricted to the modelled suspension layer
between the reference elevation and the free surface.
"""

import numpy as np

from fluidmec.core._validation import format_output
from fluidmec.sediment.properties import (
    _non_negative,
    _positive,
)
from fluidmec.sediment.suspended import (
    _concentration,
    mass_sediment_concentration,
    suspended_sediment_discharge,
)


def _geometry(elevation, water_depth, reference_elevation):
    """Validate and broadcast Rouse profile geometry."""
    z = _positive(elevation, "elevation")
    h = _positive(water_depth, "water_depth")
    a = _positive(reference_elevation, "reference_elevation")

    z, h, a = np.broadcast_arrays(z, h, a)

    if np.any(a >= h):
        raise ValueError("Reference elevation must be below the surface.")

    if np.any((z < a) | (z > h)):
        raise ValueError("Elevation must lie between reference and surface.")

    return z, h, a


def _scalar(value, name):
    """Require a finite scalar."""
    array = np.asarray(value, dtype=float)

    if array.ndim != 0 or not np.isfinite(array):
        raise ValueError(f"{name} must be a finite scalar.")

    return float(array)


def rouse_concentration_ratio(
    elevation,
    water_depth,
    reference_elevation,
    rouse,
):
    """Calculate C(z)/Ca for a nonnegative Rouse number.

    The zero-Rouse-number limit is uniform, including
    at the free surface.
    """
    z, h, a = _geometry(elevation, water_depth, reference_elevation)

    p = _non_negative(rouse, "rouse_number")

    z, h, a, p = np.broadcast_arrays(z, h, a, p)

    result = np.ones(z.shape, dtype=float)

    interior = (z < h) & (p > 0) & (z > a)

    # Evaluate in logarithmic space to avoid large
    # intermediate powers near the model boundaries.
    zi = z[interior]
    hi = h[interior]
    ai = a[interior]

    log_ratio = np.log(hi - zi) - np.log(zi) + np.log(ai) - np.log(hi - ai)

    log_ratio = np.minimum(log_ratio, 0.0)

    with np.errstate(under="ignore", over="ignore"):
        result[interior] = np.exp(p[interior] * log_ratio)

    result[(z == h) & (p > 0)] = 0.0

    return format_output(result)


def rouse_concentration(
    elevation,
    water_depth,
    reference_elevation,
    reference_concentration,
    rouse,
):
    """Calculate volumetric sediment concentration."""
    ca = _concentration(reference_concentration)

    ratio = rouse_concentration_ratio(
        elevation,
        water_depth,
        reference_elevation,
        rouse,
    )

    return format_output(ca * ratio)


def rouse_mass_concentration(
    elevation,
    water_depth,
    reference_elevation,
    reference_concentration,
    rouse,
    particle_density,
):
    """Calculate local sediment mass concentration in kg/m3."""
    cv = rouse_concentration(
        elevation,
        water_depth,
        reference_elevation,
        reference_concentration,
        rouse,
    )

    return mass_sediment_concentration(cv, particle_density)


def rouse_reference_concentration(
    elevation,
    water_depth,
    reference_elevation,
    measured_concentration,
    rouse,
):
    """Infer reference concentration from a local measurement.

    Reject locations where the concentration ratio is zero
    and the reference concentration cannot be identified.
    """
    cv = _concentration(measured_concentration)

    ratio = np.asarray(
        rouse_concentration_ratio(
            elevation,
            water_depth,
            reference_elevation,
            rouse,
        )
    )

    if np.any(ratio <= 0):
        raise ValueError(
            "Reference concentration cannot be inferred "
            "from a zero concentration ratio."
        )

    with np.errstate(over="ignore"):
        ca = cv / ratio

    return format_output(_concentration(ca))


def rouse_concentration_gradient(
    elevation,
    water_depth,
    reference_elevation,
    reference_concentration,
    rouse,
):
    """Calculate the analytical vertical gradient in 1/m.

    The free-surface endpoint is excluded.
    """
    z, h, a = _geometry(elevation, water_depth, reference_elevation)

    if np.any(z >= h):
        raise ValueError("Gradient requires elevation below the surface.")

    p = _non_negative(rouse, "rouse_number")

    cv = rouse_concentration(z, h, a, reference_concentration, p)

    return format_output(-p * cv * (1.0 / z + 1.0 / (h - z)))


def rouse_elevation_grid(
    water_depth,
    reference_elevation,
    n_points=501,
    spacing="linear",
):
    """Generate a grid from reference elevation to surface.

    Linear and geometric elevation spacing are supported.
    """
    h = _scalar(water_depth, "water_depth")
    a = _scalar(reference_elevation, "reference_elevation")

    _geometry(a, h, a)

    if (
        isinstance(n_points, (bool, np.bool_))
        or not isinstance(n_points, (int, np.integer))
        or n_points < 2
    ):
        raise ValueError("n_points must be an integer of at least two.")

    if spacing == "linear":
        z = np.linspace(a, h, n_points)

    elif spacing == "geometric":
        z = np.geomspace(a, h, n_points)

    else:
        raise ValueError("spacing must be linear or geometric.")

    z[0] = a
    z[-1] = h

    if np.any(np.diff(z) <= 0):
        raise ValueError("Grid resolution exceeds numerical precision.")

    return z


def _profile_grid(
    water_depth,
    reference_elevation,
    reference_concentration,
    rouse,
    n_points,
    spacing,
):
    """Generate a single-class concentration profile."""
    ca = _scalar(reference_concentration, "reference_concentration")

    p = _scalar(rouse, "rouse_number")

    z = rouse_elevation_grid(
        water_depth,
        reference_elevation,
        n_points,
        spacing,
    )

    cv = rouse_concentration(
        z,
        water_depth,
        reference_elevation,
        ca,
        p,
    )

    return z, cv


def rouse_sediment_inventory(
    water_depth,
    reference_elevation,
    reference_concentration,
    rouse,
    n_points=501,
    spacing="linear",
):
    """Integrate suspended solid volume per bed area in m."""
    z, cv = _profile_grid(
        water_depth,
        reference_elevation,
        reference_concentration,
        rouse,
        n_points,
        spacing,
    )

    return suspended_sediment_discharge(z, 1.0, cv)


def rouse_mass_inventory(
    water_depth,
    reference_elevation,
    reference_concentration,
    rouse,
    particle_density,
    n_points=501,
    spacing="linear",
):
    """Calculate suspended sediment mass per bed area."""
    rho_p = _positive(particle_density, "particle_density")

    inventory = rouse_sediment_inventory(
        water_depth,
        reference_elevation,
        reference_concentration,
        rouse,
        n_points,
        spacing,
    )

    return format_output(rho_p * inventory)


def rouse_depth_averaged_concentration(
    water_depth,
    reference_elevation,
    reference_concentration,
    rouse,
    n_points=501,
    spacing="linear",
):
    """Calculate mean concentration over the layer a <= z <= h."""
    inventory = rouse_sediment_inventory(
        water_depth,
        reference_elevation,
        reference_concentration,
        rouse,
        n_points,
        spacing,
    )

    return format_output(inventory / (water_depth - reference_elevation))


def rouse_suspended_discharge(
    elevation,
    velocity,
    water_depth,
    reference_elevation,
    reference_concentration,
    rouse,
):
    """Integrate signed Rouse suspended transport in m2/s.

    Integration is over the supplied elevation interval.
    """
    cv = rouse_concentration(
        elevation,
        water_depth,
        reference_elevation,
        reference_concentration,
        rouse,
    )

    return suspended_sediment_discharge(elevation, velocity, cv)


def rouse_transport_velocity(
    elevation,
    velocity,
    water_depth,
    reference_elevation,
    reference_concentration,
    rouse,
):
    """Calculate concentration-weighted velocity in m/s."""
    cv = rouse_concentration(
        elevation,
        water_depth,
        reference_elevation,
        reference_concentration,
        rouse,
    )

    inventory = np.asarray(suspended_sediment_discharge(elevation, 1.0, cv))

    if np.any(inventory <= 0):
        raise ValueError("Transport velocity requires positive inventory.")

    discharge = suspended_sediment_discharge(elevation, velocity, cv)

    return format_output(discharge / inventory)


def multiclass_rouse_concentration(
    elevation,
    water_depth,
    reference_elevation,
    reference_concentrations,
    rouse_numbers,
):
    """Sum concentration profiles for multiple sediment classes.

    Class inputs must be nonempty one-dimensional arrays
    of equal length. All classes share one reference elevation.
    """
    ca = _concentration(reference_concentrations)

    p = _non_negative(rouse_numbers, "rouse_numbers")

    if ca.ndim != 1 or p.ndim != 1 or ca.size == 0 or ca.shape != p.shape:
        raise ValueError("Class inputs must be nonempty matching 1D arrays.")

    if np.sum(ca) > 1.0:
        raise ValueError("Combined reference concentration exceeds one.")

    h = _scalar(water_depth, "water_depth")
    a = _scalar(reference_elevation, "reference_elevation")

    z = np.asarray(elevation, dtype=float)

    shape = (ca.size,) + (1,) * z.ndim

    profiles = rouse_concentration(
        z,
        h,
        a,
        ca.reshape(shape),
        p.reshape(shape),
    )

    total = np.sum(profiles, axis=0)

    return format_output(total)
