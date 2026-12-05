"""Suspended sediment transport and turbulent diffusion.

All dimensional quantities use SI units.

Vertical coordinates and fluxes are positive upward.
Concentrations represent sediment solid volume fractions
unless explicitly identified as mass concentrations.
"""

import numpy as np

from fluidmec.core._validation import format_output
from fluidmec.sediment.properties import (
    _non_negative,
    _positive,
)


def _concentration(value):
    """Validate a volumetric sediment concentration."""
    concentration = _non_negative(value, "volumetric_concentration")

    if np.any(concentration > 1.0):
        raise ValueError("Volumetric concentration cannot exceed one.")

    return concentration


def _finite_array(value, name):
    """Validate a finite signed numerical quantity."""
    array = np.asarray(value, dtype=float)

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")

    return array


def volumetric_sediment_concentration(
    mass_concentration,
    particle_density,
):
    """Convert mass concentration in kg/m3 to volume fraction."""
    cm = _non_negative(mass_concentration, "mass_concentration")

    rho_p = _positive(particle_density, "particle_density")

    return format_output(_concentration(cm / rho_p))


def mass_sediment_concentration(
    volumetric_concentration,
    particle_density,
):
    """Calculate sediment mass per mixture volume in kg/m3."""
    cv = _concentration(volumetric_concentration)

    rho_p = _positive(particle_density, "particle_density")

    return format_output(rho_p * cv)


def sediment_mixture_density(
    volumetric_concentration,
    particle_density,
    fluid_density,
):
    """Calculate mixture density in kg/m3."""
    cv = _concentration(volumetric_concentration)

    rho_p = _positive(particle_density, "particle_density")

    rho = _positive(fluid_density, "fluid_density")

    return format_output(rho * (1.0 - cv) + rho_p * cv)


def rouse_number(
    settling_velocity,
    shear_velocity,
    beta=1.0,
    von_karman=0.4,
):
    """Calculate the settling-to-turbulent-mixing ratio."""
    ws = _non_negative(settling_velocity, "settling_velocity")

    u_star = _positive(shear_velocity, "shear_velocity")

    b = _positive(beta, "beta")

    kappa = _positive(von_karman, "von_karman")

    return format_output(ws / (b * kappa * u_star))


def sediment_suspension_regime(rouse):
    """Return an approximate Rouse-number classification.

    The classification is descriptive and does not
    independently predict sediment entrainment.
    """
    p = _non_negative(rouse, "rouse_number")

    result = np.select(
        [
            p <= 0.8,
            p <= 1.2,
            p <= 2.5,
        ],
        [
            "strong_suspension",
            "suspension_dominated",
            "mixed_transport",
        ],
        default="bedload_dominated",
    )

    if result.ndim == 0:
        return str(result.item())

    return result


def turbulent_momentum_diffusivity(
    elevation,
    water_depth,
    shear_velocity,
    von_karman=0.4,
):
    """Calculate parabolic eddy viscosity in m2/s."""
    z = _non_negative(elevation, "elevation")

    h = _positive(water_depth, "water_depth")

    u_star = _non_negative(shear_velocity, "shear_velocity")

    kappa = _positive(von_karman, "von_karman")

    if np.any(z > h):
        raise ValueError("Elevation cannot exceed water depth.")

    return format_output(kappa * u_star * z * (1.0 - z / h))


def turbulent_sediment_diffusivity(
    elevation,
    water_depth,
    shear_velocity,
    beta=1.0,
    von_karman=0.4,
):
    """Calculate turbulent sediment diffusivity in m2/s."""
    b = _positive(beta, "beta")

    nu_t = turbulent_momentum_diffusivity(
        elevation,
        water_depth,
        shear_velocity,
        von_karman,
    )

    return format_output(b * nu_t)


def sediment_settling_flux(
    volumetric_concentration,
    settling_velocity,
):
    """Calculate signed downward solid-volume flux in m/s."""
    cv = _concentration(volumetric_concentration)

    ws = _non_negative(settling_velocity, "settling_velocity")

    return format_output(-ws * cv)


def sediment_diffusive_flux(
    concentration_gradient,
    sediment_diffusivity,
):
    """Calculate signed turbulent sediment flux in m/s."""
    gradient = _finite_array(
        concentration_gradient,
        "concentration_gradient",
    )

    epsilon = _non_negative(
        sediment_diffusivity,
        "sediment_diffusivity",
    )

    return format_output(-epsilon * gradient)


def equilibrium_concentration_gradient(
    volumetric_concentration,
    settling_velocity,
    sediment_diffusivity,
):
    """Calculate the zero-net-flux concentration gradient.

    Diffusivity must be strictly positive.
    The result has units of inverse metres.
    """
    cv = _concentration(volumetric_concentration)

    ws = _non_negative(settling_velocity, "settling_velocity")

    epsilon = _positive(
        sediment_diffusivity,
        "sediment_diffusivity",
    )

    return format_output(-ws * cv / epsilon)


def suspended_sediment_discharge(
    elevation,
    velocity,
    volumetric_concentration,
):
    """Integrate signed suspended transport per unit width.

    Parameters
    ----------
    elevation : array_like
        Strictly increasing one-dimensional elevations in m.
    velocity : array_like
        Signed horizontal velocity in m/s.
        Scalar or broadcast-compatible profile.
    volumetric_concentration : array_like
        Sediment solid-volume fraction.
        Scalar or broadcast-compatible profile.

    Returns
    -------
    float or ndarray
        Solid-volume transport per unit width in m2/s.

    Notes
    -----
    Integration is over the supplied elevation interval.
    No extrapolation to the bed or free surface is applied.
    For multidimensional profiles, the final axis is vertical.
    """
    z = _non_negative(elevation, "elevation")

    if z.ndim != 1 or z.size < 2:
        raise ValueError("Elevation must be a 1D array with at least two points.")

    if np.any(np.diff(z) <= 0):
        raise ValueError("Elevations must be strictly increasing.")

    u = _finite_array(velocity, "velocity")

    cv = _concentration(volumetric_concentration)

    u, cv, _ = np.broadcast_arrays(u, cv, z)

    if u.shape[-1] != z.size:
        raise ValueError("The final profile axis must match elevation.")

    flux = u * cv

    # Explicit trapezoidal integration supports
    # nonuniform grids and NumPy 1.24 onwards.
    result = np.sum(
        0.5 * (flux[..., 1:] + flux[..., :-1]) * np.diff(z),
        axis=-1,
    )

    return format_output(result)


def total_sediment_transport_rate(
    bedload_rate,
    suspended_rate,
):
    """Combine signed solid-volume transport rates in m2/s."""
    qb = _finite_array(bedload_rate, "bedload_rate")

    qs = _finite_array(suspended_rate, "suspended_rate")

    return format_output(qb + qs)
