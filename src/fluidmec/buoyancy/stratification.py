"""Boussinesq approximation and density stratification.

All dimensional quantities use SI units, except salinity,
which is expressed in g/kg. Elevation is positive upwards.

The linear equation of state assumes constant coefficients
and fixed pressure over the modelled range.
"""

import numpy as np

from fluidmec.core._validation import format_output

from .fundamentals import (
    _finite,
    _non_negative,
    _positive,
)


def thermal_density_anomaly(
    temperature,
    reference_temperature,
    reference_density,
    thermal_expansion,
):
    """Return thermal density anomaly in kg/m^3.

    Temperatures must use the same scale, either Celsius
    or kelvin. Thermal expansion is in inverse kelvin.
    Signed expansion coefficients are supported.
    """
    t = _finite(temperature, "temperature")
    t0 = _finite(
        reference_temperature, "reference_temperature"
    )
    rho0 = _positive(
        reference_density, "reference_density"
    )
    alpha = _finite(
        thermal_expansion, "thermal_expansion"
    )

    return format_output(
        -rho0 * alpha * (t - t0)
    )


def haline_density_anomaly(
    salinity,
    reference_salinity,
    reference_density,
    haline_contraction,
):
    """Return salinity-induced density anomaly in kg/m^3.

    Salinity is in g/kg. Haline contraction is expressed
    in reciprocal salinity units.
    """
    s = _non_negative(salinity, "salinity")
    s0 = _non_negative(
        reference_salinity, "reference_salinity"
    )
    rho0 = _positive(
        reference_density, "reference_density"
    )
    beta = _non_negative(
        haline_contraction, "haline_contraction"
    )

    return format_output(
        rho0 * beta * (s - s0)
    )


def linear_equation_of_state(
    temperature,
    salinity,
    reference_temperature,
    reference_salinity,
    reference_density,
    thermal_expansion,
    haline_contraction,
):
    """Return linearized fluid density in kg/m^3.

    Uses constant thermal and haline coefficients at fixed
    pressure. This is not a nonlinear seawater equation
    of state or a TEOS-10 implementation.

    Non-positive or non-finite predicted densities are
    rejected.
    """
    rho0 = _positive(
        reference_density, "reference_density"
    )

    thermal = thermal_density_anomaly(
        temperature,
        reference_temperature,
        rho0,
        thermal_expansion,
    )

    haline = haline_density_anomaly(
        salinity,
        reference_salinity,
        rho0,
        haline_contraction,
    )

    density = rho0 + thermal + haline

    return format_output(
        _positive(density, "predicted_density")
    )


def thermal_buoyancy(
    temperature,
    reference_temperature,
    thermal_expansion,
    gravity=9.81,
):
    """Return signed thermal buoyancy in m/s^2.

    Positive values represent upward buoyancy.
    """
    t = _finite(temperature, "temperature")
    t0 = _finite(
        reference_temperature, "reference_temperature"
    )
    alpha = _finite(
        thermal_expansion, "thermal_expansion"
    )
    g = _non_negative(gravity, "gravity")

    return format_output(
        g * alpha * (t - t0)
    )


def haline_buoyancy(
    salinity,
    reference_salinity,
    haline_contraction,
    gravity=9.81,
):
    """Return signed salinity-induced buoyancy in m/s^2."""
    s = _non_negative(salinity, "salinity")
    s0 = _non_negative(
        reference_salinity, "reference_salinity"
    )
    beta = _non_negative(
        haline_contraction, "haline_contraction"
    )
    g = _non_negative(gravity, "gravity")

    return format_output(
        -g * beta * (s - s0)
    )


def boussinesq_parameter(density, reference_density):
    """Return absolute relative density perturbation.

    The dimensionless result measures density variation
    relative to a positive reference density.
    """
    rho = _positive(density, "density")
    rho0 = _positive(
        reference_density, "reference_density"
    )

    return format_output(
        np.abs(rho - rho0) / rho0
    )


def boussinesq_validity(
    density,
    reference_density,
    tolerance=0.05,
):
    """Screen density perturbations against a tolerance.

    Returns bool or boolean ndarray. The default tolerance
    of 0.05 is illustrative, not a universal validity limit.

    Tolerance must lie in [0, 1).
    """
    tol = _non_negative(tolerance, "tolerance")

    if np.any(tol >= 1):
        raise ValueError(
            "tolerance must be smaller than one."
        )

    parameter = boussinesq_parameter(
        density, reference_density
    )

    result = np.asarray(parameter) <= tol

    return bool(result) if result.ndim == 0 else result


def linear_density_profile(
    elevation,
    reference_density,
    density_gradient_value,
    reference_elevation=0.0,
):
    """Return linear density profile in kg/m^3.

    Elevation is positive upwards and measured in metres.
    Density gradient is signed and expressed in kg/m^4.
    """
    z = _finite(elevation, "elevation")
    z0 = _finite(
        reference_elevation, "reference_elevation"
    )
    rho0 = _positive(
        reference_density, "reference_density"
    )
    gradient = _finite(
        density_gradient_value, "density_gradient"
    )

    density = rho0 + gradient * (z - z0)

    return format_output(
        _positive(density, "predicted_density")
    )


def _validate_profile(elevation, density):
    """Validate an ascending one-dimensional density profile."""
    z = _finite(elevation, "elevation")
    rho = _positive(density, "density")

    if z.ndim != 1 or rho.ndim != 1:
        raise ValueError(
            "elevation and density must be one-dimensional."
        )

    if z.size != rho.size or z.size < 2:
        raise ValueError(
            "Profiles require at least two matching points."
        )

    if np.any(np.diff(z) <= 0):
        raise ValueError(
            "elevation must be strictly increasing."
        )

    return z, rho


def density_gradient(elevation, density):
    """Return vertical density gradient in kg/m^4.

    Elevations must be strictly increasing. Nonuniform
    grids are supported. Three or more points use
    second-order boundary approximations.
    """
    z, rho = _validate_profile(elevation, density)

    edge_order = 2 if z.size >= 3 else 1

    return np.gradient(
        rho,
        z,
        edge_order=edge_order,
    )


def stratification_status(
    density_gradient_value,
    tolerance=1e-10,
):
    """Classify local density stratification.

    Negative gradient: stable.
    Positive gradient: unstable.
    Gradient within tolerance: neutral.

    Gradient and tolerance are in kg/m^4.
    Returns a string or ndarray of strings.
    """
    gradient = _finite(
        density_gradient_value, "density_gradient"
    )
    tol = _non_negative(tolerance, "tolerance")

    result = np.select(
        [
            gradient < -tol,
            gradient > tol,
        ],
        [
            "stable",
            "unstable",
        ],
        default="neutral",
    )

    return str(result.item()) if result.ndim == 0 else result


def buoyancy_gradient(
    density_gradient_value,
    reference_density,
    gravity=9.81,
):
    """Return vertical buoyancy gradient in s^-2.

    Assumes constant reference density and gravity.
    """
    gradient = _finite(
        density_gradient_value, "density_gradient"
    )
    rho0 = _positive(
        reference_density, "reference_density"
    )
    g = _non_negative(gravity, "gravity")

    return format_output(
        -g * gradient / rho0
    )


def stratified_hydrostatic_pressure(
    elevation,
    density,
    surface_pressure=0.0,
    gravity=9.81,
):
    """Return hydrostatic pressure profile in pascals.

    Elevations must increase from bottom to top. The last
    elevation is the pressure reference surface.

    Density is integrated using cumulative trapezoidal
    quadrature. The output follows the input elevation
    order. Gravity and surface pressure must be scalars.

    Zero surface pressure returns gauge pressure.
    """
    z, rho = _validate_profile(elevation, density)

    p0 = _finite(
        surface_pressure, "surface_pressure"
    )
    g = _non_negative(gravity, "gravity")

    if p0.ndim != 0 or g.ndim != 0:
        raise ValueError(
            "surface_pressure and gravity must be scalars."
        )

    dz = np.diff(z)

    layer_density = (
        0.5 * rho[:-1] + 0.5 * rho[1:]
    )

    layer_pressure = g * layer_density * dz

    pressure = np.empty_like(rho, dtype=float)

    pressure[-1] = p0

    pressure[:-1] = (
        p0 + np.cumsum(layer_pressure[::-1])[::-1]
    )

    return pressure
