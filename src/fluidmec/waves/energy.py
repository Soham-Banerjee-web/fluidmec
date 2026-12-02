"""Energy density and energy transport of linear gravity waves.

All dimensional quantities use SI units.

Physical assumptions
--------------------
- Linear, small-amplitude surface gravity waves.
- Incompressible, inviscid and irrotational fluid.
- Constant fluid density and local water depth.
- No background current or surface tension.
- Progressive waves without reflection or dissipation.

Regular-wave functions use crest-to-trough wave height H.
Irregular-wave functions use spectral significant wave
height Hm0 and, where applicable, spectral energy period Te.

Energy density is expressed in J/m^2 of horizontal area.
Energy flux is expressed in W/m of wave crest width.

References
----------
Dean, R. G. and Dalrymple, R. A. (1991).
Water Wave Mechanics for Engineers and Scientists.
World Scientific.
"""

import numpy as np
from numpy.typing import ArrayLike

from fluidmec.core._validation import (
    as_float_array,
    format_output,
    validate_non_negative,
    validate_positive,
)
from fluidmec.core.constants import (
    ENGINEERING_GRAVITY,
    SEAWATER_DENSITY,
)

from .velocity import (
    deep_water_group_velocity,
    group_velocity,
    group_velocity_from_period,
    shallow_water_group_velocity,
)

ScalarOrArray = float | np.ndarray


def _finite_output(
    value: ArrayLike,
    name: str,
) -> ScalarOrArray:
    """Return finite scalar or array results."""
    result = np.asarray(value, dtype=float)

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} exceeds the supported numerical range.")

    return format_output(result)


def _energy_density(
    wave_height: ArrayLike,
    density: ArrayLike,
    gravity: ArrayLike,
    coefficient: float,
) -> ScalarOrArray:
    """Calculate validated quadratic wave energy density."""
    height = validate_non_negative(wave_height, "Wave height")

    rho = validate_positive(density, "Fluid density")
    g = validate_positive(gravity, "Gravity")

    # Square-root scaling avoids premature overflow
    # from directly calculating height**2.
    with np.errstate(
        over="ignore",
        under="ignore",
        invalid="ignore",
    ):
        scaled_height = np.sqrt(coefficient) * np.sqrt(rho) * np.sqrt(g) * height

        result = scaled_height * scaled_height

    return _finite_output(result, "Wave energy density")


def wave_potential_energy(
    wave_height: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> ScalarOrArray:
    """Calculate period-averaged regular-wave potential energy.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height H [m].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].

    Returns
    -------
    float or ndarray
        Mean gravitational potential energy per unit
        horizontal area [J/m^2].

    Notes
    -----
    Ep = rho*g*H**2/16.

    Energy is measured relative to still water and
    averaged over a complete wave period.
    """
    return _energy_density(wave_height, density, gravity, 1.0 / 16.0)


def wave_kinetic_energy(
    wave_height: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> ScalarOrArray:
    """Calculate period-averaged regular-wave kinetic energy.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height H [m].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].

    Returns
    -------
    float or ndarray
        Depth-integrated and period-averaged kinetic
        energy per horizontal area [J/m^2].

    Notes
    -----
    Ek = rho*g*H**2/16.

    Linear progressive gravity waves exhibit mean
    kinetic and potential energy equipartition.
    """
    return _energy_density(wave_height, density, gravity, 1.0 / 16.0)


def wave_energy_density(
    wave_height: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> ScalarOrArray:
    """Calculate total mean regular-wave energy density.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height H [m].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].

    Returns
    -------
    float or ndarray
        Total mean wave energy per horizontal area [J/m^2].

    Notes
    -----
    E = Ep + Ek = rho*g*H**2/8.

    The input is regular wave height, not significant
    wave height of an irregular sea state.
    """
    return _energy_density(wave_height, density, gravity, 1.0 / 8.0)


def wave_energy_per_wavelength(
    wave_height: ArrayLike,
    wavelength: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> ScalarOrArray:
    """Calculate regular-wave energy over one wavelength.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height [m].
    wavelength : array_like
        Positive wavelength L [m].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].

    Returns
    -------
    float or ndarray
        Energy contained in one wavelength per unit
        wave crest width [J/m].

    Notes
    -----
    Elambda = E*L.
    """
    length = validate_positive(wavelength, "Wavelength")

    energy = wave_energy_density(wave_height, density, gravity)

    with np.errstate(over="ignore", invalid="ignore"):
        result = energy * length

    return _finite_output(result, "Energy per wavelength")


def wave_energy_flux(
    energy_density: ArrayLike,
    group_speed: ArrayLike,
) -> ScalarOrArray:
    """Calculate mean wave energy flux magnitude.

    Parameters
    ----------
    energy_density : array_like
        Non-negative mean wave energy density [J/m^2].
    group_speed : array_like
        Non-negative wave group speed [m/s].

    Returns
    -------
    float or ndarray
        Wave power per unit crest width [W/m].

    Notes
    -----
    P = E*cg.

    This function returns a non-negative flux magnitude.
    Directional vector flux and current interactions
    are not included.
    """
    energy = validate_non_negative(energy_density, "Energy density")

    speed = validate_non_negative(group_speed, "Group speed")

    with np.errstate(over="ignore", invalid="ignore"):
        result = energy * speed

    return _finite_output(result, "Wave energy flux")


def wave_power_from_wave_number(
    wave_height: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> ScalarOrArray:
    """Calculate finite-depth regular-wave power.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height [m].
    wave_number : array_like
        Positive angular wave number [rad/m].
    depth : array_like
        Positive water depth [m].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].

    Returns
    -------
    float or ndarray
        Mean incident wave power per crest width [W/m].

    Notes
    -----
    P = rho*g*H**2*cg/8.

    Group velocity is evaluated using the finite-depth
    linear dispersion relation.
    """
    energy = wave_energy_density(wave_height, density, gravity)

    cg = group_velocity(wave_number, depth, gravity)

    return wave_energy_flux(energy, cg)


def wave_power_from_period(
    wave_height: ArrayLike,
    period: ArrayLike,
    depth: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    method: str = "newton",
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> ScalarOrArray:
    """Calculate finite-depth wave power from wave period.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height [m].
    period : array_like
        Positive regular wave period [s].
    depth : array_like
        Positive water depth [m].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    method : {"newton", "bisection"}, optional
        Dispersion solver method.
    tolerance : float, optional
        Relative dispersion residual tolerance.
    max_iterations : int, optional
        Maximum dispersion solver iterations.

    Returns
    -------
    float or ndarray
        Mean incident wave power per crest width [W/m].

    Notes
    -----
    The dispersion relation is solved before evaluating
    group velocity and energy flux.
    """
    energy = wave_energy_density(wave_height, density, gravity)

    cg = group_velocity_from_period(
        period,
        depth,
        gravity,
        method=method,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )

    return wave_energy_flux(energy, cg)


def deep_water_wave_power(
    wave_height: ArrayLike,
    period: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> ScalarOrArray:
    """Calculate deep-water regular-wave power.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height [m].
    period : array_like
        Positive regular wave period [s].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].

    Returns
    -------
    float or ndarray
        Mean incident wave power per crest width [W/m].

    Notes
    -----
    P = rho*g**2*H**2*T/(32*pi).

    The caller must establish that the deep-water
    approximation is appropriate.
    """
    energy = wave_energy_density(wave_height, density, gravity)

    cg = deep_water_group_velocity(period, gravity)

    return wave_energy_flux(energy, cg)


def shallow_water_wave_power(
    wave_height: ArrayLike,
    depth: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> ScalarOrArray:
    """Calculate shallow-water regular-wave power.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height [m].
    depth : array_like
        Positive water depth [m].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].

    Returns
    -------
    float or ndarray
        Mean incident wave power per crest width [W/m].

    Notes
    -----
    P = rho*g*H**2*sqrt(g*h)/8.

    Assumes kh is sufficiently small and the wave
    amplitude remains small relative to water depth.
    """
    energy = wave_energy_density(wave_height, density, gravity)

    cg = shallow_water_group_velocity(depth, gravity)

    return wave_energy_flux(energy, cg)


def irregular_wave_energy_density(
    significant_wave_height: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> ScalarOrArray:
    """Calculate mean energy density of a linear irregular sea.

    Parameters
    ----------
    significant_wave_height : array_like
        Non-negative spectral significant wave height
        Hm0 = 4*sqrt(m0) [m].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].

    Returns
    -------
    float or ndarray
        Total mean irregular-wave energy density [J/m^2].

    Notes
    -----
    E = rho*g*m0 = rho*g*Hm0**2/16.

    This differs from the regular-wave energy formula
    by a factor of two for the same numerical height.
    """
    return _energy_density(
        significant_wave_height,
        density,
        gravity,
        1.0 / 16.0,
    )


def deep_water_irregular_wave_power(
    significant_wave_height: ArrayLike,
    energy_period: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> ScalarOrArray:
    """Calculate deep-water irregular-wave energy flux.

    Parameters
    ----------
    significant_wave_height : array_like
        Non-negative spectral significant wave height
        Hm0 [m].
    energy_period : array_like
        Positive spectral energy period Te = m(-1)/m0 [s].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].

    Returns
    -------
    float or ndarray
        Mean wave energy flux per crest width [W/m].

    Notes
    -----
    P = rho*g**2*Hm0**2*Te/(64*pi).

    Energy period is not generally equal to peak period.
    Assumes deep-water dispersion and unidirectional waves.
    """
    energy = irregular_wave_energy_density(significant_wave_height, density, gravity)

    effective_speed = deep_water_group_velocity(energy_period, gravity)

    return wave_energy_flux(energy, effective_speed)


def wave_converter_power(
    incident_wave_power: ArrayLike,
    capture_width: ArrayLike,
    efficiency: ArrayLike = 1.0,
) -> ScalarOrArray:
    """Estimate converted power from incident wave flux.

    Parameters
    ----------
    incident_wave_power : array_like
        Non-negative incident wave power per unit crest
        width [W/m].
    capture_width : array_like
        Non-negative effective hydrodynamic capture
        width [m].
    efficiency : array_like, optional
        Downstream conversion efficiency [-], between
        zero and one inclusive.

    Returns
    -------
    float or ndarray
        Estimated converted power [W].

    Notes
    -----
    Pout = Pincident*capture_width*efficiency.

    Capture width is not necessarily equal to the
    geometric width of a wave energy converter.

    Efficiency must not duplicate losses already
    included in the effective capture width.

    This is a simplified energy accounting model,
    not a hydrodynamic device performance model.
    """
    power = validate_non_negative(incident_wave_power, "Incident wave power")

    width = validate_non_negative(capture_width, "Capture width")

    eta = as_float_array(efficiency, "Efficiency")

    if np.any(eta < 0.0) or np.any(eta > 1.0):
        raise ValueError("Efficiency must lie between zero and one.")

    with np.errstate(
        over="ignore",
        under="ignore",
        invalid="ignore",
    ):
        result = power * (width * eta)

    return _finite_output(result, "Converted wave power")
