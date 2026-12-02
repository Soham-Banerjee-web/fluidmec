"""Pressure fields and pressure-based reconstruction of linear waves.

This module implements first-order wave-induced pressure using
the linearised unsteady Bernoulli equation and Airy wave theory.

Coordinate convention
---------------------
x : horizontal coordinate, positive in the propagation direction.
z : vertical coordinate, positive upwards from still water level.
h : positive water depth, with the seabed at z = -h.

Physical assumptions
--------------------
- Incompressible, inviscid and irrotational fluid.
- Small-amplitude, two-dimensional progressive gravity waves.
- Constant fluid density and water depth.
- Horizontal impermeable seabed.
- No background current or surface tension.
- First-order free-surface boundary conditions.
- No second-order Bernoulli velocity-head contribution.

All dimensional inputs and outputs use SI units.

Wave-induced dynamic pressure in this module means the pressure
perturbation -rho*d(phi)/dt, not the velocity head rho*U**2/2.

Pressure reconstruction assumes a known wave number and a
monochromatic linear wave. Broadband irregular-wave reconstruction
requires frequency-dependent spectral processing.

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
    ATMOSPHERIC_PRESSURE,
    ENGINEERING_GRAVITY,
    SEAWATER_DENSITY,
)

from .airy import cosh_depth_factor, wave_phase
from .dispersion import (
    dispersion_angular_frequency,
    solve_wave_number,
)

ScalarOrArray = float | np.ndarray

DEFAULT_MINIMUM_RESPONSE = 0.1


def _finite_output(
    value: ArrayLike,
    name: str,
) -> ScalarOrArray:
    """Return a finite scalar or array."""
    result = np.asarray(value, dtype=float)

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} exceeds the supported numerical range.")

    return format_output(result)


def _validate_sensor_elevation(
    z: ArrayLike,
) -> np.ndarray:
    """Validate a sensor coordinate at or below still water level."""
    z = as_float_array(z, "Vertical coordinate")

    if np.any(z > 0.0):
        raise ValueError("Vertical coordinate must be at or below still water level.")

    return z


def _specific_weight(
    density: ArrayLike,
    gravity: ArrayLike,
) -> np.ndarray:
    """Calculate positive fluid specific weight in N/m^3."""
    rho = validate_positive(density, "Fluid density")
    g = validate_positive(gravity, "Gravity")

    with np.errstate(over="ignore", under="ignore"):
        result = rho * g

    return validate_positive(result, "Specific weight")


def _validate_minimum_response(
    minimum_response: float,
) -> float:
    """Validate a scalar inverse-reconstruction threshold."""
    value = np.asarray(minimum_response, dtype=float)

    if value.ndim != 0 or not np.isfinite(value) or not 0.0 < float(value) <= 1.0:
        raise ValueError(
            "Minimum pressure response must be a finite scalar in the interval (0, 1]."
        )

    return float(value)


def pressure_response_factor(
    wave_number: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
) -> ScalarOrArray:
    """Calculate the linear wave pressure response factor.

    Parameters
    ----------
    wave_number : array_like
        Positive angular wave number k [rad/m].
    z : array_like
        Vertical evaluation coordinate [m].
        Must satisfy -depth <= z <= 0.
    depth : array_like
        Positive still-water depth h [m].

    Returns
    -------
    float or ndarray
        Dimensionless pressure response factor Kp.

    Notes
    -----
    Kp = cosh(k*(z+h))/cosh(k*h).

    Kp equals one at still water level and decreases
    towards the seabed.

    Stable exponential depth factors are reused from
    the Airy wave module to avoid hyperbolic overflow.
    Very small responses may underflow to zero.
    """
    return cosh_depth_factor(wave_number, z, depth)


def pressure_response_factor_from_period(
    period: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    method: str = "newton",
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> ScalarOrArray:
    """Calculate pressure response from wave period and depth.

    Parameters
    ----------
    period : array_like
        Positive wave period T [s].
    z : array_like
        Vertical coordinate [m], with -depth <= z <= 0.
    depth : array_like
        Positive water depth [m].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    method : {"newton", "bisection"}, optional
        Linear dispersion solver.
    tolerance : float, optional
        Relative dimensionless dispersion residual tolerance.
    max_iterations : int, optional
        Maximum dispersion solver iterations.

    Returns
    -------
    float or ndarray
        Dimensionless pressure response factor.

    Notes
    -----
    Wave number is obtained from the linear dispersion
    relation before calculating the pressure response.
    """
    k = solve_wave_number(
        period,
        depth,
        gravity,
        method=method,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )

    return pressure_response_factor(k, z, depth)


def wave_hydrostatic_pressure(
    z: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> ScalarOrArray:
    """Calculate the hydrostatic gauge pressure baseline.

    Parameters
    ----------
    z : array_like
        Vertical coordinate below still water level [m].
        Must be non-positive.
    density : array_like, optional
        Positive constant fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].

    Returns
    -------
    float or ndarray
        Hydrostatic gauge pressure [Pa].

    Notes
    -----
    p_h = -rho*g*z.

    Atmospheric pressure is excluded.

    This function uses the upward-positive wave coordinate
    convention. Water-column depth validation is performed
    by the wave pressure functions that accept water depth.
    """
    z = _validate_sensor_elevation(z)
    gamma = _specific_weight(density, gravity)

    with np.errstate(over="ignore", invalid="ignore"):
        result = -gamma * z

    return _finite_output(result, "Hydrostatic pressure")


def wave_pressure_amplitude(
    amplitude: ArrayLike,
    wave_number: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> ScalarOrArray:
    """Calculate the amplitude of wave-induced pressure.

    Parameters
    ----------
    amplitude : array_like
        Non-negative surface wave amplitude a [m].
    wave_number : array_like
        Positive angular wave number k [rad/m].
    z : array_like
        Vertical coordinate [m], with -depth <= z <= 0.
    depth : array_like
        Positive water depth [m].
    density : array_like, optional
        Positive constant fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].

    Returns
    -------
    float or ndarray
        Non-negative wave pressure amplitude Pa [Pa].

    Notes
    -----
    Pa = rho*g*a*Kp.

    The peak-to-peak pressure range of a regular
    monochromatic wave is twice this amplitude.
    """
    a = validate_non_negative(amplitude, "Wave amplitude")
    gamma = _specific_weight(density, gravity)

    kp = pressure_response_factor(wave_number, z, depth)

    with np.errstate(
        over="ignore",
        under="ignore",
        invalid="ignore",
    ):
        result = gamma * (a * kp)

    return _finite_output(result, "Wave pressure amplitude")


def wave_dynamic_pressure(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
) -> ScalarOrArray:
    """Calculate instantaneous wave-induced pressure perturbation.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude a [m].
    x : array_like
        Horizontal evaluation coordinate [m].
    z : array_like
        Vertical evaluation coordinate [m].
        Must satisfy -depth <= z <= 0.
    time : array_like
        Evaluation time [s].
    wave_number : array_like
        Positive angular wave number k [rad/m].
    depth : array_like
        Positive water depth [m].
    density : array_like, optional
        Positive constant fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    phase_offset : array_like, optional
        Initial wave phase offset [rad].

    Returns
    -------
    float or ndarray
        Signed wave-induced pressure perturbation [Pa].

    Notes
    -----
    p' = rho*g*a*Kp*cos(theta).

    theta = k*x - omega*t + phase_offset.

    Angular frequency is obtained from the linear
    dispersion relation.

    This is the first-order unsteady Bernoulli pressure,
    not the velocity-based dynamic pressure rho*U**2/2.
    """
    omega = validate_positive(
        dispersion_angular_frequency(wave_number, depth, gravity),
        "Angular frequency",
    )

    theta = wave_phase(x, time, wave_number, omega, phase_offset)

    pressure_amplitude = wave_pressure_amplitude(
        amplitude,
        wave_number,
        z,
        depth,
        density,
        gravity,
    )

    result = pressure_amplitude * np.cos(theta)

    return _finite_output(result, "Wave-induced pressure")


def wave_gauge_pressure(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    phase_offset: ArrayLike = 0.0,
) -> ScalarOrArray:
    """Calculate first-order total gauge pressure.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude [m].
    x, z : array_like
        Horizontal and vertical coordinates [m].
        The vertical coordinate must satisfy -depth <= z <= 0.
    time : array_like
        Evaluation time [s].
    wave_number : array_like
        Positive wave number [rad/m].
    depth : array_like
        Positive water depth [m].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    phase_offset : array_like, optional
        Initial wave phase offset [rad].

    Returns
    -------
    float or ndarray
        Hydrostatic plus wave-induced gauge pressure [Pa].

    Notes
    -----
    p_g = -rho*g*z + p'.

    The linearised field is not clipped at zero pressure.
    Evaluation near the moving free surface may fall
    outside the instantaneous physical water column.
    """
    hydrostatic = wave_hydrostatic_pressure(z, density, gravity)

    dynamic = wave_dynamic_pressure(
        amplitude,
        x,
        z,
        time,
        wave_number,
        depth,
        density,
        gravity,
        phase_offset=phase_offset,
    )

    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(hydrostatic) + dynamic

    return _finite_output(result, "Wave gauge pressure")


def wave_absolute_pressure(
    amplitude: ArrayLike,
    x: ArrayLike,
    z: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    depth: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    atmospheric_pressure: ArrayLike = ATMOSPHERIC_PRESSURE,
    phase_offset: ArrayLike = 0.0,
) -> ScalarOrArray:
    """Calculate first-order absolute pressure beneath a wave.

    Parameters
    ----------
    amplitude : array_like
        Non-negative wave amplitude [m].
    x, z : array_like
        Horizontal and vertical coordinates [m].
        The vertical coordinate must satisfy -depth <= z <= 0.
    time : array_like
        Evaluation time [s].
    wave_number : array_like
        Positive wave number [rad/m].
    depth : array_like
        Positive water depth [m].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    atmospheric_pressure : array_like, optional
        Non-negative atmospheric pressure reference [Pa].
    phase_offset : array_like, optional
        Initial wave phase offset [rad].

    Returns
    -------
    float or ndarray
        Absolute pressure predicted by linear theory [Pa].

    Notes
    -----
    p_abs = p_atm + p_h + p'.

    No cavitation model or nonlinear free-surface
    correction is included. The caller is responsible
    for assessing physical applicability.
    """
    atmospheric = validate_non_negative(
        atmospheric_pressure,
        "Atmospheric pressure",
    )

    gauge = wave_gauge_pressure(
        amplitude,
        x,
        z,
        time,
        wave_number,
        depth,
        density,
        gravity,
        phase_offset=phase_offset,
    )

    with np.errstate(over="ignore", invalid="ignore"):
        result = atmospheric + gauge

    return _finite_output(result, "Wave absolute pressure")


def pressure_correction_factor(
    wave_number: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
    *,
    minimum_response: float = DEFAULT_MINIMUM_RESPONSE,
) -> ScalarOrArray:
    """Calculate the inverse pressure response factor.

    Parameters
    ----------
    wave_number : array_like
        Positive wave number [rad/m].
    z : array_like
        Sensor elevation [m], with -depth <= z <= 0.
    depth : array_like
        Positive water depth [m].
    minimum_response : float, optional
        Minimum accepted dimensionless pressure response.
        Must satisfy 0 < minimum_response <= 1.
        Default is 0.1, corresponding to a maximum
        correction gain of 10.

    Returns
    -------
    float or ndarray
        Dimensionless pressure correction gain 1/Kp.

    Raises
    ------
    ValueError
        If any pressure response is below the specified
        minimum or if the result is nonfinite.

    Notes
    -----
    Small responses amplify measurement noise.
    The threshold is a configurable software safeguard,
    not a universal engineering design criterion.
    Responses are rejected rather than clipped.
    """
    threshold = _validate_minimum_response(minimum_response)

    kp = np.asarray(
        pressure_response_factor(wave_number, z, depth),
        dtype=float,
    )

    if np.any(kp < threshold):
        raise ValueError(
            "Pressure response is below the minimum "
            "accepted threshold. Reconstruction would "
            "excessively amplify measurement noise."
        )

    with np.errstate(over="ignore", divide="ignore"):
        result = 1.0 / kp

    return _finite_output(result, "Pressure correction factor")


def surface_elevation_from_pressure(
    pressure_perturbation: ArrayLike,
    wave_number: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    minimum_response: float = DEFAULT_MINIMUM_RESPONSE,
) -> ScalarOrArray:
    """Reconstruct surface elevation from wave pressure.

    Parameters
    ----------
    pressure_perturbation : array_like
        Signed wave-induced pressure perturbation [Pa].
        Hydrostatic and atmospheric components must
        already have been removed.
    wave_number : array_like
        Positive wave number [rad/m].
    z : array_like
        Sensor elevation [m], with -depth <= z <= 0.
    depth : array_like
        Positive water depth [m].
    density : array_like, optional
        Positive constant fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    minimum_response : float, optional
        Minimum accepted pressure response factor.

    Returns
    -------
    float or ndarray
        Reconstructed signed surface elevation [m].

    Notes
    -----
    eta = p'/(rho*g*Kp).

    This monochromatic reconstruction assumes known
    wave number and constant sensor elevation.
    """
    pressure = as_float_array(
        pressure_perturbation,
        "Wave pressure perturbation",
    )

    gamma = _specific_weight(density, gravity)

    correction = pressure_correction_factor(
        wave_number,
        z,
        depth,
        minimum_response=minimum_response,
    )

    with np.errstate(
        over="ignore",
        under="ignore",
        invalid="ignore",
        divide="ignore",
    ):
        result = (pressure / gamma) * correction

    return _finite_output(result, "Reconstructed surface elevation")


def wave_height_from_pressure_amplitude(
    pressure_amplitude: ArrayLike,
    wave_number: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    minimum_response: float = DEFAULT_MINIMUM_RESPONSE,
) -> ScalarOrArray:
    """Reconstruct regular wave height from pressure amplitude.

    Parameters
    ----------
    pressure_amplitude : array_like
        Non-negative amplitude of wave pressure [Pa].
        This is half the peak-to-peak pressure range.
    wave_number : array_like
        Positive wave number [rad/m].
    z : array_like
        Sensor elevation [m], with -depth <= z <= 0.
    depth : array_like
        Positive water depth [m].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    minimum_response : float, optional
        Minimum accepted pressure response factor.

    Returns
    -------
    float or ndarray
        Reconstructed regular wave height H [m].

    Notes
    -----
    H = 2*Pa/(rho*g*Kp).

    This function does not estimate significant wave
    height from an irregular-wave pressure spectrum.
    """
    pressure = validate_non_negative(
        pressure_amplitude,
        "Wave pressure amplitude",
    )

    amplitude = surface_elevation_from_pressure(
        pressure,
        wave_number,
        z,
        depth,
        density,
        gravity,
        minimum_response=minimum_response,
    )

    with np.errstate(over="ignore", invalid="ignore"):
        result = 2.0 * np.asarray(amplitude)

    return _finite_output(result, "Reconstructed wave height")


def wave_height_from_pressure_range(
    pressure_range: ArrayLike,
    wave_number: ArrayLike,
    z: ArrayLike,
    depth: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    minimum_response: float = DEFAULT_MINIMUM_RESPONSE,
) -> ScalarOrArray:
    """Reconstruct wave height from peak-to-peak pressure.

    Parameters
    ----------
    pressure_range : array_like
        Non-negative peak-to-peak pressure range [Pa].
    wave_number : array_like
        Positive wave number [rad/m].
    z : array_like
        Sensor elevation [m], with -depth <= z <= 0.
    depth : array_like
        Positive water depth [m].
    density : array_like, optional
        Positive fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    minimum_response : float, optional
        Minimum accepted pressure response factor.

    Returns
    -------
    float or ndarray
        Reconstructed regular wave height [m].

    Notes
    -----
    H = pressure_range/(rho*g*Kp).

    The pressure range must represent the wave-induced
    peak-to-peak variation of a regular wave.
    """
    pressure = validate_non_negative(
        pressure_range,
        "Peak-to-peak pressure range",
    )

    return surface_elevation_from_pressure(
        pressure,
        wave_number,
        z,
        depth,
        density,
        gravity,
        minimum_response=minimum_response,
    )


def extract_wave_pressure(
    measured_pressure: ArrayLike,
    z: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    atmospheric_pressure: ArrayLike = 0.0,
) -> ScalarOrArray:
    """Remove hydrostatic and atmospheric pressure baselines.

    Parameters
    ----------
    measured_pressure : array_like
        Finite measured gauge or absolute pressure [Pa].
    z : array_like
        Non-positive sensor elevation relative to SWL [m].
    density : array_like, optional
        Positive constant fluid density [kg/m^3].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    atmospheric_pressure : array_like, optional
        Atmospheric reference pressure [Pa].

        Use zero for a gauge-pressure sensor.
        Supply measured atmospheric pressure for an
        absolute-pressure sensor.

    Returns
    -------
    float or ndarray
        Signed pressure perturbation [Pa].

    Notes
    -----
    p' = p_measured - p_atm - p_h.

    This function assumes the sensor elevation and
    hydrostatic reference are known. Tidal changes,
    sensor drift and other low-frequency components
    are not automatically removed.
    """
    pressure = as_float_array(
        measured_pressure,
        "Measured pressure",
    )

    atmospheric = validate_non_negative(
        atmospheric_pressure,
        "Atmospheric pressure",
    )

    hydrostatic = wave_hydrostatic_pressure(z, density, gravity)

    with np.errstate(over="ignore", invalid="ignore"):
        result = pressure - atmospheric - hydrostatic

    return _finite_output(result, "Extracted wave pressure")
