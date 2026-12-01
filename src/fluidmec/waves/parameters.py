"""Fundamental parameters for regular surface gravity waves.

All dimensional inputs and outputs use SI units.

This module provides geometric and kinematic relationships.
It does not solve the wave dispersion relation or enforce
the physical consistency of independently supplied parameters.

The amplitude-height relationship assumes sinusoidal waves.
Depth classifications use conventional engineering thresholds.

References
----------
Dean, R. G. and Dalrymple, R. A. (1991).
Water Wave Mechanics for Engineers and Scientists.
World Scientific.
"""

import numpy as np
from numpy.typing import ArrayLike

from fluidmec.core._validation import (
    format_output,
    validate_non_negative,
    validate_positive,
)


def wave_amplitude(
    wave_height: ArrayLike,
) -> float | np.ndarray:
    """Calculate the amplitude of a sinusoidal wave.

    Parameters
    ----------
    wave_height : array_like
        Crest-to-trough wave height H, in metres.
        Must be non-negative.

    Returns
    -------
    float or numpy.ndarray
        Wave amplitude a, in metres.

    Notes
    -----
    Equation: a = H / 2.

    Assumes a symmetric sinusoidal wave about the mean
    water level.

    Examples
    --------
    >>> wave_amplitude(2.0)
    1.0
    """
    height = validate_non_negative(wave_height, "Wave height")

    return format_output(height / 2.0)


def wave_height(
    amplitude: ArrayLike,
) -> float | np.ndarray:
    """Calculate the height of a sinusoidal wave.

    Parameters
    ----------
    amplitude : array_like
        Wave amplitude a, in metres.
        Must be non-negative.

    Returns
    -------
    float or numpy.ndarray
        Crest-to-trough wave height H, in metres.

    Notes
    -----
    Equation: H = 2a.

    Assumes symmetric sinusoidal wave geometry.

    Examples
    --------
    >>> wave_height(1.5)
    3.0
    """
    amplitude = validate_non_negative(amplitude, "Amplitude")

    return format_output(2.0 * amplitude)


def wave_frequency(
    period: ArrayLike,
) -> float | np.ndarray:
    """Calculate wave frequency from the wave period.

    Parameters
    ----------
    period : array_like
        Wave period T, in seconds.
        Must be strictly positive.

    Returns
    -------
    float or numpy.ndarray
        Wave frequency f, in hertz.

    Notes
    -----
    Equation: f = 1 / T.

    Examples
    --------
    >>> wave_frequency(8.0)
    0.125
    """
    period = validate_positive(period, "Wave period")

    return format_output(1.0 / period)


def wave_period(
    frequency: ArrayLike,
) -> float | np.ndarray:
    """Calculate wave period from wave frequency.

    Parameters
    ----------
    frequency : array_like
        Wave frequency f, in hertz.
        Must be strictly positive.

    Returns
    -------
    float or numpy.ndarray
        Wave period T, in seconds.

    Notes
    -----
    Equation: T = 1 / f.

    Examples
    --------
    >>> wave_period(0.125)
    8.0
    """
    frequency = validate_positive(frequency, "Frequency")

    return format_output(1.0 / frequency)


def angular_frequency(
    period: ArrayLike,
) -> float | np.ndarray:
    """Calculate angular wave frequency.

    Parameters
    ----------
    period : array_like
        Wave period T, in seconds.
        Must be strictly positive.

    Returns
    -------
    float or numpy.ndarray
        Angular frequency omega, in radians per second.

    Notes
    -----
    Equation: omega = 2 * pi / T.

    Angular frequency measures the temporal rate of change
    of wave phase.
    """
    period = validate_positive(period, "Wave period")

    return format_output(2.0 * np.pi / period)


def wave_number(
    wavelength: ArrayLike,
) -> float | np.ndarray:
    """Calculate the magnitude of the wave number.

    Parameters
    ----------
    wavelength : array_like
        Wavelength lambda, in metres.
        Must be strictly positive.

    Returns
    -------
    float or numpy.ndarray
        Wave number k, in radians per metre.

    Notes
    -----
    Equation: k = 2 * pi / lambda.

    This function returns a positive scalar wave-number
    magnitude, not a directional wave vector.
    """
    wavelength = validate_positive(wavelength, "Wavelength")

    return format_output(2.0 * np.pi / wavelength)


def wavelength(
    wave_number: ArrayLike,
) -> float | np.ndarray:
    """Calculate wavelength from the wave-number magnitude.

    Parameters
    ----------
    wave_number : array_like
        Wave number k, in radians per metre.
        Must be strictly positive.

    Returns
    -------
    float or numpy.ndarray
        Wavelength lambda, in metres.

    Notes
    -----
    Equation: lambda = 2 * pi / k.
    """
    wave_number = validate_positive(wave_number, "Wave number")

    return format_output(2.0 * np.pi / wave_number)


def wave_steepness(
    wave_height: ArrayLike,
    wavelength: ArrayLike,
) -> float | np.ndarray:
    """Calculate the geometric wave steepness H / lambda.

    Parameters
    ----------
    wave_height : array_like
        Wave height H, in metres.
        Must be non-negative.
    wavelength : array_like
        Wavelength lambda, in metres.
        Must be strictly positive.

    Returns
    -------
    float or numpy.ndarray
        Dimensionless wave steepness.

    Notes
    -----
    Equation: S = H / lambda.

    This function does not determine whether a wave is
    breaking or whether linear wave theory is applicable.
    """
    height = validate_non_negative(wave_height, "Wave height")
    length = validate_positive(wavelength, "Wavelength")

    return format_output(height / length)


def dimensionless_amplitude(
    amplitude: ArrayLike,
    wave_number: ArrayLike,
) -> float | np.ndarray:
    """Calculate the dimensionless wave amplitude ka.

    Parameters
    ----------
    amplitude : array_like
        Wave amplitude a, in metres.
        Must be non-negative.
    wave_number : array_like
        Wave-number magnitude k, in radians per metre.
        Must be strictly positive.

    Returns
    -------
    float or numpy.ndarray
        Dimensionless amplitude ka.

    Notes
    -----
    Equation: ka = k * a.

    For a sinusoidal wave, ka = pi * H / lambda.

    Small ka is an important linear-wave-theory criterion,
    but it is not sufficient on its own in shallow water.
    """
    amplitude = validate_non_negative(amplitude, "Amplitude")
    number = validate_positive(wave_number, "Wave number")

    return format_output(number * amplitude)


def relative_water_depth(
    depth: ArrayLike,
    wavelength: ArrayLike,
) -> float | np.ndarray:
    """Calculate water depth relative to wavelength.

    Parameters
    ----------
    depth : array_like
        Still-water depth h, in metres.
        Must be strictly positive.
    wavelength : array_like
        Wavelength lambda, in metres.
        Must be strictly positive.

    Returns
    -------
    float or numpy.ndarray
        Dimensionless relative depth h / lambda.

    Notes
    -----
    Equation: R = h / lambda.

    Dry-bed conditions are outside the intended domain.
    """
    depth = validate_positive(depth, "Water depth")
    length = validate_positive(wavelength, "Wavelength")

    return format_output(depth / length)


def dimensionless_depth(
    depth: ArrayLike,
    wave_number: ArrayLike,
) -> float | np.ndarray:
    """Calculate the dimensionless water depth kh.

    Parameters
    ----------
    depth : array_like
        Still-water depth h, in metres.
        Must be strictly positive.
    wave_number : array_like
        Wave-number magnitude k, in radians per metre.
        Must be strictly positive.

    Returns
    -------
    float or numpy.ndarray
        Dimensionless water depth kh.

    Notes
    -----
    Equation: kh = k * h.

    This parameter appears in the linear wave dispersion
    relation and finite-depth wave kinematics.
    """
    depth = validate_positive(depth, "Water depth")
    number = validate_positive(wave_number, "Wave number")

    return format_output(number * depth)


def phase_velocity(
    wavelength: ArrayLike,
    period: ArrayLike,
) -> float | np.ndarray:
    """Calculate wave phase-speed magnitude.

    Parameters
    ----------
    wavelength : array_like
        Wavelength lambda, in metres.
        Must be strictly positive.
    period : array_like
        Wave period T, in seconds.
        Must be strictly positive.

    Returns
    -------
    float or numpy.ndarray
        Phase-speed magnitude c, in metres per second.

    Notes
    -----
    Equation: c = lambda / T = omega / k.

    Phase speed is not fluid particle velocity or group
    velocity. Wavelength and period must describe the
    same wave for a physically meaningful result.

    Dispersion consistency is not enforced here.
    """
    length = validate_positive(wavelength, "Wavelength")
    period = validate_positive(period, "Wave period")

    return format_output(length / period)


def wave_regime(
    depth: ArrayLike,
    wavelength: ArrayLike,
) -> str | np.ndarray:
    """Classify waves according to relative water depth.

    Parameters
    ----------
    depth : array_like
        Still-water depth h, in metres.
        Must be strictly positive.
    wavelength : array_like
        Wavelength lambda, in metres.
        Must be strictly positive.

    Returns
    -------
    str or numpy.ndarray
        One of 'shallow', 'intermediate', or 'deep'.

    Notes
    -----
    Conventional classification:

    - Shallow: h / lambda <= 0.05.
    - Intermediate: 0.05 < h / lambda < 0.5.
    - Deep: h / lambda >= 0.5.

    These thresholds are engineering conventions, not
    discontinuous changes in physical behaviour.

    Examples
    --------
    >>> wave_regime(2.0, 100.0)
    'shallow'
    >>> wave_regime(20.0, 100.0)
    'intermediate'
    >>> wave_regime(100.0, 100.0)
    'deep'
    """
    ratio = np.asarray(
        relative_water_depth(depth, wavelength),
        dtype=float,
    )

    result = np.where(
        ratio <= 0.05,
        "shallow",
        np.where(ratio >= 0.5, "deep", "intermediate"),
    )

    if result.ndim == 0:
        return str(result.item())

    return result

