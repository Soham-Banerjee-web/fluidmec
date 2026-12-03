"""Applicability screening for regular surface gravity waves.

All dimensional inputs use SI units.

Physical scope
--------------
- Regular progressive surface gravity waves.
- Positive local water depth and wavelength.
- No explicit background-current correction.
- Preliminary engineering screening rather than a
  nonlinear wave solution or breaking-wave prediction.

The Ursell number convention is H*L**2/h**3.

Miche's limiting steepness and the empirical breaker
index provide approximate breaking limits. Neither
criterion guarantees that a wave will remain unbroken.

Theory recommendations use configurable heuristic
thresholds and must not replace engineering judgement.

References
----------
Miche, R. (1944).
Mouvements ondulatoires de la mer en profondeur
constante ou decroissante.

Dean, R. G. and Dalrymple, R. A. (1991).
Water Wave Mechanics for Engineers and Scientists.
World Scientific.

US Army Corps of Engineers.
Coastal Engineering Manual, EM 1110-2-1100.
"""

import numpy as np
from numpy.typing import ArrayLike

from fluidmec.core._validation import (
    format_output,
    validate_non_negative,
    validate_positive,
)
from fluidmec.core.constants import ENGINEERING_GRAVITY

from .dispersion import solve_wave_number

ScalarOrArray = float | np.ndarray
TextOrArray = str | np.ndarray

MICHE_COEFFICIENT = 0.142
DEFAULT_BREAKER_INDEX = 0.78
DEFAULT_WARNING_RATIO = 0.8


def _finite_output(
    value: ArrayLike,
    name: str,
) -> ScalarOrArray:
    """Return a finite scalar or NumPy array."""
    result = np.asarray(value, dtype=float)

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} exceeds the supported numerical range.")

    return format_output(result)


def _positive_scalar(value: float, name: str) -> float:
    """Validate a positive scalar configuration value."""
    result = validate_positive(value, name)

    if result.ndim != 0:
        raise ValueError(f"{name} must be a scalar.")

    return float(result)


def _warning_threshold(value: float) -> float:
    """Validate a warning threshold strictly between zero and one."""
    result = _positive_scalar(value, "Warning ratio")

    if result >= 1.0:
        raise ValueError("Warning ratio must be less than one.")

    return result


def _text_output(value: ArrayLike) -> TextOrArray:
    """Return a scalar string or a NumPy string array."""
    result = np.asarray(value, dtype=str)

    if result.ndim == 0:
        return str(result.item())

    return result


def _safe_ratio(
    numerator: ArrayLike,
    denominator: ArrayLike,
    name: str,
) -> ScalarOrArray:
    """Calculate a ratio with a strictly positive denominator."""
    denominator = validate_positive(denominator, "Ratio denominator")

    with np.errstate(
        over="ignore",
        under="ignore",
        invalid="ignore",
    ):
        result = np.asarray(numerator) / denominator

    return _finite_output(result, name)


def _wave_inputs(
    wave_height: ArrayLike,
    wavelength: ArrayLike,
    depth: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and broadcast regular-wave geometry."""
    height = validate_non_negative(wave_height, "Wave height")
    length = validate_positive(wavelength, "Wavelength")
    water_depth = validate_positive(depth, "Water depth")

    return tuple(np.broadcast_arrays(height, length, water_depth))


def relative_wave_height(
    wave_height: ArrayLike,
    depth: ArrayLike,
) -> ScalarOrArray:
    """Calculate the regular-wave height-to-depth ratio.

    Parameters
    ----------
    wave_height : array_like
        Non-negative crest-to-trough wave height H [m].
    depth : array_like
        Positive local still-water depth h [m].

    Returns
    -------
    float or ndarray
        Dimensionless relative wave height H/h.

    Notes
    -----
    Large H/h indicates increasing finite-amplitude
    effects, especially in shallow water.

    This ratio alone does not determine wave breaking
    or the validity of a particular wave theory.
    """
    height = validate_non_negative(wave_height, "Wave height")

    return _safe_ratio(height, depth, "Relative wave height")


def ursell_number(
    wave_height: ArrayLike,
    wavelength: ArrayLike,
    depth: ArrayLike,
) -> ScalarOrArray:
    """Calculate the conventional Ursell number.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height H [m].
    wavelength : array_like
        Positive wavelength L [m].
    depth : array_like
        Positive still-water depth h [m].

    Returns
    -------
    float or ndarray
        Dimensionless Ursell number Ur = H*L**2/h**3.

    Notes
    -----
    The Ursell number measures the relative importance
    of nonlinear and dispersive effects in long waves.

    Different conventions may include numerical
    prefactors. This function uses H*L**2/h**3.

    Logarithmic evaluation reduces premature overflow
    from separately calculating L**2 and h**3.
    """
    height, length, water_depth = _wave_inputs(wave_height, wavelength, depth)

    positive = height > 0.0
    safe_height = np.where(positive, height, 1.0)

    with np.errstate(
        over="ignore",
        under="ignore",
        invalid="ignore",
    ):
        log_result = (
            np.log(safe_height) + 2.0 * np.log(length) - 3.0 * np.log(water_depth)
        )

        result = np.where(
            positive,
            np.exp(log_result),
            0.0,
        )

    return _finite_output(result, "Ursell number")


def miche_breaking_steepness(
    wavelength: ArrayLike,
    depth: ArrayLike,
    coefficient: float = MICHE_COEFFICIENT,
) -> ScalarOrArray:
    """Calculate Miche's approximate limiting steepness.

    Parameters
    ----------
    wavelength : array_like
        Positive wavelength L [m].
    depth : array_like
        Positive still-water depth h [m].
    coefficient : float, optional
        Positive Miche coefficient, default 0.142.

    Returns
    -------
    float or ndarray
        Limiting dimensionless wave steepness Hb/L.

    Notes
    -----
    Hb/L = coefficient*tanh(2*pi*h/L).

    The criterion approximates a limiting regular-wave
    steepness and is not a dynamic breaking model.
    """
    length = validate_positive(wavelength, "Wavelength")
    water_depth = validate_positive(depth, "Water depth")
    c = _positive_scalar(coefficient, "Miche coefficient")

    with np.errstate(
        over="ignore",
        under="ignore",
    ):
        kh = (water_depth / length) * (2.0 * np.pi)
        result = c * np.tanh(kh)

    return _finite_output(result, "Miche breaking steepness")


def miche_breaking_height(
    wavelength: ArrayLike,
    depth: ArrayLike,
    coefficient: float = MICHE_COEFFICIENT,
) -> ScalarOrArray:
    """Calculate Miche's approximate limiting wave height.

    Parameters
    ----------
    wavelength : array_like
        Positive wavelength L [m].
    depth : array_like
        Positive still-water depth h [m].
    coefficient : float, optional
        Positive Miche coefficient, default 0.142.

    Returns
    -------
    float or ndarray
        Approximate limiting regular-wave height [m].

    Notes
    -----
    Hb = coefficient*L*tanh(2*pi*h/L).

    For very small kh, the equivalent shallow-water
    asymptote Hb = 2*pi*coefficient*h is used.

    For large kh, tanh(kh) approaches one.
    """
    length = validate_positive(wavelength, "Wavelength")
    water_depth = validate_positive(depth, "Water depth")
    c = _positive_scalar(coefficient, "Miche coefficient")

    with np.errstate(
        over="ignore",
        under="ignore",
        invalid="ignore",
    ):
        kh = (water_depth / length) * (2.0 * np.pi)

        shallow = kh < 1e-6

        exact = (c * np.tanh(kh)) * length

        asymptotic = (c * (2.0 * np.pi)) * water_depth

        result = np.where(shallow, asymptotic, exact)

    return _finite_output(result, "Miche breaking height")


def depth_limited_breaking_height(
    depth: ArrayLike,
    breaker_index: float = DEFAULT_BREAKER_INDEX,
) -> ScalarOrArray:
    """Calculate an empirical depth-limited wave height.

    Parameters
    ----------
    depth : array_like
        Positive local still-water depth h [m].
    breaker_index : float, optional
        Positive empirical breaker index gamma [-].
        The default value is 0.78.

    Returns
    -------
    float or ndarray
        Empirical limiting wave height gamma*h [m].

    Notes
    -----
    The breaker index is not universal. Actual breaking
    depends on bathymetry, incident wave conditions,
    currents and wave transformation history.
    """
    water_depth = validate_positive(depth, "Water depth")
    gamma = _positive_scalar(breaker_index, "Breaker index")

    with np.errstate(over="ignore", under="ignore"):
        result = gamma * water_depth

    return _finite_output(result, "Depth-limited breaking height")


def combined_breaking_height(
    wavelength: ArrayLike,
    depth: ArrayLike,
    *,
    coefficient: float = MICHE_COEFFICIENT,
    breaker_index: float = DEFAULT_BREAKER_INDEX,
) -> ScalarOrArray:
    """Calculate the lower of two adopted breaking limits.

    Parameters
    ----------
    wavelength : array_like
        Positive wavelength L [m].
    depth : array_like
        Positive still-water depth h [m].
    coefficient : float, optional
        Positive Miche coefficient [-].
    breaker_index : float, optional
        Positive empirical breaker index [-].

    Returns
    -------
    float or ndarray
        Minimum of the Miche and depth-limited
        breaking heights [m].

    Notes
    -----
    This lower-envelope rule is a conservative
    screening convention relative to the two adopted
    criteria, not a guaranteed safe physical limit.
    """
    miche = miche_breaking_height(wavelength, depth, coefficient)

    depth_limit = depth_limited_breaking_height(depth, breaker_index)

    return format_output(np.minimum(miche, depth_limit))


def miche_breaking_utilisation(
    wave_height: ArrayLike,
    wavelength: ArrayLike,
    depth: ArrayLike,
    coefficient: float = MICHE_COEFFICIENT,
) -> ScalarOrArray:
    """Calculate utilisation of Miche's breaking limit.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height H [m].
    wavelength : array_like
        Positive wavelength L [m].
    depth : array_like
        Positive still-water depth h [m].
    coefficient : float, optional
        Positive Miche coefficient [-].

    Returns
    -------
    float or ndarray
        Dimensionless ratio H/H_Miche.

    Notes
    -----
    Values at or above one exceed or reach the
    adopted limiting-steepness criterion.
    """
    height = validate_non_negative(wave_height, "Wave height")

    limit = miche_breaking_height(wavelength, depth, coefficient)

    return _safe_ratio(height, limit, "Miche utilisation")


def depth_breaking_utilisation(
    wave_height: ArrayLike,
    depth: ArrayLike,
    breaker_index: float = DEFAULT_BREAKER_INDEX,
) -> ScalarOrArray:
    """Calculate utilisation of the empirical depth limit.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height H [m].
    depth : array_like
        Positive still-water depth h [m].
    breaker_index : float, optional
        Positive empirical breaker index [-].

    Returns
    -------
    float or ndarray
        Dimensionless ratio H/(gamma*h).

    Notes
    -----
    A value of one corresponds to the adopted
    empirical depth-limited wave height.
    """
    height = validate_non_negative(wave_height, "Wave height")

    limit = depth_limited_breaking_height(depth, breaker_index)

    return _safe_ratio(height, limit, "Depth breaking utilisation")


def breaking_utilisation(
    wave_height: ArrayLike,
    wavelength: ArrayLike,
    depth: ArrayLike,
    *,
    coefficient: float = MICHE_COEFFICIENT,
    breaker_index: float = DEFAULT_BREAKER_INDEX,
) -> ScalarOrArray:
    """Calculate utilisation of the combined breaking limit.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height H [m].
    wavelength : array_like
        Positive wavelength L [m].
    depth : array_like
        Positive still-water depth h [m].
    coefficient : float, optional
        Positive Miche coefficient [-].
    breaker_index : float, optional
        Positive empirical breaker index [-].

    Returns
    -------
    float or ndarray
        Ratio H/min(H_Miche, H_depth), dimensionless.

    Notes
    -----
    This is equivalent to the maximum utilisation
    of the two individual adopted criteria.
    """
    height = validate_non_negative(wave_height, "Wave height")

    limit = combined_breaking_height(
        wavelength,
        depth,
        coefficient=coefficient,
        breaker_index=breaker_index,
    )

    return _safe_ratio(height, limit, "Breaking utilisation")


def breaking_status(
    wave_height: ArrayLike,
    wavelength: ArrayLike,
    depth: ArrayLike,
    *,
    coefficient: float = MICHE_COEFFICIENT,
    breaker_index: float = DEFAULT_BREAKER_INDEX,
    warning_ratio: float = DEFAULT_WARNING_RATIO,
) -> TextOrArray:
    """Classify proximity to the adopted breaking limits.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height H [m].
    wavelength : array_like
        Positive wavelength L [m].
    depth : array_like
        Positive still-water depth h [m].
    coefficient : float, optional
        Positive Miche coefficient [-].
    breaker_index : float, optional
        Positive empirical breaker index [-].
    warning_ratio : float, optional
        Warning utilisation strictly between zero
        and one. Default 0.8.

    Returns
    -------
    str or ndarray
        One of:
        - "below_limit"
        - "approaching_limit"
        - "at_or_above_limit"

    Notes
    -----
    The labels describe the adopted screening
    criteria, not an observed physical breaking state.
    """
    warning = _warning_threshold(warning_ratio)

    utilisation = breaking_utilisation(
        wave_height,
        wavelength,
        depth,
        coefficient=coefficient,
        breaker_index=breaker_index,
    )

    result = np.select(
        [
            utilisation >= 1.0,
            utilisation >= warning,
        ],
        [
            "at_or_above_limit",
            "approaching_limit",
        ],
        default="below_limit",
    )

    return _text_output(result)


def recommend_wave_theory(
    wave_height: ArrayLike,
    wavelength: ArrayLike,
    depth: ArrayLike,
    *,
    coefficient: float = MICHE_COEFFICIENT,
    breaker_index: float = DEFAULT_BREAKER_INDEX,
    warning_ratio: float = DEFAULT_WARNING_RATIO,
    linear_ka_limit: float = 0.05,
    linear_height_ratio_limit: float = 0.1,
    linear_ursell_limit: float = 1.0,
    cnoidal_ursell_limit: float = 26.0,
    cnoidal_depth_limit: float = 0.1,
    steep_ka_limit: float = 0.3,
) -> TextOrArray:
    """Recommend candidate wave theories for screening.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height H [m].
    wavelength : array_like
        Positive wavelength L [m].
    depth : array_like
        Positive still-water depth h [m].
    coefficient : float, optional
        Positive Miche coefficient [-].
    breaker_index : float, optional
        Positive empirical breaker index [-].
    warning_ratio : float, optional
        Breaking utilisation warning threshold (0, 1).
    linear_ka_limit : float, optional
        Maximum dimensionless amplitude for the
        adopted linear-wave screening rule.
    linear_height_ratio_limit : float, optional
        Maximum H/h for the linear screening rule.
    linear_ursell_limit : float, optional
        Maximum Ursell number for the linear rule
        outside the deep-water regime.
    cnoidal_ursell_limit : float, optional
        Minimum Ursell number for the cnoidal
        candidate rule.
    cnoidal_depth_limit : float, optional
        Maximum relative depth h/L for the cnoidal
        candidate rule.
    steep_ka_limit : float, optional
        Dimensionless amplitude above which a
        higher-order numerical theory is suggested.

    Returns
    -------
    str or ndarray
        Candidate theory label.

    Notes
    -----
    The decision rules are configurable heuristics.
    They are not universal theory-validity boundaries.

    The Ursell number is primarily relevant to long
    waves. Its linear screening condition is therefore
    not imposed in the deep-water regime.

    A recommendation does not verify a particular
    solver, accuracy tolerance or engineering design.
    """
    height, length, water_depth = _wave_inputs(wave_height, wavelength, depth)

    warning = _warning_threshold(warning_ratio)

    linear_ka = _positive_scalar(linear_ka_limit, "Linear ka limit")
    linear_ratio = _positive_scalar(
        linear_height_ratio_limit,
        "Linear height ratio limit",
    )
    linear_ur = _positive_scalar(linear_ursell_limit, "Linear Ursell limit")
    cnoidal_ur = _positive_scalar(cnoidal_ursell_limit, "Cnoidal Ursell limit")
    cnoidal_depth = _positive_scalar(cnoidal_depth_limit, "Cnoidal depth limit")
    steep_ka = _positive_scalar(steep_ka_limit, "Steep ka limit")

    if linear_ka >= steep_ka:
        raise ValueError("Linear ka limit must be below steep ka limit.")

    if linear_ur >= cnoidal_ur:
        raise ValueError("Linear Ursell limit must be below cnoidal Ursell limit.")

    if cnoidal_depth >= 0.5:
        raise ValueError("Cnoidal depth limit must be below 0.5.")

    steepness = _safe_ratio(height, length, "Wave steepness")

    ka = _finite_output(
        np.pi * np.asarray(steepness),
        "Dimensionless amplitude",
    )

    relative_depth = _safe_ratio(water_depth, length, "Relative depth")

    height_ratio = relative_wave_height(height, water_depth)

    ur = ursell_number(height, length, water_depth)

    utilisation = breaking_utilisation(
        height,
        length,
        water_depth,
        coefficient=coefficient,
        breaker_index=breaker_index,
    )

    linear = (
        (ka <= linear_ka)
        & (height_ratio <= linear_ratio)
        & ((relative_depth >= 0.5) | (ur <= linear_ur))
    )

    cnoidal = (relative_depth <= cnoidal_depth) & (ur >= cnoidal_ur)

    higher_order = (utilisation >= warning) | (ka >= steep_ka)

    result = np.select(
        [
            utilisation >= 1.0,
            linear,
            cnoidal,
            higher_order,
            relative_depth <= 0.05,
        ],
        [
            "breaking_wave_assessment",
            "linear_airy_candidate",
            "cnoidal_long_wave_candidate",
            "higher_order_numerical_candidate",
            "nonlinear_shallow_water_candidate",
        ],
        default="stokes_candidate",
    )

    return _text_output(result)


def assess_wave_applicability(
    wave_height: ArrayLike,
    period: ArrayLike,
    depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    *,
    coefficient: float = MICHE_COEFFICIENT,
    breaker_index: float = DEFAULT_BREAKER_INDEX,
    warning_ratio: float = DEFAULT_WARNING_RATIO,
    method: str = "newton",
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> dict:
    """Produce a structured regular-wave screening report.

    Parameters
    ----------
    wave_height : array_like
        Non-negative regular wave height H [m].
    period : array_like
        Positive regular wave period T [s].
    depth : array_like
        Positive still-water depth h [m].
    gravity : array_like, optional
        Positive gravitational acceleration [m/s^2].
    coefficient : float, optional
        Positive Miche coefficient [-].
    breaker_index : float, optional
        Positive empirical breaker index [-].
    warning_ratio : float, optional
        Breaking utilisation warning threshold (0, 1).
    method : {"newton", "bisection"}, optional
        Linear dispersion solver method.
    tolerance : float, optional
        Relative dispersion residual tolerance.
    max_iterations : int, optional
        Maximum dispersion solver iterations.

    Returns
    -------
    dict
        Wave inputs, estimated wavelength and wave
        number, dimensionless parameters, adopted
        breaking limits, utilisation, depth regime
        and candidate wave theory.

    Notes
    -----
    Wavelength is estimated using linear dispersion.
    If waves are strongly nonlinear, that wavelength
    may itself be inaccurate.

    The report is preliminary engineering screening.
    It does not constitute a nonlinear wave solution
    or an assessment of structural safety.

    Numeric report entries support NumPy broadcasting.
    Scalar inputs produce scalar numeric outputs.
    """
    height = validate_non_negative(wave_height, "Wave height")
    wave_period = validate_positive(period, "Wave period")
    water_depth = validate_positive(depth, "Water depth")
    g = validate_positive(gravity, "Gravity")

    height, wave_period, water_depth, g = np.broadcast_arrays(
        height, wave_period, water_depth, g
    )

    k = solve_wave_number(
        wave_period,
        water_depth,
        g,
        method=method,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )

    length = _safe_ratio(2.0 * np.pi, k, "Wavelength")

    relative_depth = _safe_ratio(water_depth, length, "Relative depth")

    steepness = _safe_ratio(height, length, "Wave steepness")

    regime = np.select(
        [
            relative_depth <= 0.05,
            relative_depth >= 0.5,
        ],
        ["shallow", "deep"],
        default="intermediate",
    )

    miche = miche_breaking_height(length, water_depth, coefficient)

    depth_limit = depth_limited_breaking_height(water_depth, breaker_index)

    combined = format_output(np.minimum(miche, depth_limit))

    utilisation = breaking_utilisation(
        height,
        length,
        water_depth,
        coefficient=coefficient,
        breaker_index=breaker_index,
    )

    return {
        "wave_height_m": format_output(height),
        "period_s": format_output(wave_period),
        "depth_m": format_output(water_depth),
        "gravity_m_s2": format_output(g),
        "wave_number_rad_m": format_output(k),
        "wavelength_m": length,
        "wave_steepness": steepness,
        "dimensionless_amplitude": _finite_output(
            np.pi * np.asarray(steepness),
            "Dimensionless amplitude",
        ),
        "relative_depth": relative_depth,
        "dimensionless_depth": _finite_output(
            k * water_depth,
            "Dimensionless depth",
        ),
        "relative_wave_height": relative_wave_height(height, water_depth),
        "ursell_number": ursell_number(height, length, water_depth),
        "miche_breaking_height_m": miche,
        "depth_breaking_height_m": depth_limit,
        "combined_breaking_height_m": combined,
        "breaking_utilisation": utilisation,
        "depth_regime": _text_output(regime),
        "breaking_status": breaking_status(
            height,
            length,
            water_depth,
            coefficient=coefficient,
            breaker_index=breaker_index,
            warning_ratio=warning_ratio,
        ),
        "recommended_theory": recommend_wave_theory(
            height,
            length,
            water_depth,
            coefficient=coefficient,
            breaker_index=breaker_index,
            warning_ratio=warning_ratio,
        ),
        "miche_coefficient": float(coefficient),
        "breaker_index": float(breaker_index),
        "warning_ratio": float(warning_ratio),
        "wavelength_model": "linear_dispersion",
        "assessment_type": "preliminary_screening",
    }
