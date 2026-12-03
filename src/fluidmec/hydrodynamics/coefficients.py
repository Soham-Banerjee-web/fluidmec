"""Hydrodynamic coefficients and oscillatory flow parameters."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from fluidmec.core import (
    keulegan_carpenter_number,
    oscillatory_frequency_parameter,
    reynolds_number,
)
from fluidmec.core._validation import (
    as_float_array,
    format_output,
    validate_non_negative,
    validate_positive,
)
from fluidmec.core.constants import SEAWATER_DENSITY


def cylinder_flow_parameters(
    velocity: ArrayLike,
    diameter: ArrayLike,
    period: ArrayLike,
    kinematic_viscosity: ArrayLike,
) -> tuple[
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
]:
    """Return Reynolds number, KC number and frequency parameter.

    Parameters
    ----------
    velocity : array_like
        Peak normal fluid speed [m/s].
    diameter : array_like
        Cylinder diameter [m].
    period : array_like
        Oscillation period [s].
    kinematic_viscosity : array_like
        Fluid kinematic viscosity [m^2/s].

    Returns
    -------
    tuple
        Reynolds number, KC number and beta [-].
        Outputs share a common broadcast shape.
    """
    u = as_float_array(velocity, "velocity")
    d = as_float_array(diameter, "diameter")
    t = as_float_array(period, "period")
    nu = as_float_array(kinematic_viscosity, "kinematic_viscosity")

    validate_non_negative(u, "velocity")
    validate_positive(d, "diameter")
    validate_positive(t, "period")
    validate_positive(nu, "kinematic_viscosity")

    re = reynolds_number(
        velocity=u,
        length=d,
        kinematic_viscosity=nu,
    )

    kc = keulegan_carpenter_number(
        velocity=u,
        period=t,
        length=d,
    )

    beta = oscillatory_frequency_parameter(
        length=d,
        period=t,
        kinematic_viscosity=nu,
    )

    re, kc, beta = np.broadcast_arrays(re, kc, beta)

    return (
        format_output(re),
        format_output(kc),
        format_output(beta),
    )


def displaced_mass_per_unit_length(
    diameter: ArrayLike,
    density: ArrayLike = SEAWATER_DENSITY,
) -> float | np.ndarray:
    r"""Calculate displaced fluid mass per unit length [kg/m].

    .. math::
        m_f = \rho \frac{\pi D^2}{4}
    """
    d = as_float_array(diameter, "diameter")
    rho = as_float_array(density, "density")

    validate_positive(d, "diameter")
    validate_positive(rho, "density")

    return format_output(rho * np.pi * d**2 / 4.0)


def added_mass_per_unit_length(
    diameter: ArrayLike,
    added_mass_coefficient: ArrayLike = 1.0,
    density: ArrayLike = SEAWATER_DENSITY,
) -> float | np.ndarray:
    r"""Calculate added fluid mass per unit length [kg/m].

    .. math::
        m_a = C_A \rho \frac{\pi D^2}{4}
    """
    ca = as_float_array(added_mass_coefficient, "added_mass_coefficient")

    validate_non_negative(ca, "added_mass_coefficient")

    displaced = displaced_mass_per_unit_length(
        diameter=diameter,
        density=density,
    )

    return format_output(ca * np.asarray(displaced))


def inertia_coefficient_from_added_mass(
    added_mass_coefficient: ArrayLike,
) -> float | np.ndarray:
    r"""Convert added mass coefficient to inertia coefficient.

    .. math::
        C_M = 1 + C_A
    """
    ca = as_float_array(added_mass_coefficient, "added_mass_coefficient")

    validate_non_negative(ca, "added_mass_coefficient")

    return format_output(1.0 + ca)


def added_mass_coefficient_from_inertia(
    inertia_coefficient: ArrayLike,
) -> float | np.ndarray:
    r"""Convert inertia coefficient to added mass coefficient.

    This conversion assumes a non-negative added mass
    coefficient under the conventional Morison formulation.

    .. math::
        C_A = C_M - 1
    """
    cm = as_float_array(inertia_coefficient, "inertia_coefficient")

    if np.any(cm < 1.0):
        raise ValueError(
            "inertia_coefficient must be at least 1.0 for this added mass model."
        )

    return format_output(cm - 1.0)


def drag_inertia_ratio(
    kc_number: ArrayLike,
    drag_coefficient: ArrayLike = 1.0,
    inertia_coefficient: ArrayLike = 2.0,
) -> float | np.ndarray:
    r"""Calculate the ratio of drag and inertia peak amplitudes.

    Assumes sinusoidal oscillatory flow, a fixed circular
    cylinder and constant hydrodynamic coefficients.

    At KC = 0, the returned zero represents the limiting
    ratio, not a ratio of two nonzero physical forces.

    .. math::
        R = \frac{C_D KC}{\pi^2 C_M}
    """
    kc = as_float_array(kc_number, "kc_number")
    cd = as_float_array(drag_coefficient, "drag_coefficient")
    cm = as_float_array(inertia_coefficient, "inertia_coefficient")

    validate_non_negative(kc, "kc_number")
    validate_non_negative(cd, "drag_coefficient")
    validate_positive(cm, "inertia_coefficient")

    return format_output(cd * kc / (np.pi**2 * cm))


def equal_force_kc(
    drag_coefficient: ArrayLike = 1.0,
    inertia_coefficient: ArrayLike = 2.0,
) -> float | np.ndarray:
    r"""Calculate KC for equal drag and inertia peak amplitudes.

    Both coefficients must be strictly positive.

    .. math::
        KC_{equal} = \frac{\pi^2 C_M}{C_D}
    """
    cd = as_float_array(drag_coefficient, "drag_coefficient")
    cm = as_float_array(inertia_coefficient, "inertia_coefficient")

    validate_positive(cd, "drag_coefficient")
    validate_positive(cm, "inertia_coefficient")

    return format_output(np.pi**2 * cm / cd)


def hydrodynamic_force_regime(
    kc_number: ArrayLike,
    drag_coefficient: ArrayLike = 1.0,
    inertia_coefficient: ArrayLike = 2.0,
    *,
    tolerance: float = 0.05,
) -> str | np.ndarray:
    """Classify relative drag and inertia peak amplitudes.

    The default tolerance defines an equal-peak band
    between ratios of 0.95 and 1.05.

    Returns
    -------
    str or ndarray
        no_oscillation, inertia_dominated,
        comparable or drag_dominated.
    """
    tol = as_float_array(tolerance, "tolerance")

    if tol.ndim != 0 or not 0.0 <= float(tol) < 1.0:
        raise ValueError("tolerance must be a scalar in [0, 1).")

    kc = as_float_array(kc_number, "kc_number")

    ratio = np.asarray(
        drag_inertia_ratio(
            kc_number=kc,
            drag_coefficient=drag_coefficient,
            inertia_coefficient=inertia_coefficient,
        )
    )

    result = np.where(
        kc == 0.0,
        "no_oscillation",
        np.where(
            ratio < 1.0 - tol,
            "inertia_dominated",
            np.where(
                ratio > 1.0 + tol,
                "drag_dominated",
                "comparable",
            ),
        ),
    )

    if result.ndim == 0:
        return str(result.item())

    return result


def relative_surface_roughness(
    roughness_height: ArrayLike,
    diameter: ArrayLike,
) -> float | np.ndarray:
    r"""Calculate relative cylinder surface roughness.

    .. math::
        \epsilon_r = \frac{k_s}{D}
    """
    ks = as_float_array(roughness_height, "roughness_height")
    d = as_float_array(diameter, "diameter")

    validate_non_negative(ks, "roughness_height")
    validate_positive(d, "diameter")

    return format_output(ks / d)


def relative_member_diameter(
    diameter: ArrayLike,
    wavelength: ArrayLike,
) -> float | np.ndarray:
    r"""Calculate cylinder diameter relative to wavelength.

    .. math::
        \delta = \frac{D}{\lambda}
    """
    d = as_float_array(diameter, "diameter")
    length = as_float_array(wavelength, "wavelength")

    validate_positive(d, "diameter")
    validate_positive(length, "wavelength")

    return format_output(d / length)


def diffraction_parameter(
    diameter: ArrayLike,
    wavelength: ArrayLike,
) -> float | np.ndarray:
    r"""Calculate the diameter-based diffraction parameter.

    .. math::
        kD = \frac{2\pi D}{\lambda}
    """
    relative = relative_member_diameter(
        diameter=diameter,
        wavelength=wavelength,
    )

    return format_output(2.0 * np.pi * np.asarray(relative))


def morison_applicability(
    diameter: ArrayLike,
    wavelength: ArrayLike,
    *,
    threshold: float = 0.2,
) -> str | np.ndarray:
    """Screen Morison applicability using relative diameter.

    This is a geometric screening criterion only.
    It does not establish full engineering suitability.

    Returns
    -------
    str or ndarray
        slender_member or diffraction_review_required.
    """
    limit = as_float_array(threshold, "threshold")

    if limit.ndim != 0 or not 0.0 < float(limit) <= 1.0:
        raise ValueError("threshold must be a scalar in (0, 1].")

    relative = np.asarray(
        relative_member_diameter(
            diameter=diameter,
            wavelength=wavelength,
        )
    )

    result = np.where(
        relative <= limit,
        "slender_member",
        "diffraction_review_required",
    )

    if result.ndim == 0:
        return str(result.item())

    return result
