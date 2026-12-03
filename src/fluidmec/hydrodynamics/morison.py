"""Hydrodynamic loading on fixed slender cylindrical members."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from fluidmec.core._validation import (
    as_float_array,
    format_output,
    validate_non_negative,
    validate_positive,
)
from fluidmec.core.constants import SEAWATER_DENSITY


def drag_force_per_unit_length(
    velocity: ArrayLike,
    diameter: ArrayLike,
    drag_coefficient: ArrayLike = 1.0,
    density: ArrayLike = SEAWATER_DENSITY,
) -> float | np.ndarray:
    r"""Calculate signed hydrodynamic drag force per unit length.

    Parameters
    ----------
    velocity : array_like
        Fluid velocity normal to the cylinder axis [m/s].
    diameter : array_like
        Cylinder diameter [m].
    drag_coefficient : array_like
        Non-negative drag coefficient [-].
    density : array_like
        Fluid density [kg/m^3].

    Returns
    -------
    float or ndarray
        Signed drag force per unit length [N/m].

    Notes
    -----
    The cylinder is stationary and slender.

    .. math::
        f_D = \frac{1}{2}\rho C_D D u|u|
    """
    u = as_float_array(velocity, "velocity")
    d = as_float_array(diameter, "diameter")
    cd = as_float_array(drag_coefficient, "drag_coefficient")
    rho = as_float_array(density, "density")

    validate_positive(d, "diameter")
    validate_non_negative(cd, "drag_coefficient")
    validate_positive(rho, "density")

    force = 0.5 * rho * cd * d * u * np.abs(u)

    return format_output(force)


def inertia_force_per_unit_length(
    acceleration: ArrayLike,
    diameter: ArrayLike,
    inertia_coefficient: ArrayLike = 2.0,
    density: ArrayLike = SEAWATER_DENSITY,
) -> float | np.ndarray:
    r"""Calculate signed inertia force per unit length.

    Parameters
    ----------
    acceleration : array_like
        Undisturbed fluid acceleration normal to the axis [m/s^2].
    diameter : array_like
        Cylinder diameter [m].
    inertia_coefficient : array_like
        Non-negative inertia coefficient [-].
    density : array_like
        Fluid density [kg/m^3].

    Returns
    -------
    float or ndarray
        Signed inertia force per unit length [N/m].

    Notes
    -----
    The inertia coefficient includes the displaced-fluid
    and added-mass contributions for a fixed cylinder.

    .. math::
        f_I = \rho C_M \frac{\pi D^2}{4}a
    """
    a = as_float_array(acceleration, "acceleration")
    d = as_float_array(diameter, "diameter")
    cm = as_float_array(inertia_coefficient, "inertia_coefficient")
    rho = as_float_array(density, "density")

    validate_positive(d, "diameter")
    validate_non_negative(cm, "inertia_coefficient")
    validate_positive(rho, "density")

    area = np.pi * d**2 / 4.0

    force = rho * cm * area * a

    return format_output(force)


def morison_force_per_unit_length(
    velocity: ArrayLike,
    acceleration: ArrayLike,
    diameter: ArrayLike,
    drag_coefficient: ArrayLike = 1.0,
    inertia_coefficient: ArrayLike = 2.0,
    density: ArrayLike = SEAWATER_DENSITY,
) -> float | np.ndarray:
    """Calculate combined Morison force per unit length.

    Velocity and acceleration must represent components
    normal to the same fixed cylindrical member.

    Returns
    -------
    float or ndarray
        Signed total force per unit length [N/m].
    """
    drag = drag_force_per_unit_length(
        velocity=velocity,
        diameter=diameter,
        drag_coefficient=drag_coefficient,
        density=density,
    )

    inertia = inertia_force_per_unit_length(
        acceleration=acceleration,
        diameter=diameter,
        inertia_coefficient=inertia_coefficient,
        density=density,
    )

    return format_output(np.asarray(drag) + np.asarray(inertia))


def morison_force_components(
    velocity: ArrayLike,
    acceleration: ArrayLike,
    diameter: ArrayLike,
    drag_coefficient: ArrayLike = 1.0,
    inertia_coefficient: ArrayLike = 2.0,
    density: ArrayLike = SEAWATER_DENSITY,
) -> tuple[
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
]:
    """Return drag, inertia and total force per unit length.

    Returns
    -------
    tuple
        Drag, inertia and total signed forces [N/m].
        All components share a common broadcast shape.
    """
    drag = drag_force_per_unit_length(
        velocity=velocity,
        diameter=diameter,
        drag_coefficient=drag_coefficient,
        density=density,
    )

    inertia = inertia_force_per_unit_length(
        acceleration=acceleration,
        diameter=diameter,
        inertia_coefficient=inertia_coefficient,
        density=density,
    )

    drag, inertia = np.broadcast_arrays(drag, inertia)

    return (
        format_output(drag),
        format_output(inertia),
        format_output(drag + inertia),
    )
