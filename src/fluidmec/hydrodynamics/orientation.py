"""Three-dimensional hydrodynamic loading on fixed circular members.

Vectors use the final array axis for Cartesian components (x, y, z).
All physical quantities use SI units.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from fluidmec.core._validation import (
    as_float_array,
    format_output,
    validate_positive,
)
from fluidmec.core.constants import SEAWATER_DENSITY
from fluidmec.hydrodynamics.morison import (
    drag_force_per_unit_length,
    inertia_force_per_unit_length,
)

__all__ = [
    "member_vector",
    "member_length",
    "member_unit_vector",
    "unit_vector_from_angles",
    "axial_projection",
    "normal_projection",
    "normal_projection_matrix",
    "flow_incidence_angle",
    "vector_drag_force_per_unit_length",
    "vector_inertia_force_per_unit_length",
    "vector_morison_force_components",
    "vector_morison_force_per_unit_length",
]


def _validate_vector(
    value: ArrayLike,
    name: str,
) -> np.ndarray:
    """Validate an array with three Cartesian components."""
    array = as_float_array(value, name)

    if array.ndim == 0 or array.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (..., 3).")

    return array


def _vector_norm(vector: np.ndarray) -> np.ndarray:
    """Calculate a scaled Euclidean norm."""
    return np.hypot(
        np.hypot(vector[..., 0], vector[..., 1]),
        vector[..., 2],
    )


def _normalise(
    vector: ArrayLike,
    name: str,
) -> np.ndarray:
    """Return unit vectors without dividing by zero."""
    array = _validate_vector(vector, name)

    scale = np.max(
        np.abs(array),
        axis=-1,
        keepdims=True,
    )

    if np.any(scale == 0):
        raise ValueError(f"{name} must not contain zero vectors.")

    scaled = array / scale
    magnitude = _vector_norm(scaled)

    return scaled / magnitude[..., None]


def member_vector(
    start: ArrayLike,
    end: ArrayLike,
) -> np.ndarray:
    """Calculate displacement from the start to the end.

    Parameters
    ----------
    start, end : array_like
        Member endpoints in metres, shape (..., 3).

    Returns
    -------
    ndarray
        Member displacement vector in metres.
    """
    start = _validate_vector(start, "start")
    end = _validate_vector(end, "end")

    return end - start


def member_length(
    start: ArrayLike,
    end: ArrayLike,
) -> float | np.ndarray:
    """Calculate actual structural member length in metres.

    Zero-length members are rejected.
    """
    displacement = member_vector(start, end)
    length = _vector_norm(displacement)

    validate_positive(length, "member_length")

    return format_output(length)


def member_unit_vector(
    start: ArrayLike,
    end: ArrayLike,
) -> np.ndarray:
    """Calculate the unit vector along a structural member.

    Reversing the endpoints reverses the unit vector,
    but does not change the normal projection.
    """
    displacement = member_vector(start, end)

    return _normalise(displacement, "member_vector")


def unit_vector_from_angles(
    inclination: ArrayLike,
    azimuth: ArrayLike = 0.0,
    *,
    degrees: bool = True,
) -> np.ndarray:
    """Construct unit vectors from orientation angles.

    Parameters
    ----------
    inclination : array_like
        Elevation above the horizontal xy plane.
        Must lie between -90 and 90 degrees, or
        between -pi/2 and pi/2 radians.
    azimuth : array_like
        Angle measured from positive x towards positive y.
    degrees : bool
        Interpret angles in degrees when True.

    Returns
    -------
    ndarray
        Unit vectors with shape (..., 3).
    """
    inclination = as_float_array(inclination, "inclination")
    azimuth = as_float_array(azimuth, "azimuth")

    if degrees:
        inclination = np.deg2rad(inclination)
        azimuth = np.deg2rad(azimuth)

    if np.any(np.abs(inclination) > np.pi / 2):
        raise ValueError("inclination must be between -90 and 90 degrees.")

    inclination, azimuth = np.broadcast_arrays(inclination, azimuth)

    return np.stack(
        (
            np.cos(inclination) * np.cos(azimuth),
            np.cos(inclination) * np.sin(azimuth),
            np.sin(inclination),
        ),
        axis=-1,
    )


def axial_projection(
    vector: ArrayLike,
    direction: ArrayLike,
) -> np.ndarray:
    """Project vectors parallel to a member axis.

    Parameters
    ----------
    vector : array_like
        Cartesian vectors with shape (..., 3).
    direction : array_like
        Nonzero member direction vectors.

    Returns
    -------
    ndarray
        Axial vector components in the input units.
    """
    vector = _validate_vector(vector, "vector")
    axis = _normalise(direction, "direction")

    component = np.sum(
        vector * axis,
        axis=-1,
        keepdims=True,
    )

    return component * axis


def normal_projection(
    vector: ArrayLike,
    direction: ArrayLike,
) -> np.ndarray:
    """Project vectors onto the plane normal to a member.

    Returns vectors in the original input units.
    """
    vector = _validate_vector(vector, "vector")

    return vector - axial_projection(vector, direction)


def normal_projection_matrix(
    direction: ArrayLike,
) -> np.ndarray:
    """Return the normal projection matrix I - e e^T.

    Returns
    -------
    ndarray
        Projection matrices with shape (..., 3, 3).
    """
    axis = _normalise(direction, "direction")

    outer = axis[..., :, None] * axis[..., None, :]

    return np.eye(3) - outer


def flow_incidence_angle(
    velocity: ArrayLike,
    direction: ArrayLike,
    *,
    degrees: bool = True,
) -> float | np.ndarray:
    """Calculate the acute angle between flow and member.

    Parallel or antiparallel flow gives zero degrees.
    Perpendicular flow gives 90 degrees.

    Zero velocity is rejected because its angle
    is undefined.
    """
    flow = _normalise(velocity, "velocity")
    axis = _normalise(direction, "direction")

    cosine = np.abs(np.sum(flow * axis, axis=-1))

    sine = _vector_norm(np.cross(flow, axis))

    angle = np.arctan2(sine, cosine)

    if degrees:
        angle = np.rad2deg(angle)

    return format_output(angle)


def vector_drag_force_per_unit_length(
    velocity: ArrayLike,
    direction: ArrayLike,
    diameter: ArrayLike,
    drag_coefficient: ArrayLike = 1.0,
    density: ArrayLike = SEAWATER_DENSITY,
) -> np.ndarray:
    """Calculate cross-flow Morison drag vectors.

    Parameters
    ----------
    velocity : array_like
        Undisturbed fluid velocity, m/s, shape (..., 3).
    direction : array_like
        Nonzero member axis vectors.
    diameter : array_like
        Circular cylinder diameter, m.
    drag_coefficient : array_like
        Nonnegative dimensionless drag coefficient.
    density : array_like
        Positive fluid density, kg/m^3.

    Returns
    -------
    ndarray
        Global drag force components, N/m.

    Notes
    -----
    Axial skin friction is excluded. The scalar Morison
    function is reused to calculate the drag magnitude.
    """
    normal = normal_projection(velocity, direction)
    speed = _vector_norm(normal)

    magnitude = drag_force_per_unit_length(
        velocity=speed,
        diameter=diameter,
        drag_coefficient=drag_coefficient,
        density=density,
    )

    normal_direction = np.divide(
        normal,
        speed[..., None],
        out=np.zeros_like(normal),
        where=speed[..., None] > 0,
    )

    return np.asarray(magnitude)[..., None] * normal_direction


def vector_inertia_force_per_unit_length(
    acceleration: ArrayLike,
    direction: ArrayLike,
    diameter: ArrayLike,
    inertia_coefficient: ArrayLike = 2.0,
    density: ArrayLike = SEAWATER_DENSITY,
) -> np.ndarray:
    """Calculate normal Morison inertia force vectors.

    Parameters
    ----------
    acceleration : array_like
        Fluid acceleration, m/s^2, shape (..., 3).
    direction : array_like
        Nonzero member axis vectors.
    diameter : array_like
        Circular cylinder diameter, m.
    inertia_coefficient : array_like
        Nonnegative dimensionless inertia coefficient.
    density : array_like
        Positive fluid density, kg/m^3.

    Returns
    -------
    ndarray
        Global inertia force components, N/m.
    """
    normal = normal_projection(acceleration, direction)

    # Reuse the existing scalar inertia equation
    # to obtain its linear acceleration multiplier.
    multiplier = inertia_force_per_unit_length(
        acceleration=1.0,
        diameter=diameter,
        inertia_coefficient=inertia_coefficient,
        density=density,
    )

    return np.asarray(multiplier)[..., None] * normal


def vector_morison_force_components(
    velocity: ArrayLike,
    acceleration: ArrayLike,
    direction: ArrayLike,
    diameter: ArrayLike,
    drag_coefficient: ArrayLike = 1.0,
    inertia_coefficient: ArrayLike = 2.0,
    density: ArrayLike = SEAWATER_DENSITY,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return drag, inertia and total force vectors.

    All returned arrays have compatible broadcast shapes
    (..., 3) and units of N/m.
    """
    drag = vector_drag_force_per_unit_length(
        velocity=velocity,
        direction=direction,
        diameter=diameter,
        drag_coefficient=drag_coefficient,
        density=density,
    )

    inertia = vector_inertia_force_per_unit_length(
        acceleration=acceleration,
        direction=direction,
        diameter=diameter,
        inertia_coefficient=inertia_coefficient,
        density=density,
    )

    drag, inertia = np.broadcast_arrays(drag, inertia)

    return drag, inertia, drag + inertia


def vector_morison_force_per_unit_length(
    velocity: ArrayLike,
    acceleration: ArrayLike,
    direction: ArrayLike,
    diameter: ArrayLike,
    drag_coefficient: ArrayLike = 1.0,
    inertia_coefficient: ArrayLike = 2.0,
    density: ArrayLike = SEAWATER_DENSITY,
) -> np.ndarray:
    """Return total normal Morison force vectors in N/m."""
    _, _, total = vector_morison_force_components(
        velocity=velocity,
        acceleration=acceleration,
        direction=direction,
        diameter=diameter,
        drag_coefficient=drag_coefficient,
        inertia_coefficient=inertia_coefficient,
        density=density,
    )

    return total
