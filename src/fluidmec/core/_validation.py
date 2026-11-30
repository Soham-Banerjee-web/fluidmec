"""
Internal validation utilities for Fluidmec.

These utilities provide consistent input validation
and output formatting across engineering modules.
"""

from numpy.typing import ArrayLike

from ._dependencies import np


def as_float_array(
    value: ArrayLike,
    name: str,
) -> np.ndarray:
    """Convert input to a finite floating-point array."""

    array = np.asarray(value, dtype=float)

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")

    return array


def validate_positive(
    value: ArrayLike,
    name: str,
) -> np.ndarray:
    """Validate strictly positive numerical inputs."""

    array = as_float_array(value, name)

    if np.any(array <= 0):
        raise ValueError(f"{name} must be positive.")

    return array


def validate_non_negative(
    value: ArrayLike,
    name: str,
) -> np.ndarray:
    """Validate non-negative numerical inputs."""

    array = as_float_array(value, name)

    if np.any(array < 0):
        raise ValueError(f"{name} must be non-negative.")

    return array


def validate_non_zero(
    value: ArrayLike,
    name: str,
) -> np.ndarray:
    """Validate non-zero numerical inputs."""

    array = as_float_array(value, name)

    if np.any(array == 0):
        raise ValueError(f"{name} must be non-zero.")

    return array


def format_output(
    result: ArrayLike,
) -> float | np.ndarray:
    """Return a Python float for scalar results."""

    result = np.asarray(result, dtype=float)

    if result.ndim == 0:
        return float(result)

    return result
