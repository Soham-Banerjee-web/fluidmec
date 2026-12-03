"""Internal compatibility utilities for supported NumPy versions."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def trapezoidal_integral(
    y: ArrayLike,
    x: ArrayLike | None = None,
    dx: float = 1.0,
    axis: int = -1,
) -> float | np.ndarray:
    r"""Integrate sampled data using the composite trapezoidal rule.

    Parameters
    ----------
    y : array_like
        Sampled values of the integrand.
    x : array_like or None, optional
        Coordinates corresponding to the sampled values.
    dx : float, optional
        Uniform sample spacing when x is not supplied.
    axis : int, optional
        Axis along which integration is performed.

    Returns
    -------
    float or numpy.ndarray
        Numerical integral of the sampled data.

    Notes
    -----
    The composite trapezoidal rule is

    .. math::

        I \approx \sum_{i=0}^{n-1}
        \frac{y_i+y_{i+1}}{2}(x_{i+1}-x_i)

    Coordinates are integrated in their supplied order.

    NumPy 2.x provides trapezoid, whereas older supported
    versions provide trapz.

    Examples
    --------
    >>> trapezoidal_integral([0, 1, 2], x=[0, 1, 2])
    2.0
    """
    integrate = getattr(np, "trapezoid", None)

    if integrate is None:
        integrate = getattr(np, "trapz")

    result = integrate(y, x=x, dx=dx, axis=axis)

    if np.ndim(result) == 0:
        return float(result)

    return result
