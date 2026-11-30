"""
Boundary layer calculations for Fluidmec.
"""

from numpy.typing import ArrayLike

from ._dependencies import np
from ._validation import (
    format_output,
    validate_positive,
)


def stokes_boundary_layer_thickness(
    kinematic_viscosity: ArrayLike,
    period: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate Stokes boundary layer thickness.

    delta = sqrt(nu * T / pi)

    Parameters
    ----------
    kinematic_viscosity : ArrayLike
        Kinematic viscosity in m²/s.
    period : ArrayLike
        Oscillation period in seconds.

    Returns
    -------
    float or numpy.ndarray
        Boundary layer thickness in metres.

    Notes
    -----
    Assumes the classical laminar sinusoidal
    oscillatory boundary layer over a flat wall.
    """

    nu = validate_positive(
        kinematic_viscosity,
        "Kinematic viscosity",
    )

    period = validate_positive(period, "Period")

    return format_output(np.sqrt(nu * period / np.pi))
