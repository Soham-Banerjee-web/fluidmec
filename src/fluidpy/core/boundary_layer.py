import numpy as np


def stokes_boundary_layer_thickness(
    kinematic_viscosity: float | np.ndarray,
    period: float | np.ndarray,
) -> float | np.ndarray:
    """
    Calculate Stokes oscillatory boundary layer thickness.

    Formula
    -------
    delta = sqrt(nu * T / pi)

    Returns
    -------
    float or numpy.ndarray
        Boundary layer thickness in metres.
    """

    nu = np.asarray(kinematic_viscosity, dtype=float)
    period = np.asarray(period, dtype=float)

    for name, value in (
        ("Kinematic viscosity", nu),
        ("Period", period),
    ):
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite.")

        if np.any(value <= 0):
            raise ValueError(f"{name} must be positive.")

    result = np.sqrt(nu * period / np.pi)

    return float(result) if result.ndim == 0 else result