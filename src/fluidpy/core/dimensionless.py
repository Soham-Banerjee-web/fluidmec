"""Dimensionless flow parameters in SI units."""
import math


def reynolds_number(velocity: float, length: float, kinematic_viscosity: float) -> float:
    """Return Re = |U| L / nu; inputs in m/s, m and m²/s."""
    if not all(math.isfinite(x) for x in (velocity, length, kinematic_viscosity)):
        raise ValueError("Inputs must be finite")
    if length <= 0 or kinematic_viscosity <= 0:
        raise ValueError("Length and viscosity must be positive")
    return abs(velocity) * length / kinematic_viscosity
