"""
Physical constants and reference fluid properties.

All dimensional values use SI units.
"""

from typing import Final

# Physical constants

STANDARD_GRAVITY: Final[float] = 9.80665
ENGINEERING_GRAVITY: Final[float] = 9.81

ATMOSPHERIC_PRESSURE: Final[float] = 101325.0

UNIVERSAL_GAS_CONSTANT: Final[float] = 8.314462618
AIR_GAS_CONSTANT: Final[float] = 287.05

CELSIUS_TO_KELVIN: Final[float] = 273.15

# Approximate freshwater properties at 20°C

WATER_DENSITY: Final[float] = 998.2
WATER_DYNAMIC_VISCOSITY: Final[float] = 1.002e-3

WATER_KINEMATIC_VISCOSITY: Final[float] = WATER_DYNAMIC_VISCOSITY / WATER_DENSITY

WATER_SURFACE_TENSION: Final[float] = 0.0728

# Representative seawater properties

SEAWATER_DENSITY: Final[float] = 1025.0

# Approximate dry air properties at 20°C and 1 atm

AIR_DENSITY: Final[float] = 1.204
AIR_DYNAMIC_VISCOSITY: Final[float] = 1.81e-5

AIR_KINEMATIC_VISCOSITY: Final[float] = AIR_DYNAMIC_VISCOSITY / AIR_DENSITY
