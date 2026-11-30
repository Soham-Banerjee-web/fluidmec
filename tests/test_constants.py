import pytest

from fluidmec.core.constants import (
    AIR_DENSITY,
    AIR_DYNAMIC_VISCOSITY,
    AIR_KINEMATIC_VISCOSITY,
    ATMOSPHERIC_PRESSURE,
    ENGINEERING_GRAVITY,
    STANDARD_GRAVITY,
    WATER_DENSITY,
    WATER_DYNAMIC_VISCOSITY,
    WATER_KINEMATIC_VISCOSITY,
)


def test_standard_gravity():
    assert STANDARD_GRAVITY == 9.80665


def test_engineering_gravity():
    assert ENGINEERING_GRAVITY == 9.81


def test_atmospheric_pressure():
    assert ATMOSPHERIC_PRESSURE == 101325


def test_water_viscosity_consistency():
    assert WATER_KINEMATIC_VISCOSITY == (
        pytest.approx(WATER_DYNAMIC_VISCOSITY / WATER_DENSITY)
    )


def test_air_viscosity_consistency():
    assert AIR_KINEMATIC_VISCOSITY == (
        pytest.approx(AIR_DYNAMIC_VISCOSITY / AIR_DENSITY)
    )
