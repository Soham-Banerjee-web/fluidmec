import numpy as np
import pytest

from fluidmec.core import (
    air_density,
    dynamic_viscosity,
    kinematic_viscosity,
    reduced_gravity,
    reynolds_number,
    richardson_number,
    specific_gravity,
    specific_weight,
    water_density,
    water_dynamic_viscosity,
    water_kinematic_viscosity,
)

# Viscosity conversions


def test_kinematic_viscosity():
    assert kinematic_viscosity(0.001, 1000) == pytest.approx(1e-6)


def test_dynamic_viscosity():
    assert dynamic_viscosity(1e-6, 1000) == pytest.approx(0.001)


def test_viscosity_inverse():
    mu = 0.0015
    rho = 1025

    nu = kinematic_viscosity(mu, rho)

    assert dynamic_viscosity(nu, rho) == pytest.approx(mu)


def test_viscosity_array():
    np.testing.assert_allclose(
        kinematic_viscosity([0.001, 0.002], 1000),
        [1e-6, 2e-6],
    )


# Water density


@pytest.mark.parametrize(
    "temperature, expected",
    [
        (0, 999.87),
        (4, 1000.0),
        (20, 998.23),
        (40, 992.25),
        (100, 958.10),
    ],
)
def test_water_density(temperature, expected):
    assert water_density(temperature) == pytest.approx(expected, abs=0.1)


def test_maximum_water_density():
    assert water_density(4) > water_density(0)
    assert water_density(4) > water_density(20)


def test_water_density_array():
    result = water_density([0, 20, 40])

    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)


# Water viscosity


@pytest.mark.parametrize(
    "temperature, expected",
    [
        (0, 1.753e-3),
        (20, 1.002e-3),
        (40, 0.651e-3),
        (100, 0.279e-3),
    ],
)
def test_water_dynamic_viscosity(temperature, expected):
    assert water_dynamic_viscosity(temperature) == pytest.approx(expected, rel=0.01)


def test_water_viscosity_decreases():
    temperatures = np.arange(0, 101, 10)

    viscosity = water_dynamic_viscosity(temperatures)

    assert np.all(np.diff(viscosity) < 0)


def test_water_kinematic_viscosity():
    assert water_kinematic_viscosity(20) == pytest.approx(1.004e-6, rel=0.01)


def test_water_property_consistency():
    T = np.array([0, 20, 40, 60])

    np.testing.assert_allclose(
        water_kinematic_viscosity(T),
        water_dynamic_viscosity(T) / water_density(T),
    )


# Air density


def test_air_density():
    assert air_density(20, 101325) == pytest.approx(1.204, rel=0.001)


def test_air_pressure_scaling():
    rho1 = air_density(20, 101325)
    rho2 = air_density(20, 202650)

    assert rho2 == pytest.approx(2 * rho1)


def test_air_temperature_scaling():
    assert air_density(40) < air_density(20)


def test_air_density_array():
    result = air_density([0, 20, 40])

    assert result.shape == (3,)
    assert np.all(np.diff(result) < 0)


# Reduced gravity


def test_reduced_gravity():
    assert reduced_gravity(1025, 1000) == pytest.approx(0.24525)


def test_neutral_buoyancy():
    assert reduced_gravity(1000, 1000) == 0


def test_negative_reduced_gravity():
    assert reduced_gravity(975, 1000) == pytest.approx(-0.24525)


def test_reduced_gravity_array():
    np.testing.assert_allclose(
        reduced_gravity([975, 1000, 1025], 1000),
        [-0.24525, 0, 0.24525],
    )


# Specific weight and gravity


def test_specific_weight():
    assert specific_weight(1000) == pytest.approx(9810)


def test_specific_gravity():
    assert specific_gravity(1025) == pytest.approx(1.025)


def test_specific_gravity_reference():
    assert specific_gravity(2000, 800) == pytest.approx(2.5)


# Input validation


@pytest.mark.parametrize(
    "temperature",
    [-1, 101, np.nan, np.inf],
)
@pytest.mark.parametrize(
    "function",
    [
        water_density,
        water_dynamic_viscosity,
        water_kinematic_viscosity,
    ],
)
def test_invalid_water_temperature(temperature, function):
    with pytest.raises(ValueError):
        function(temperature)


@pytest.mark.parametrize("density", [0, -1, np.nan, np.inf])
def test_invalid_density(density):
    with pytest.raises(ValueError):
        specific_weight(density)


@pytest.mark.parametrize("viscosity", [0, -1, np.nan, np.inf])
def test_invalid_viscosity(viscosity):
    with pytest.raises(ValueError):
        kinematic_viscosity(viscosity, 1000)


@pytest.mark.parametrize("pressure", [0, -1, np.nan, np.inf])
def test_invalid_air_pressure(pressure):
    with pytest.raises(ValueError):
        air_density(20, pressure)


@pytest.mark.parametrize(
    "temperature",
    [-273.15, -300, np.nan, np.inf],
)
def test_invalid_air_temperature(temperature):
    with pytest.raises(ValueError):
        air_density(temperature)


# Cross-module integration


def test_temperature_reynolds_relationship():
    nu_cold = water_kinematic_viscosity(5)
    nu_warm = water_kinematic_viscosity(40)

    re_cold = reynolds_number(1, 0.5, nu_cold)

    re_warm = reynolds_number(1, 0.5, nu_warm)

    assert re_warm > re_cold


def test_reduced_gravity_richardson():
    g_prime = reduced_gravity(1025, 1000)

    Ri = richardson_number(0.5, 1, g_prime)

    assert Ri == pytest.approx(0.981)


def test_property_broadcasting():
    temperature = np.array([[10], [20], [30]])
    pressure = np.array([50000, 101325])

    result = air_density(temperature, pressure)

    assert result.shape == (3, 2)
