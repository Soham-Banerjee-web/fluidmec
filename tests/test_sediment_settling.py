"""Verification tests for sediment properties and settling."""

import numpy as np
import pytest

import fluidmec.sediment as sediment
from fluidmec.sediment import (
    dimensionless_particle_diameter,
    ferguson_church_settling_velocity,
    newton_settling_velocity,
    particle_mass,
    particle_projected_area,
    particle_reynolds_number,
    particle_volume,
    relative_density,
    settling_time,
    stokes_settling_velocity,
    submerged_particle_weight,
    submerged_relative_density,
)


def test_relative_density():
    assert relative_density(2650, 1000) == pytest.approx(2.65)


def test_submerged_relative_density():
    assert submerged_relative_density(2650, 1000) == pytest.approx(1.65)


def test_neutral_buoyancy():
    assert submerged_relative_density(1000, 1000) == 0.0


def test_particle_volume():
    assert particle_volume(1.0) == pytest.approx(np.pi / 6)


def test_particle_area():
    assert particle_projected_area(1.0) == pytest.approx(np.pi / 4)


def test_particle_mass():
    assert particle_mass(1.0, 2650) == pytest.approx(2650 * np.pi / 6)


def test_submerged_weight():
    expected = 1650 * 9.81 * np.pi / 6

    assert submerged_particle_weight(1.0, 2650, 1000) == pytest.approx(expected)


def test_neutral_submerged_weight():
    assert submerged_particle_weight(0.001, 1000, 1000) == 0.0


def test_buoyant_particle_weight():
    assert submerged_particle_weight(0.001, 900, 1000) < 0


@pytest.mark.parametrize("velocity", [0.1, -0.1])
def test_particle_reynolds_number(velocity):
    assert particle_reynolds_number(velocity, 0.001, 1e-6) == pytest.approx(100)


def test_zero_particle_reynolds_number():
    assert particle_reynolds_number(0, 0.001, 1e-6) == 0


def test_dimensionless_diameter():
    expected = 0.001 * np.cbrt(1.65 * 9.81 / 1e-12)

    assert dimensionless_particle_diameter(0.001, 2650, 1000, 1e-6) == pytest.approx(
        expected
    )


def test_stokes_reference():
    result = stokes_settling_velocity(1e-5, 2650, 1000, 1e-6)

    assert result == pytest.approx(8.9925e-5)


def test_stokes_diameter_scaling():
    small = stokes_settling_velocity(1e-5, 2650, 1000, 1e-6)
    large = stokes_settling_velocity(2e-5, 2650, 1000, 1e-6)

    assert large / small == pytest.approx(4)


def test_stokes_viscosity_scaling():
    first = stokes_settling_velocity(1e-5, 2650, 1000, 1e-6)
    second = stokes_settling_velocity(1e-5, 2650, 1000, 2e-6)

    assert second == pytest.approx(first / 2)


def test_newton_force_balance():
    d = 0.01
    rho = 1000
    cd = 0.44

    ws = newton_settling_velocity(d, 2650, rho, cd)

    drag = 0.5 * rho * cd * np.pi * d**2 / 4 * ws**2
    weight = submerged_particle_weight(d, 2650, rho)

    assert drag == pytest.approx(weight)


def test_newton_diameter_scaling():
    first = newton_settling_velocity(0.01, 2650, 1000)
    second = newton_settling_velocity(0.04, 2650, 1000)

    assert second == pytest.approx(2 * first)


def test_ferguson_church_viscous_limit():
    d = 1e-7

    stokes = stokes_settling_velocity(d, 2650, 1000, 1e-6)
    fc = ferguson_church_settling_velocity(d, 2650, 1000, 1e-6)

    assert fc == pytest.approx(stokes, rel=0.001)


def test_ferguson_church_inertial_limit():
    d = 0.01
    nu = 1e-10

    fc = ferguson_church_settling_velocity(d, 2650, 1000, nu, c2=1.0)
    newton = newton_settling_velocity(d, 2650, 1000, drag_coefficient=1.0)

    assert fc == pytest.approx(newton, rel=0.001)


def test_ferguson_church_reference():
    ws = ferguson_church_settling_velocity(0.0005, 2650, 1000, 1e-6)

    assert ws == pytest.approx(0.0711, rel=0.01)


def test_settling_time():
    assert settling_time(10, 0.5) == pytest.approx(20)


def test_zero_settling_distance():
    assert settling_time(0, 0.5) == 0


@pytest.mark.parametrize(
    "diameter",
    [0, -1, np.nan, np.inf, -np.inf],
)
def test_invalid_diameter(diameter):
    with pytest.raises(ValueError):
        particle_volume(diameter)


@pytest.mark.parametrize(
    "function",
    [
        stokes_settling_velocity,
        ferguson_church_settling_velocity,
    ],
)
@pytest.mark.parametrize("density", [900, 1000])
def test_invalid_settling_density(function, density):
    with pytest.raises(ValueError):
        function(0.001, density, 1000, 1e-6)


@pytest.mark.parametrize("density", [900, 1000])
def test_invalid_newton_density(density):
    with pytest.raises(ValueError):
        newton_settling_velocity(0.001, density, 1000)


@pytest.mark.parametrize("viscosity", [0, -1, np.nan, np.inf])
def test_invalid_viscosity(viscosity):
    with pytest.raises(ValueError):
        stokes_settling_velocity(0.001, 2650, 1000, viscosity)


@pytest.mark.parametrize("cd", [0, -1, np.nan, np.inf])
def test_invalid_drag_coefficient(cd):
    with pytest.raises(ValueError):
        newton_settling_velocity(0.001, 2650, 1000, cd)


@pytest.mark.parametrize(
    "parameters",
    [{"c1": 0}, {"c2": -1}, {"c1": np.nan}],
)
def test_invalid_empirical_coefficients(parameters):
    with pytest.raises(ValueError):
        ferguson_church_settling_velocity(0.001, 2650, 1000, 1e-6, **parameters)


@pytest.mark.parametrize("distance", [-1, np.nan, np.inf])
def test_invalid_distance(distance):
    with pytest.raises(ValueError):
        settling_time(distance, 0.1)


@pytest.mark.parametrize("velocity", [0, -1, np.nan, np.inf])
def test_invalid_settling_velocity(velocity):
    with pytest.raises(ValueError):
        settling_time(10, velocity)


def test_invalid_reynolds_velocity():
    with pytest.raises(ValueError):
        particle_reynolds_number(np.nan, 0.001, 1e-6)


def test_vectorised_particle_volume():
    diameters = np.array([0.001, 0.002, 0.004])

    result = particle_volume(diameters)

    np.testing.assert_allclose(result, np.pi * diameters**3 / 6)


def test_vectorised_settling():
    diameters = np.logspace(-6, -2, 100)

    result = ferguson_church_settling_velocity(diameters, 2650, 1000, 1e-6)

    assert result.shape == diameters.shape
    assert np.all(np.isfinite(result))
    assert np.all(result > 0)
    assert np.all(np.diff(result) > 0)


def test_density_broadcasting():
    diameters = np.array([0.0001, 0.001, 0.01])
    densities = np.array([[2000], [2650]])

    result = ferguson_church_settling_velocity(diameters, densities, 1000, 1e-6)

    assert result.shape == (2, 3)
    assert np.all(result[1] > result[0])


def test_scalar_output():
    assert isinstance(particle_volume(0.001), float)


def test_public_api():
    assert len(sediment.__all__) == 34
    assert len(set(sediment.__all__)) == 34

    for name in sediment.__all__:
        assert hasattr(sediment, name)
