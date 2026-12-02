"""Scientific validation of wave energy and power calculations."""

import numpy as np
import pytest

from fluidmec.waves import (
    deep_water_irregular_wave_power,
    deep_water_wave_power,
    dispersion_angular_frequency,
    group_velocity,
    irregular_wave_energy_density,
    shallow_water_wave_power,
    solve_wave_number,
    wave_converter_power,
    wave_dynamic_pressure,
    wave_energy_density,
    wave_energy_flux,
    wave_energy_per_wavelength,
    wave_kinetic_energy,
    wave_potential_energy,
    wave_power_from_period,
    wave_power_from_wave_number,
)

RHO = 1025.0
G = 9.81


@pytest.mark.parametrize("height", [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0])
@pytest.mark.parametrize("rho", [998.2, 1000.0, 1025.0])
def test_total_energy_formula(height, rho):
    expected = rho * G * height**2 / 8.0

    assert wave_energy_density(height, rho, G) == pytest.approx(expected)


@pytest.mark.parametrize("height", [0.0, 0.1, 0.5, 1.0, 2.0, 5.0])
@pytest.mark.parametrize("gravity", [3.71, 9.81, 10.0])
def test_potential_energy_formula(height, gravity):
    expected = RHO * gravity * height**2 / 16.0

    assert wave_potential_energy(height, RHO, gravity) == pytest.approx(expected)


@pytest.mark.parametrize("height", [0.0, 0.1, 0.5, 1.0, 2.0, 5.0])
@pytest.mark.parametrize("gravity", [3.71, 9.81, 10.0])
def test_kinetic_energy_formula(height, gravity):
    expected = RHO * gravity * height**2 / 16.0

    assert wave_kinetic_energy(height, RHO, gravity) == pytest.approx(expected)


@pytest.mark.parametrize("height", [0.0, 0.1, 0.5, 1.0, 2.0, 5.0])
def test_energy_equipartition(height):
    ep = wave_potential_energy(height)
    ek = wave_kinetic_energy(height)
    total = wave_energy_density(height)

    assert ep == pytest.approx(ek)
    assert total == pytest.approx(ep + ek)


@pytest.mark.parametrize("height", [0.1, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("factor", [0.5, 2.0, 3.0])
def test_quadratic_height_scaling(height, factor):
    original = wave_energy_density(height)
    scaled = wave_energy_density(height * factor)

    assert scaled == pytest.approx(original * factor**2)


@pytest.mark.parametrize("height", [0.0, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("length", [10.0, 50.0, 100.0])
def test_energy_per_wavelength(height, length):
    expected = RHO * G * height**2 * length / 8.0

    assert wave_energy_per_wavelength(height, length) == pytest.approx(expected)


@pytest.mark.parametrize("energy", [0.0, 100.0, 1000.0])
@pytest.mark.parametrize("speed", [0.0, 1.0, 5.0, 10.0])
def test_energy_flux(energy, speed):
    assert wave_energy_flux(energy, speed) == pytest.approx(energy * speed)


@pytest.mark.parametrize("height", [0.0, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("period", [4.0, 8.0, 12.0])
def test_deep_water_power(height, period):
    expected = RHO * G**2 * height**2 * period / (32.0 * np.pi)

    assert deep_water_wave_power(height, period) == pytest.approx(expected)


@pytest.mark.parametrize("height", [0.0, 0.1, 0.5, 1.0])
@pytest.mark.parametrize("depth", [2.0, 5.0, 10.0])
def test_shallow_water_power(height, depth):
    expected = RHO * G * height**2 / 8.0 * np.sqrt(G * depth)

    assert shallow_water_wave_power(height, depth) == pytest.approx(expected)


@pytest.mark.parametrize("height", [0.0, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("period", [4.0, 8.0, 12.0])
@pytest.mark.parametrize("depth", [5.0, 20.0, 100.0])
def test_finite_depth_power(height, period, depth):
    k = solve_wave_number(period, depth)
    cg = group_velocity(k, depth)

    expected = RHO * G * height**2 / 8.0 * cg

    actual = wave_power_from_wave_number(height, k, depth)

    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("period", [4.0, 8.0, 12.0])
@pytest.mark.parametrize("depth", [5.0, 20.0, 100.0])
@pytest.mark.parametrize("method", ["newton", "bisection"])
def test_power_solver_agreement(period, depth, method):
    k = solve_wave_number(period, depth)

    expected = wave_power_from_wave_number(1.0, k, depth)

    actual = wave_power_from_period(1.0, period, depth, method=method)

    assert actual == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("period", [4.0, 8.0, 12.0])
def test_deep_water_limit(period):
    finite = wave_power_from_period(1.0, period, 10000.0)

    deep = deep_water_wave_power(1.0, period)

    assert finite == pytest.approx(deep, rel=1e-8)


@pytest.mark.parametrize("depth", [0.5, 1.0, 2.0])
def test_shallow_water_limit(depth):
    finite = wave_power_from_period(0.01, 1000.0, depth)

    shallow = shallow_water_wave_power(0.01, depth)

    assert finite == pytest.approx(shallow, rel=1e-4)


@pytest.mark.parametrize("height", [0.1, 0.5, 1.0, 2.0])
def test_numerical_potential_energy(height):
    amplitude = height / 2.0

    phase = np.linspace(0.0, 2.0 * np.pi, 4000, endpoint=False)

    eta = amplitude * np.cos(phase)

    numerical = np.mean(0.5 * RHO * G * eta**2)

    expected = wave_potential_energy(height)

    assert numerical == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("period", [4.0, 8.0, 12.0])
@pytest.mark.parametrize("depth", [5.0, 20.0, 50.0])
def test_numerical_kinetic_energy(period, depth):
    amplitude = 0.1
    height = 2.0 * amplitude

    k = solve_wave_number(period, depth)
    omega = dispersion_angular_frequency(k, depth)

    z = np.linspace(-depth, 0.0, 4001)[:, None]

    phase = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)[None, :]

    u = (
        amplitude
        * omega
        * np.cosh(k * (z + depth))
        / np.sinh(k * depth)
        * np.cos(phase)
    )

    w = (
        amplitude
        * omega
        * np.sinh(k * (z + depth))
        / np.sinh(k * depth)
        * np.sin(phase)
    )

    mean_density = np.mean(
        0.5 * RHO * (u**2 + w**2),
        axis=1,
    )

    numerical = np.trapezoid(mean_density, z[:, 0])

    expected = wave_kinetic_energy(height)

    assert numerical == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("period", [4.0, 8.0, 12.0])
@pytest.mark.parametrize("depth", [5.0, 20.0, 50.0])
def test_numerical_pressure_work(period, depth):
    amplitude = 0.1
    height = 2.0 * amplitude

    k = solve_wave_number(period, depth)
    omega = dispersion_angular_frequency(k, depth)

    actual_period = 2.0 * np.pi / omega

    z = np.linspace(-depth, 0.0, 4001)[:, None]

    t = np.linspace(0.0, actual_period, 64, endpoint=False)[None, :]

    pressure = wave_dynamic_pressure(amplitude, 0.0, z, t, k, depth)

    u = (
        amplitude
        * omega
        * np.cosh(k * (z + depth))
        / np.sinh(k * depth)
        * np.cos(omega * t)
    )

    mean_work = np.mean(pressure * u, axis=1)

    numerical = np.trapezoid(mean_work, z[:, 0])

    expected = wave_power_from_wave_number(height, k, depth)

    assert numerical == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("height", [0.0, 0.5, 1.0, 2.0, 5.0])
def test_irregular_wave_energy(height):
    expected = RHO * G * height**2 / 16.0

    actual = irregular_wave_energy_density(height)

    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("height", [0.5, 1.0, 2.0, 5.0])
@pytest.mark.parametrize("period", [4.0, 8.0, 12.0])
def test_irregular_wave_power(height, period):
    expected = RHO * G**2 * height**2 * period / (64.0 * np.pi)

    actual = deep_water_irregular_wave_power(height, period)

    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("height", [0.5, 1.0, 2.0, 5.0])
def test_regular_irregular_energy_distinction(height):
    regular = wave_energy_density(height)
    irregular = irregular_wave_energy_density(height)

    assert regular == pytest.approx(2.0 * irregular)


@pytest.mark.parametrize("power", [0.0, 1000.0, 30000.0])
@pytest.mark.parametrize("width", [0.0, 5.0, 10.0])
@pytest.mark.parametrize("efficiency", [0.0, 0.3, 0.8, 1.0])
def test_converter_power(power, width, efficiency):
    actual = wave_converter_power(power, width, efficiency)

    assert actual == pytest.approx(power * width * efficiency)


def test_vectorised_wave_energy():
    heights = np.array([0.0, 1.0, 2.0, 3.0])

    actual = wave_energy_density(heights)

    expected = RHO * G * heights**2 / 8.0

    np.testing.assert_allclose(actual, expected)


def test_vectorised_wave_power():
    heights = np.array([0.5, 1.0, 2.0])[:, None]
    periods = np.array([4.0, 8.0, 12.0])[None, :]

    power = wave_power_from_period(heights, periods, 20.0)

    assert power.shape == (3, 3)
    assert np.all(np.isfinite(power))


def test_vectorised_density_and_gravity():
    rho = np.array([998.2, 1025.0])[:, None]
    gravity = np.array([3.71, 9.81])[None, :]

    actual = wave_energy_density(2.0, rho, gravity)

    expected = rho * gravity * 4.0 / 8.0

    np.testing.assert_allclose(actual, expected)


def test_vectorised_converter_efficiency():
    efficiency = np.array([0.0, 0.25, 0.5, 1.0])

    actual = wave_converter_power(1000.0, 10.0, efficiency)

    np.testing.assert_allclose(actual, 10000.0 * efficiency)


def test_scalar_output():
    assert isinstance(wave_energy_density(1.0), float)

    assert isinstance(
        wave_power_from_period(1.0, 8.0, 20.0),
        float,
    )


@pytest.mark.parametrize(
    "function",
    [
        wave_energy_density,
        wave_potential_energy,
        wave_kinetic_energy,
        irregular_wave_energy_density,
    ],
)
@pytest.mark.parametrize("height", [-1.0, np.nan, np.inf])
def test_invalid_height(function, height):
    with pytest.raises(ValueError):
        function(height)


@pytest.mark.parametrize("density", [0.0, -1.0, np.nan, np.inf])
def test_invalid_density(density):
    with pytest.raises(ValueError):
        wave_energy_density(1.0, density)


@pytest.mark.parametrize("gravity", [0.0, -1.0, np.nan, np.inf])
def test_invalid_gravity(gravity):
    with pytest.raises(ValueError):
        wave_energy_density(1.0, RHO, gravity)


@pytest.mark.parametrize("period", [0.0, -1.0, np.nan, np.inf])
def test_invalid_period(period):
    with pytest.raises(ValueError):
        wave_power_from_period(1.0, period, 20.0)


@pytest.mark.parametrize("depth", [0.0, -1.0, np.nan, np.inf])
def test_invalid_depth(depth):
    with pytest.raises(ValueError):
        wave_power_from_period(1.0, 8.0, depth)


@pytest.mark.parametrize("k", [0.0, -1.0, np.nan, np.inf])
def test_invalid_wave_number(k):
    with pytest.raises(ValueError):
        wave_power_from_wave_number(1.0, k, 20.0)


@pytest.mark.parametrize("length", [0.0, -1.0, np.nan, np.inf])
def test_invalid_wavelength(length):
    with pytest.raises(ValueError):
        wave_energy_per_wavelength(1.0, length)


@pytest.mark.parametrize("energy", [-1.0, np.nan, np.inf])
def test_invalid_energy_density(energy):
    with pytest.raises(ValueError):
        wave_energy_flux(energy, 1.0)


@pytest.mark.parametrize("speed", [-1.0, np.nan, np.inf])
def test_invalid_group_speed(speed):
    with pytest.raises(ValueError):
        wave_energy_flux(1000.0, speed)


@pytest.mark.parametrize("power", [-1.0, np.nan, np.inf])
def test_invalid_converter_power(power):
    with pytest.raises(ValueError):
        wave_converter_power(power, 10.0)


@pytest.mark.parametrize("width", [-1.0, np.nan, np.inf])
def test_invalid_capture_width(width):
    with pytest.raises(ValueError):
        wave_converter_power(1000.0, width)


@pytest.mark.parametrize("efficiency", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_efficiency(efficiency):
    with pytest.raises(ValueError):
        wave_converter_power(1000.0, 10.0, efficiency)


def test_energy_overflow():
    with pytest.raises(ValueError):
        wave_energy_density(1e308)


def test_energy_per_wavelength_overflow():
    with pytest.raises(ValueError):
        wave_energy_per_wavelength(10.0, 1e308)


def test_energy_flux_overflow():
    with pytest.raises(ValueError):
        wave_energy_flux(1e308, 10.0)


def test_converter_power_overflow():
    with pytest.raises(ValueError):
        wave_converter_power(1e308, 10.0, 1.0)


def test_scaled_energy_avoids_premature_overflow():
    actual = wave_energy_density(1e160, density=1e-100, gravity=1.0)

    assert np.isfinite(actual)

    assert actual == pytest.approx(1.25e219, rel=1e-12)


def test_invalid_broadcasting():
    with pytest.raises(ValueError):
        wave_energy_density(np.ones(3), np.ones(4))


def test_zero_wave_height():
    assert wave_power_from_period(0.0, 8.0, 20.0) == 0.0
