import numpy as np
import pytest

from fluidmec.core import (
    bernoulli_pressure,
    bernoulli_residual,
    bernoulli_velocity,
    dynamic_pressure,
    ideal_discharge,
    piezometric_head,
    pressure_head,
    stagnation_pressure,
    torricelli_velocity,
    total_energy_head,
    velocity_head,
)

# Velocity head


def test_velocity_head():
    assert velocity_head(10) == pytest.approx(100 / 19.62)


def test_zero_velocity_head():
    assert velocity_head(0) == 0


def test_negative_velocity_head():
    assert velocity_head(-5) == velocity_head(5)


def test_velocity_head_array():
    np.testing.assert_allclose(
        velocity_head([0, 2, 4]),
        np.array([0, 4, 16]) / 19.62,
    )


def test_velocity_head_scaling():
    assert velocity_head(4) == pytest.approx(4 * velocity_head(2))


# Piezometric head


def test_piezometric_head():
    assert piezometric_head(98100, 5, 1000) == pytest.approx(15)


def test_negative_elevation():
    assert piezometric_head(98100, -5, 1000) == pytest.approx(5)


def test_negative_gauge_pressure():
    assert piezometric_head(-9810, 0, 1000) == pytest.approx(-1)


# Total energy head


def test_total_energy_head():
    expected = 10 + 5 + 16 / 19.62

    assert total_energy_head(98100, 4, 5, 1000) == pytest.approx(expected)


def test_stationary_energy_head():
    assert total_energy_head(98100, 0, 5, 1000) == pytest.approx(15)


def test_total_head_broadcasting():
    pressure = np.array([[10000], [20000]])
    velocity = np.array([1, 2, 3])

    result = total_energy_head(
        pressure,
        velocity,
        density=1000,
    )

    assert result.shape == (2, 3)

    expected = pressure / 9810 + velocity**2 / 19.62

    np.testing.assert_allclose(result, expected)


# Dynamic pressure


def test_dynamic_pressure():
    assert dynamic_pressure(10, 1000) == pytest.approx(50000)


def test_zero_dynamic_pressure():
    assert dynamic_pressure(0) == 0


def test_negative_velocity_dynamic_pressure():
    assert dynamic_pressure(-5, 1000) == dynamic_pressure(5, 1000)


def test_dynamic_pressure_array():
    np.testing.assert_allclose(
        dynamic_pressure([1, 2, 3], 1000),
        [500, 2000, 4500],
    )


def test_dynamic_pressure_density_scaling():
    assert dynamic_pressure(5, 2000) == pytest.approx(2 * dynamic_pressure(5, 1000))


# Stagnation pressure


def test_stagnation_pressure():
    assert stagnation_pressure(100000, 10, 1000) == pytest.approx(150000)


def test_stationary_stagnation_pressure():
    assert stagnation_pressure(100000, 0) == pytest.approx(100000)


# Bernoulli pressure


def test_horizontal_bernoulli_pressure():
    assert bernoulli_pressure(150000, 2, 8, density=1000) == pytest.approx(120000)


def test_elevation_pressure_change():
    assert bernoulli_pressure(
        100000,
        2,
        2,
        elevation_1=10,
        elevation_2=0,
        density=1000,
    ) == pytest.approx(198100)


def test_identical_conditions():
    assert bernoulli_pressure(100000, 5, 5, 3, 3, 1000) == pytest.approx(100000)


def test_negative_gauge_pressure_result():
    assert bernoulli_pressure(0, 0, 5, density=1000) == pytest.approx(-12500)


def test_bernoulli_pressure_array():
    np.testing.assert_allclose(
        bernoulli_pressure(
            100000,
            0,
            [0, 2, 4],
            density=1000,
        ),
        [100000, 98000, 92000],
    )


# Bernoulli velocity


def test_bernoulli_velocity():
    assert bernoulli_velocity(
        150000,
        120000,
        2,
        density=1000,
    ) == pytest.approx(8)


def test_gravity_driven_velocity():
    assert bernoulli_velocity(
        0,
        0,
        elevation_1=5,
        elevation_2=0,
    ) == pytest.approx(np.sqrt(2 * 9.81 * 5))


def test_zero_bernoulli_velocity():
    assert bernoulli_velocity(100000, 100000) == 0


def test_impossible_velocity():
    with pytest.raises(ValueError):
        bernoulli_velocity(
            100000,
            200000,
            velocity_1=0,
        )


def test_bernoulli_velocity_array():
    np.testing.assert_allclose(
        bernoulli_velocity(
            100000,
            [100000, 98000, 92000],
            density=1000,
        ),
        [0, 2, 4],
    )


def test_floating_point_cancellation():
    result = bernoulli_velocity(
        pressure_1=0,
        pressure_2=0.5000000000000001,
        velocity_1=1,
        density=1,
    )

    assert result == 0


# Torricelli velocity


def test_torricelli_velocity():
    assert torricelli_velocity(5) == pytest.approx(np.sqrt(98.1))


def test_zero_head():
    assert torricelli_velocity(0) == 0


def test_torricelli_array():
    np.testing.assert_allclose(
        torricelli_velocity([0, 1, 4]),
        np.sqrt(19.62 * np.array([0, 1, 4])),
    )


def test_torricelli_scaling():
    assert torricelli_velocity(4) == pytest.approx(2 * torricelli_velocity(1))


# Ideal discharge


def test_ideal_discharge():
    assert ideal_discharge(0.1, 5) == pytest.approx(0.1 * np.sqrt(98.1))


def test_zero_discharge_head():
    assert ideal_discharge(0.1, 0) == 0


def test_discharge_area_scaling():
    assert ideal_discharge(0.2, 5) == pytest.approx(2 * ideal_discharge(0.1, 5))


def test_discharge_broadcasting():
    area = np.array([[0.1], [0.2]])
    head = np.array([1, 2, 3])

    result = ideal_discharge(area, head)

    assert result.shape == (2, 3)

    np.testing.assert_allclose(
        result,
        area * np.sqrt(19.62 * head),
    )


# Energy residual


def test_zero_bernoulli_residual():
    assert bernoulli_residual(
        150000,
        2,
        120000,
        8,
        density=1000,
    ) == pytest.approx(0, abs=1e-12)


def test_nonzero_bernoulli_residual():
    assert bernoulli_residual(
        98100,
        0,
        0,
        0,
        density=1000,
    ) == pytest.approx(10)


def test_negative_residual():
    assert bernoulli_residual(
        0,
        0,
        98100,
        0,
        density=1000,
    ) == pytest.approx(-10)


# Validation


@pytest.mark.parametrize("gravity", [0, -1, np.nan, np.inf])
def test_invalid_gravity(gravity):
    with pytest.raises(ValueError):
        velocity_head(5, gravity)


@pytest.mark.parametrize("density", [0, -1, np.nan, np.inf])
def test_invalid_density(density):
    with pytest.raises(ValueError):
        dynamic_pressure(5, density)


@pytest.mark.parametrize("head", [-1, np.nan, np.inf])
def test_invalid_head(head):
    with pytest.raises(ValueError):
        torricelli_velocity(head)


@pytest.mark.parametrize("area", [0, -1, np.nan, np.inf])
def test_invalid_area(area):
    with pytest.raises(ValueError):
        ideal_discharge(area, 5)


@pytest.mark.parametrize("velocity", [np.nan, np.inf, -np.inf])
def test_invalid_velocity(velocity):
    with pytest.raises(ValueError):
        velocity_head(velocity)


@pytest.mark.parametrize("pressure", [np.nan, np.inf, -np.inf])
def test_invalid_pressure(pressure):
    with pytest.raises(ValueError):
        stagnation_pressure(pressure, 5)


@pytest.mark.parametrize("elevation", [np.nan, np.inf, -np.inf])
def test_invalid_elevation(elevation):
    with pytest.raises(ValueError):
        total_energy_head(100000, 5, elevation)


# Cross-module validation


def test_dynamic_pressure_head_consistency():
    q = dynamic_pressure(5, 1000)

    assert pressure_head(q, 1000) == pytest.approx(velocity_head(5))


def test_torricelli_bernoulli_consistency():
    assert torricelli_velocity(10) == pytest.approx(
        bernoulli_velocity(
            0,
            0,
            elevation_1=10,
        )
    )


def test_bernoulli_inverse_solution():
    u2 = np.linspace(0, 20, 101)

    p2 = bernoulli_pressure(
        200000,
        5,
        u2,
        elevation_1=3,
        elevation_2=1,
        density=1000,
    )

    recovered = bernoulli_velocity(
        200000,
        p2,
        5,
        elevation_1=3,
        elevation_2=1,
        density=1000,
    )

    np.testing.assert_allclose(
        recovered,
        u2,
        atol=1e-6,
        rtol=1e-10,
    )


def test_pressure_reference_invariance():
    p2_gauge = bernoulli_pressure(150000, 2, 8, density=1000)

    p2_absolute = bernoulli_pressure(251325, 2, 8, density=1000)

    assert p2_absolute - p2_gauge == (pytest.approx(101325))


def test_elevation_datum_invariance():
    p2_a = bernoulli_pressure(150000, 2, 8, 5, 3, 1000)

    p2_b = bernoulli_pressure(150000, 2, 8, 105, 103, 1000)

    assert p2_a == pytest.approx(p2_b)


def test_vectorized_energy_conservation():
    u2 = np.linspace(1, 10, 100)

    p2 = bernoulli_pressure(150000, 2, u2, density=1000)

    residual = bernoulli_residual(
        150000,
        2,
        p2,
        u2,
        density=1000,
    )

    np.testing.assert_allclose(residual, 0, atol=1e-12)
