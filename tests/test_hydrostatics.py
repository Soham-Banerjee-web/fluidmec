import numpy as np
import pytest

from fluidpy.core import (
    hydrostatic_pressure,
    absolute_pressure,
    pressure_head,
    hydrostatic_depth,
    pressure_difference,
    stratified_pressure,
)


# Gauge pressure


def test_hydrostatic_pressure():
    assert hydrostatic_pressure(10, 1000) == pytest.approx(98100)


def test_surface_gauge_pressure():
    assert hydrostatic_pressure(0) == 0


def test_pressure_array():
    np.testing.assert_allclose(
        hydrostatic_pressure([0, 1, 2, 3], 1000),
        [0, 9810, 19620, 29430],
    )


def test_density_array():
    np.testing.assert_allclose(
        hydrostatic_pressure(10, [1000, 1025]),
        [98100, 100552.5],
    )


def test_pressure_broadcasting():
    depth = np.array([[1], [2], [3]])
    density = np.array([1000, 1025])

    result = hydrostatic_pressure(depth, density)

    assert result.shape == (3, 2)

    np.testing.assert_allclose(
        result,
        depth * density * 9.81,
    )


# Absolute pressure


def test_absolute_pressure():
    assert absolute_pressure(10, 1000) == pytest.approx(199425)


def test_absolute_surface_pressure():
    assert absolute_pressure(0) == 101325


def test_custom_surface_pressure():
    assert absolute_pressure(10, 1000, 200000) == pytest.approx(298100)


# Pressure head


def test_pressure_head():
    assert pressure_head(98100, 1000) == pytest.approx(10)


def test_negative_pressure_head():
    assert pressure_head(-9810, 1000) == pytest.approx(-1)


def test_pressure_head_inverse():
    depth = np.array([0, 1, 5, 10])

    pressure = hydrostatic_pressure(depth, 1025)

    np.testing.assert_allclose(
        pressure_head(pressure, 1025),
        depth,
    )


# Hydrostatic depth


def test_hydrostatic_depth():
    assert hydrostatic_depth(199425, 1000) == pytest.approx(10)


def test_depth_inverse():
    depth = np.array([0, 10, 100])

    pressure = absolute_pressure(depth, 1025)

    np.testing.assert_allclose(
        hydrostatic_depth(pressure, 1025),
        depth,
    )


def test_pressure_below_surface():
    with pytest.raises(ValueError):
        hydrostatic_depth(50000)


# Pressure difference


def test_pressure_difference():
    assert pressure_difference(2, 5, 1000) == pytest.approx(29430)


def test_negative_pressure_difference():
    assert pressure_difference(5, 2, 1000) == pytest.approx(-29430)


def test_equal_depths():
    assert pressure_difference(5, 5, 1000) == 0


# Stratified pressure


def test_uniform_density_integration():
    depth = np.linspace(0, 100, 101)
    density = np.full_like(depth, 1025)

    numerical = stratified_pressure(depth, density)

    analytical = hydrostatic_pressure(depth, 1025)

    np.testing.assert_allclose(numerical, analytical)


def test_linear_density_profile():
    depth = np.linspace(0, 10, 101)

    rho0 = 1000
    gradient = 2

    density = rho0 + gradient * depth

    numerical = stratified_pressure(depth, density)

    analytical = 9.81 * (rho0 * depth + 0.5 * gradient * depth**2)

    np.testing.assert_allclose(numerical, analytical)


def test_nonuniform_depth_spacing():
    depth = np.array([0, 1, 3, 7, 10])
    density = 1000 + 2 * depth

    expected = 9.81 * (1000 * depth + depth**2)

    np.testing.assert_allclose(
        stratified_pressure(depth, density),
        expected,
    )


def test_stratified_surface_pressure():
    result = stratified_pressure(
        [0, 1],
        [1000, 1000],
        surface_pressure=101325,
    )

    np.testing.assert_allclose(
        result,
        [101325, 111135],
    )


def test_stratified_pressure_increases():
    result = stratified_pressure(
        [0, 1, 2, 3],
        [1000, 1005, 1010, 1020],
    )

    assert np.all(np.diff(result) > 0)


# Input validation


@pytest.mark.parametrize("depth", [-1, np.nan, np.inf])
def test_invalid_depth(depth):
    with pytest.raises(ValueError):
        hydrostatic_pressure(depth)


@pytest.mark.parametrize("density", [0, -1, np.nan, np.inf])
def test_invalid_density(density):
    with pytest.raises(ValueError):
        hydrostatic_pressure(10, density)


@pytest.mark.parametrize("gravity", [0, -1, np.nan, np.inf])
def test_invalid_gravity(gravity):
    with pytest.raises(ValueError):
        hydrostatic_pressure(10, gravity=gravity)


@pytest.mark.parametrize("pressure", [-1, np.nan, np.inf])
def test_invalid_surface_pressure(pressure):
    with pytest.raises(ValueError):
        absolute_pressure(10, surface_pressure=pressure)


@pytest.mark.parametrize(
    "depth, density",
    [
        ([0, 1], [1000]),
        ([0, 2, 1], [1000, 1000, 1000]),
        ([0, 1, 1], [1000, 1000, 1000]),
        ([1, 2], [1000, 1000]),
        ([0], [1000]),
        ([], []),
        ([0, 1], [1000, -1]),
        ([[0, 1]], [[1000, 1000]]),
    ],
)
def test_invalid_stratified_inputs(depth, density):
    with pytest.raises(ValueError):
        stratified_pressure(depth, density)


def test_stratified_invalid_gravity_shape():
    with pytest.raises(ValueError):
        stratified_pressure(
            [0, 1],
            [1000, 1000],
            gravity=[9.81, 9.81],
        )


def test_stratified_invalid_surface_shape():
    with pytest.raises(ValueError):
        stratified_pressure(
            [0, 1],
            [1000, 1000],
            surface_pressure=[0, 0],
        )
