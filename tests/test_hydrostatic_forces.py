import numpy as np
import pytest

from fluidmec.core import (
    buoyancy_force,
    centre_of_pressure,
    circular_gate_centre_of_pressure,
    circular_gate_force,
    hydrostatic_force,
    hydrostatic_moment,
    hydrostatic_pressure,
    integrated_centre_of_pressure,
    integrated_pressure_force,
    rectangular_gate_centre_of_pressure,
    rectangular_gate_force,
)

# General hydrostatic force


def test_hydrostatic_force():
    assert hydrostatic_force(6, 1.5, 1000) == pytest.approx(88290)


def test_zero_depth_force():
    assert hydrostatic_force(6, 0) == 0


def test_force_array():
    np.testing.assert_allclose(
        hydrostatic_force(2, [1, 2, 3], 1000),
        [19620, 39240, 58860],
    )


def test_force_broadcasting():
    area = np.array([[1], [2], [3]])
    depth = np.array([1, 2])

    result = hydrostatic_force(area, depth, 1000)

    assert result.shape == (3, 2)


# Centre of pressure


def test_vertical_centre_of_pressure():
    assert centre_of_pressure(6, 1.5, 4.5) == pytest.approx(2)


def test_horizontal_centre_of_pressure():
    assert centre_of_pressure(6, 1.5, 4.5, angle=0) == pytest.approx(1.5)


def test_inclined_centre_of_pressure():
    assert centre_of_pressure(6, 1.5, 4.5, angle=30) == pytest.approx(1.625)


def test_cp_below_centroid():
    assert centre_of_pressure(6, 1.5, 4.5) > 1.5


# Rectangular gate


def test_rectangular_gate_force():
    assert rectangular_gate_force(2, 3, density=1000) == pytest.approx(88290)


def test_rectangular_gate_cp():
    assert rectangular_gate_centre_of_pressure(2, 3) == pytest.approx(2)


def test_deep_rectangular_gate():
    assert rectangular_gate_force(
        2,
        3,
        top_depth=1,
        density=1000,
    ) == pytest.approx(147150)


def test_inclined_rectangular_gate():
    assert rectangular_gate_force(
        2,
        3,
        angle=30,
        density=1000,
    ) == pytest.approx(44145)


def test_inclined_rectangular_gate_cp():
    assert rectangular_gate_centre_of_pressure(2, 3, angle=30) == pytest.approx(1)


def test_horizontal_gate():
    assert rectangular_gate_force(
        2,
        3,
        top_depth=2,
        angle=0,
        density=1000,
    ) == pytest.approx(117720)


def test_rectangular_gate_array():
    np.testing.assert_allclose(
        rectangular_gate_force(2, [1, 2, 3], density=1000),
        [9810, 39240, 88290],
    )


# Circular gate


def test_circular_gate_force():
    expected = 1000 * 9.81 * 2 * np.pi

    assert circular_gate_force(1, 2, density=1000) == pytest.approx(expected)


def test_circular_gate_cp():
    assert circular_gate_centre_of_pressure(1, 2) == pytest.approx(2.125)


def test_horizontal_circular_gate_cp():
    assert circular_gate_centre_of_pressure(1, 2, angle=0) == pytest.approx(2)


def test_partially_submerged_circle():
    with pytest.raises(ValueError):
        circular_gate_force(1, 0.5)


def test_circular_gate_angle_array():
    result = circular_gate_force(
        1,
        2,
        angle=[0, 30, 90],
        density=1000,
    )

    assert result.shape == (3,)

    np.testing.assert_allclose(
        result,
        np.full(3, 19620 * np.pi),
    )


# Hydrostatic moment


def test_hydrostatic_moment():
    assert hydrostatic_moment(88290, 2) == pytest.approx(176580)


def test_negative_moment():
    assert hydrostatic_moment(100, -2) == pytest.approx(-200)


def test_zero_moment():
    assert hydrostatic_moment(100, 0) == 0


# Numerical integration


def test_uniform_pressure_integration():
    assert integrated_pressure_force(
        [0, 1, 2],
        [1000, 1000, 1000],
        width=2,
    ) == pytest.approx(4000)


def test_uniform_pressure_cp():
    assert integrated_centre_of_pressure(
        [0, 1, 2],
        [1000, 1000, 1000],
        width=2,
    ) == pytest.approx(1)


def test_linear_pressure_integration():
    depth = np.linspace(0, 3, 101)

    pressure = hydrostatic_pressure(depth, 1000)

    assert integrated_pressure_force(depth, pressure, 2) == pytest.approx(88290)


def test_linear_pressure_cp():
    depth = np.linspace(0, 3, 1001)

    pressure = hydrostatic_pressure(depth, 1000)

    assert integrated_centre_of_pressure(depth, pressure, 2) == pytest.approx(
        2, abs=1e-5
    )


def test_variable_width():
    coordinate = np.linspace(0, 2, 101)

    pressure = np.full_like(coordinate, 1000)

    width = coordinate

    assert integrated_pressure_force(coordinate, pressure, width) == pytest.approx(2000)


def test_nonuniform_spacing():
    depth = np.array([0, 0.1, 0.5, 2, 3])

    pressure = hydrostatic_pressure(depth, 1000)

    assert integrated_pressure_force(depth, pressure, 2) == pytest.approx(88290)


def test_zero_pressure_cp():
    with pytest.raises(ValueError):
        integrated_centre_of_pressure(
            [0, 1, 2],
            [0, 0, 0],
        )


def test_numerical_convergence():
    coarse = np.linspace(0, 3, 11)
    fine = np.linspace(0, 3, 21)

    cp_coarse = integrated_centre_of_pressure(
        coarse,
        hydrostatic_pressure(coarse, 1000),
        2,
    )

    cp_fine = integrated_centre_of_pressure(
        fine,
        hydrostatic_pressure(fine, 1000),
        2,
    )

    error_coarse = abs(cp_coarse - 2)
    error_fine = abs(cp_fine - 2)

    assert error_coarse / error_fine == (pytest.approx(4))


# Buoyancy


def test_buoyancy_force():
    assert buoyancy_force(1, 1000) == pytest.approx(9810)


def test_zero_displaced_volume():
    assert buoyancy_force(0) == 0


def test_buoyancy_array():
    np.testing.assert_allclose(
        buoyancy_force([0, 1, 2], 1000),
        [0, 9810, 19620],
    )


# Validation


@pytest.mark.parametrize("area", [0, -1, np.nan, np.inf])
def test_invalid_area(area):
    with pytest.raises(ValueError):
        hydrostatic_force(area, 2)


@pytest.mark.parametrize("angle", [-1, 91, np.nan, np.inf])
def test_invalid_angle(angle):
    with pytest.raises(ValueError):
        rectangular_gate_force(2, 3, angle=angle)


@pytest.mark.parametrize("depth", [-1, np.nan, np.inf])
def test_invalid_depth(depth):
    with pytest.raises(ValueError):
        hydrostatic_force(2, depth)


@pytest.mark.parametrize("volume", [-1, np.nan, np.inf])
def test_invalid_volume(volume):
    with pytest.raises(ValueError):
        buoyancy_force(volume)


@pytest.mark.parametrize("radius", [0, -1, np.nan, np.inf])
def test_invalid_radius(radius):
    with pytest.raises(ValueError):
        circular_gate_force(radius, 2)


@pytest.mark.parametrize(
    "coordinate, pressure",
    [
        ([0, 1], [1000]),
        ([0, 0], [1000, 1000]),
        ([1, 0], [1000, 1000]),
        ([0], [1000]),
        ([], []),
        ([0, 1], [1000, -1000]),
        ([0, 1], [1000, np.nan]),
    ],
)
def test_invalid_pressure_profile(coordinate, pressure):
    with pytest.raises(ValueError):
        integrated_pressure_force(coordinate, pressure)


def test_invalid_width_shape():
    with pytest.raises(ValueError):
        integrated_pressure_force(
            [0, 1, 2],
            [1000, 2000, 3000],
            width=[1, 2],
        )


def test_zero_centroid_depth_cp():
    with pytest.raises(ValueError):
        centre_of_pressure(2, 0, 1)


def test_negative_second_moment():
    with pytest.raises(ValueError):
        centre_of_pressure(2, 1, -1)


# Cross-module consistency


def test_force_pressure_consistency():
    pressure = hydrostatic_pressure(1.5, 1000)

    assert hydrostatic_force(6, 1.5, 1000) == pytest.approx(pressure * 6)
