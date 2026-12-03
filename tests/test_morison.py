"""Verification tests for Morison hydrodynamic loading."""

import numpy as np
import pytest

from fluidmec.hydrodynamics import (
    drag_force_per_unit_length,
    inertia_force_per_unit_length,
    morison_force_components,
    morison_force_per_unit_length,
)


@pytest.mark.parametrize("velocity", [-5, -2, -1, 0, 1, 2, 5])
@pytest.mark.parametrize("diameter", [0.1, 1.0, 4.0])
@pytest.mark.parametrize("density", [1000.0, 1025.0])
def test_drag_analytical(velocity, diameter, density):
    expected = 0.5 * density * diameter * velocity * abs(velocity)

    result = drag_force_per_unit_length(velocity, diameter, 1.0, density)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize("acceleration", [-3, -1, 0, 1, 3])
@pytest.mark.parametrize("diameter", [0.1, 1.0, 4.0])
@pytest.mark.parametrize("coefficient", [0.0, 1.0, 2.0])
def test_inertia_analytical(acceleration, diameter, coefficient):
    expected = 1025.0 * coefficient * np.pi * diameter**2 / 4 * acceleration

    result = inertia_force_per_unit_length(acceleration, diameter, coefficient)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize("velocity", [-3, -1, 0, 1, 3])
@pytest.mark.parametrize("acceleration", [-2, 0, 2])
def test_combined_force(velocity, acceleration):
    expected = (
        0.5 * 1025.0 * 4.0 * velocity * abs(velocity)
        + 1025.0 * 2.0 * 4.0 * np.pi * acceleration
    )

    result = morison_force_per_unit_length(velocity, acceleration, 4.0)

    assert result == pytest.approx(expected)


def test_steady_current():
    result = morison_force_per_unit_length(
        velocity=2.0,
        acceleration=0.0,
        diameter=4.0,
    )

    assert result == pytest.approx(8200.0)


def test_pure_inertia():
    result = morison_force_per_unit_length(
        velocity=0.0,
        acceleration=1.0,
        diameter=4.0,
    )

    assert result == pytest.approx(8200.0 * np.pi)


def test_zero_flow():
    assert morison_force_per_unit_length(0.0, 0.0, 4.0) == 0.0


def test_drag_direction():
    positive = drag_force_per_unit_length(2.0, 4.0)
    negative = drag_force_per_unit_length(-2.0, 4.0)

    assert positive == -negative


def test_inertia_direction():
    positive = inertia_force_per_unit_length(1.0, 4.0)
    negative = inertia_force_per_unit_length(-1.0, 4.0)

    assert positive == -negative


def test_drag_quadratic_scaling():
    first = drag_force_per_unit_length(1.0, 4.0)
    second = drag_force_per_unit_length(2.0, 4.0)

    assert second == pytest.approx(4 * first)


def test_inertia_diameter_scaling():
    first = inertia_force_per_unit_length(1.0, 1.0)
    second = inertia_force_per_unit_length(1.0, 2.0)

    assert second == pytest.approx(4 * first)


def test_array_input():
    velocity = np.array([-2.0, 0.0, 2.0])

    result = drag_force_per_unit_length(velocity, 4.0)

    np.testing.assert_allclose(result, [-8200.0, 0.0, 8200.0])


def test_components():
    drag, inertia, total = morison_force_components(2.0, 1.0, 4.0)

    assert drag == pytest.approx(8200.0)
    assert inertia == pytest.approx(8200.0 * np.pi)
    assert total == pytest.approx(drag + inertia)


def test_components_broadcasting():
    drag, inertia, total = morison_force_components(
        np.array([-2.0, 0.0, 2.0]),
        1.0,
        4.0,
    )

    assert drag.shape == (3,)
    assert inertia.shape == (3,)
    assert total.shape == (3,)

    np.testing.assert_allclose(total, drag + inertia)


def test_scalar_output():
    assert isinstance(
        morison_force_per_unit_length(2.0, 1.0, 4.0),
        float,
    )


@pytest.mark.parametrize("diameter", [0.0, -1.0])
def test_invalid_diameter(diameter):
    with pytest.raises(ValueError):
        morison_force_per_unit_length(2.0, 1.0, diameter)


@pytest.mark.parametrize("density", [0.0, -1000.0])
def test_invalid_density(density):
    with pytest.raises(ValueError):
        morison_force_per_unit_length(2.0, 1.0, 4.0, density=density)


def test_invalid_drag_coefficient():
    with pytest.raises(ValueError):
        drag_force_per_unit_length(2.0, 4.0, -1.0)


def test_invalid_inertia_coefficient():
    with pytest.raises(ValueError):
        inertia_force_per_unit_length(1.0, 4.0, -1.0)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_invalid_velocity(value):
    with pytest.raises(ValueError):
        drag_force_per_unit_length(value, 4.0)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_invalid_acceleration(value):
    with pytest.raises(ValueError):
        inertia_force_per_unit_length(value, 4.0)
