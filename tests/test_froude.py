import numpy as np
import pytest

from fluidpy.core import froude_number


def test_scalar_froude():
    assert froude_number(3, 2) == pytest.approx(
        3 / np.sqrt(9.81 * 2)
    )


def test_zero_velocity():
    assert froude_number(0, 2) == 0


def test_negative_velocity():
    assert froude_number(-3, 2) == froude_number(3, 2)


def test_critical_flow():
    depth = 2
    velocity = np.sqrt(9.81 * depth)

    assert froude_number(velocity, depth) == pytest.approx(1)


def test_array_input():
    velocities = np.array([1, 2, 3, 4])
    expected = velocities / np.sqrt(9.81 * 2)

    np.testing.assert_allclose(
        froude_number(velocities, 2),
        expected
    )


def test_array_depth():
    depths = np.array([1, 2, 3])

    np.testing.assert_allclose(
        froude_number(3, depths),
        3 / np.sqrt(9.81 * depths)
    )


@pytest.mark.parametrize("length", [0, -1, np.nan, np.inf])
def test_invalid_length(length):
    with pytest.raises(ValueError):
        froude_number(3, length)


@pytest.mark.parametrize("gravity", [0, -9.81, np.nan, np.inf])
def test_invalid_gravity(gravity):
    with pytest.raises(ValueError):
        froude_number(3, 2, gravity)


@pytest.mark.parametrize("velocity", [np.nan, np.inf, -np.inf])
def test_invalid_velocity(velocity):
    with pytest.raises(ValueError):
        froude_number(velocity, 2)