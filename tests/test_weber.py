import numpy as np
import pytest

from fluidpy.core import weber_number


def test_scalar_weber():
    assert weber_number(
        1000, 0.5, 0.002, 0.072
    ) == pytest.approx(6.944444444444445)


def test_zero_velocity():
    assert weber_number(
        1000, 0, 0.002, 0.072
    ) == 0


def test_negative_velocity():
    assert weber_number(
        1000, -0.5, 0.002, 0.072
    ) == weber_number(
        1000, 0.5, 0.002, 0.072
    )


def test_velocity_array():
    velocities = np.array([0.5, 1, 2])

    expected = np.array([
        6.944444444444445,
        27.77777777777778,
        111.11111111111111,
    ])

    np.testing.assert_allclose(
        weber_number(
            1000, velocities, 0.002, 0.072
        ),
        expected,
    )


def test_length_array():
    lengths = np.array([0.001, 0.002, 0.003])

    expected = 1000 * 0.5**2 * lengths / 0.072

    np.testing.assert_allclose(
        weber_number(
            1000, 0.5, lengths, 0.072
        ),
        expected,
    )


def test_broadcasting():
    velocities = np.array([[1], [2]])
    lengths = np.array([0.001, 0.002, 0.003])

    result = weber_number(
        1000, velocities, lengths, 0.072
    )

    assert result.shape == (2, 3)

    np.testing.assert_allclose(
        result,
        1000 * velocities**2 * lengths / 0.072,
    )


@pytest.mark.parametrize(
    "density", [0, -1, np.nan, np.inf]
)
def test_invalid_density(density):
    with pytest.raises(ValueError):
        weber_number(density, 1, 0.002, 0.072)


@pytest.mark.parametrize(
    "length", [0, -1, np.nan, np.inf]
)
def test_invalid_length(length):
    with pytest.raises(ValueError):
        weber_number(1000, 1, length, 0.072)


@pytest.mark.parametrize(
    "sigma", [0, -1, np.nan, np.inf]
)
def test_invalid_surface_tension(sigma):
    with pytest.raises(ValueError):
        weber_number(1000, 1, 0.002, sigma)


@pytest.mark.parametrize(
    "velocity", [np.nan, np.inf, -np.inf]
)
def test_invalid_velocity(velocity):
    with pytest.raises(ValueError):
        weber_number(1000, velocity, 0.002, 0.072)


def test_velocity_scaling():
    we1 = weber_number(1000, 1, 0.002, 0.072)
    we2 = weber_number(1000, 2, 0.002, 0.072)

    assert we2 == pytest.approx(4 * we1)


def test_surface_tension_scaling():
    we1 = weber_number(1000, 1, 0.002, 0.072)
    we2 = weber_number(1000, 1, 0.002, 0.144)

    assert we2 == pytest.approx(we1 / 2)