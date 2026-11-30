import numpy as np
import pytest

from fluidpy.core import (
    reynolds_number,
    keulegan_carpenter_number,
    oscillatory_frequency_parameter,
)


def test_reynolds_scalar():
    result = reynolds_number(2, 0.5, 1e-6)

    assert result == pytest.approx(1e6)
    assert isinstance(result, float)


def test_zero_velocity():
    assert reynolds_number(0, 1, 1e-6) == 0


def test_negative_velocity():
    assert reynolds_number(
        -2, 1, 1e-6
    ) == pytest.approx(2e6)


def test_velocity_array():
    np.testing.assert_allclose(
        reynolds_number(
            np.array([1, 2, 3]), 1, 1e-6
        ),
        [1e6, 2e6, 3e6],
    )


def test_length_array():
    np.testing.assert_allclose(
        reynolds_number(
            1, np.array([0.1, 0.2, 0.3]), 1e-6
        ),
        [1e5, 2e5, 3e5],
    )


def test_viscosity_array():
    np.testing.assert_allclose(
        reynolds_number(
            1, 1, np.array([1e-6, 2e-6, 4e-6])
        ),
        [1e6, 5e5, 2.5e5],
    )


def test_list_input():
    np.testing.assert_allclose(
        reynolds_number([1, 2, 3], 1, 1e-6),
        [1e6, 2e6, 3e6],
    )


def test_broadcasting():
    velocity = np.array([[1], [2], [3]])
    length = np.array([0.1, 0.2, 0.3])

    result = reynolds_number(
        velocity, length, 1e-6
    )

    expected = np.array([
        [1e5, 2e5, 3e5],
        [2e5, 4e5, 6e5],
        [3e5, 6e5, 9e5],
    ])

    assert result.shape == (3, 3)

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "velocity", [np.nan, np.inf, -np.inf]
)
def test_invalid_velocity(velocity):
    with pytest.raises(ValueError):
        reynolds_number(velocity, 1, 1e-6)


@pytest.mark.parametrize(
    "length", [0, -1, np.nan, np.inf]
)
def test_invalid_length(length):
    with pytest.raises(ValueError):
        reynolds_number(1, length, 1e-6)


@pytest.mark.parametrize(
    "viscosity", [0, -1, np.nan, np.inf]
)
def test_invalid_viscosity(viscosity):
    with pytest.raises(ValueError):
        reynolds_number(1, 1, viscosity)


def test_invalid_array_element():
    with pytest.raises(ValueError):
        reynolds_number(
            [1, 2, np.nan], 1, 1e-6
        )


def test_incompatible_shapes():
    with pytest.raises(ValueError):
        reynolds_number(
            np.ones(3),
            np.ones(4),
            1e-6,
        )


def test_velocity_scaling():
    re1 = reynolds_number(1, 1, 1e-6)
    re2 = reynolds_number(2, 1, 1e-6)

    assert re2 == pytest.approx(2 * re1)


def test_viscosity_scaling():
    re1 = reynolds_number(1, 1, 1e-6)
    re2 = reynolds_number(1, 1, 2e-6)

    assert re2 == pytest.approx(re1 / 2)


def test_reynolds_kc_beta_relationship():
    velocity = np.array([0.5, 1, 2, 3])
    length = 1
    period = 8
    viscosity = 1e-6

    re = reynolds_number(
        velocity, length, viscosity
    )

    kc = keulegan_carpenter_number(
        velocity, period, length
    )

    beta = oscillatory_frequency_parameter(
        length, period, viscosity
    )

    np.testing.assert_allclose(re, kc * beta)