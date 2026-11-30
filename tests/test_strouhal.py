import numpy as np
import pytest

from fluidpy.core import (
    strouhal_number,
    vortex_shedding_frequency,
)


# Strouhal number tests

def test_strouhal_scalar():
    assert strouhal_number(
        0.4, 1, 2
    ) == pytest.approx(0.2)


def test_zero_frequency():
    assert strouhal_number(0, 1, 2) == 0


def test_negative_velocity():
    assert strouhal_number(
        0.4, 1, -2
    ) == pytest.approx(0.2)


def test_frequency_array():
    frequencies = np.array([0.2, 0.4, 0.6])

    np.testing.assert_allclose(
        strouhal_number(frequencies, 1, 2),
        [0.1, 0.2, 0.3],
    )


def test_strouhal_broadcasting():
    frequencies = np.array([[0.2], [0.4]])
    lengths = np.array([1, 2, 3])

    result = strouhal_number(
        frequencies, lengths, 2
    )

    assert result.shape == (2, 3)

    np.testing.assert_allclose(
        result,
        [[0.1, 0.2, 0.3], [0.2, 0.4, 0.6]],
    )


@pytest.mark.parametrize(
    "frequency", [-1, np.nan, np.inf]
)
def test_invalid_frequency(frequency):
    with pytest.raises(ValueError):
        strouhal_number(frequency, 1, 2)


@pytest.mark.parametrize(
    "length", [0, -1, np.nan, np.inf]
)
def test_invalid_length(length):
    with pytest.raises(ValueError):
        strouhal_number(0.4, length, 2)


@pytest.mark.parametrize(
    "velocity", [0, np.nan, np.inf, -np.inf]
)
def test_invalid_velocity(velocity):
    with pytest.raises(ValueError):
        strouhal_number(0.4, 1, velocity)


# Vortex shedding frequency tests

def test_shedding_frequency():
    assert vortex_shedding_frequency(
        0.2, 2, 1
    ) == pytest.approx(0.4)


def test_zero_velocity_shedding():
    assert vortex_shedding_frequency(
        0.2, 0, 1
    ) == 0


def test_zero_strouhal():
    assert vortex_shedding_frequency(
        0, 2, 1
    ) == 0


def test_negative_velocity_shedding():
    assert vortex_shedding_frequency(
        0.2, -2, 1
    ) == pytest.approx(0.4)


def test_shedding_array():
    velocities = np.array([1, 2, 3])

    np.testing.assert_allclose(
        vortex_shedding_frequency(
            0.2, velocities, 1
        ),
        [0.2, 0.4, 0.6],
    )


@pytest.mark.parametrize(
    "strouhal", [-1, np.nan, np.inf]
)
def test_invalid_strouhal(strouhal):
    with pytest.raises(ValueError):
        vortex_shedding_frequency(
            strouhal, 2, 1
        )


@pytest.mark.parametrize(
    "length", [0, -1, np.nan, np.inf]
)
def test_invalid_shedding_length(length):
    with pytest.raises(ValueError):
        vortex_shedding_frequency(
            0.2, 2, length
        )


@pytest.mark.parametrize(
    "velocity", [np.nan, np.inf, -np.inf]
)
def test_invalid_shedding_velocity(velocity):
    with pytest.raises(ValueError):
        vortex_shedding_frequency(
            0.2, velocity, 1
        )


# Mathematical cross-validation

def test_inverse_relationship():
    original_st = 0.2

    frequency = vortex_shedding_frequency(
        original_st, 3, 1.5
    )

    calculated_st = strouhal_number(
        frequency, 1.5, 3
    )

    assert calculated_st == pytest.approx(original_st)


def test_velocity_scaling():
    f1 = vortex_shedding_frequency(0.2, 1, 1)
    f2 = vortex_shedding_frequency(0.2, 2, 1)

    assert f2 == pytest.approx(2 * f1)


def test_diameter_scaling():
    f1 = vortex_shedding_frequency(0.2, 2, 1)
    f2 = vortex_shedding_frequency(0.2, 2, 2)

    assert f2 == pytest.approx(f1 / 2)