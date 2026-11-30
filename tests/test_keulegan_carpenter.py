import numpy as np
import pytest

from fluidpy.core import (
    keulegan_carpenter_number,
    oscillatory_frequency_parameter,
    strouhal_number,
)


# Keulegan-Carpenter number tests

def test_kc_scalar():
    assert keulegan_carpenter_number(
        1.5, 8, 1
    ) == pytest.approx(12)


def test_kc_zero_velocity():
    assert keulegan_carpenter_number(0, 8, 1) == 0


def test_kc_negative_velocity():
    assert keulegan_carpenter_number(
        -1.5, 8, 1
    ) == pytest.approx(12)


def test_kc_velocity_array():
    np.testing.assert_allclose(
        keulegan_carpenter_number(
            np.array([1, 2, 3]), 8, 1
        ),
        [8, 16, 24],
    )


def test_kc_broadcasting():
    velocities = np.array([[1], [2]])
    periods = np.array([4, 8, 12])

    result = keulegan_carpenter_number(
        velocities, periods, 1
    )

    assert result.shape == (2, 3)

    np.testing.assert_allclose(
        result,
        [[4, 8, 12], [8, 16, 24]],
    )


@pytest.mark.parametrize(
    "period", [0, -1, np.nan, np.inf]
)
def test_invalid_period(period):
    with pytest.raises(ValueError):
        keulegan_carpenter_number(1, period, 1)


@pytest.mark.parametrize(
    "length", [0, -1, np.nan, np.inf]
)
def test_invalid_length(length):
    with pytest.raises(ValueError):
        keulegan_carpenter_number(1, 8, length)


@pytest.mark.parametrize(
    "velocity", [np.nan, np.inf, -np.inf]
)
def test_invalid_velocity(velocity):
    with pytest.raises(ValueError):
        keulegan_carpenter_number(velocity, 8, 1)


# Frequency parameter tests

def test_beta_scalar():
    assert oscillatory_frequency_parameter(
        1, 10, 1e-6
    ) == pytest.approx(100000)


def test_beta_array():
    np.testing.assert_allclose(
        oscillatory_frequency_parameter(
            np.array([1, 2, 3]), 10, 1e-6
        ),
        [100000, 400000, 900000],
    )


@pytest.mark.parametrize(
    "length", [0, -1, np.nan, np.inf]
)
def test_beta_invalid_length(length):
    with pytest.raises(ValueError):
        oscillatory_frequency_parameter(
            length, 10, 1e-6
        )


@pytest.mark.parametrize(
    "period", [0, -1, np.nan, np.inf]
)
def test_beta_invalid_period(period):
    with pytest.raises(ValueError):
        oscillatory_frequency_parameter(
            1, period, 1e-6
        )


@pytest.mark.parametrize(
    "viscosity", [0, -1, np.nan, np.inf]
)
def test_beta_invalid_viscosity(viscosity):
    with pytest.raises(ValueError):
        oscillatory_frequency_parameter(
            1, 10, viscosity
        )


# Mathematical cross-validation

def test_kc_strouhal_relationship():
    velocity = 2
    period = 8
    length = 1

    kc = keulegan_carpenter_number(
        velocity, period, length
    )

    st = strouhal_number(
        1 / period, length, velocity
    )

    assert kc * st == pytest.approx(1)


def test_beta_reynolds_relationship():
    velocity = 2
    length = 1
    period = 8
    viscosity = 1e-6

    reynolds = velocity * length / viscosity

    kc = keulegan_carpenter_number(
        velocity, period, length
    )

    beta = oscillatory_frequency_parameter(
        length, period, viscosity
    )

    assert beta == pytest.approx(reynolds / kc)


def test_kc_velocity_scaling():
    kc1 = keulegan_carpenter_number(1, 8, 1)
    kc2 = keulegan_carpenter_number(2, 8, 1)

    assert kc2 == pytest.approx(2 * kc1)


def test_beta_length_scaling():
    beta1 = oscillatory_frequency_parameter(
        1, 8, 1e-6
    )

    beta2 = oscillatory_frequency_parameter(
        2, 8, 1e-6
    )

    assert beta2 == pytest.approx(4 * beta1)