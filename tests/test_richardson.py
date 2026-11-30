import numpy as np
import pytest

from fluidpy.core import (
    richardson_number,
    gradient_richardson_number,
)


# Bulk Richardson number tests

def test_bulk_scalar():
    assert richardson_number(
        0.5, 1, 0.25
    ) == pytest.approx(1.0)


def test_bulk_array():
    velocity = np.array([0.5, 1, 2])

    expected = np.array([1, 0.25, 0.0625])

    np.testing.assert_allclose(
        richardson_number(velocity, 1, 0.25),
        expected
    )


def test_bulk_neutral():
    assert richardson_number(1, 1, 0) == 0


def test_bulk_negative_buoyancy():
    assert richardson_number(
        1, 1, -0.25
    ) == pytest.approx(-0.25)


def test_bulk_negative_velocity():
    assert richardson_number(
        -1, 1, 0.25
    ) == pytest.approx(0.25)


@pytest.mark.parametrize(
    "velocity", [0, np.nan, np.inf]
)
def test_invalid_velocity(velocity):
    with pytest.raises(ValueError):
        richardson_number(velocity, 1, 0.25)


@pytest.mark.parametrize(
    "length", [0, -1, np.nan, np.inf]
)
def test_invalid_length(length):
    with pytest.raises(ValueError):
        richardson_number(1, length, 0.25)


@pytest.mark.parametrize(
    "gravity", [np.nan, np.inf]
)
def test_invalid_reduced_gravity(gravity):
    with pytest.raises(ValueError):
        richardson_number(1, 1, gravity)


# Gradient Richardson number tests

def test_gradient_stable():
    result = gradient_richardson_number(
        density_gradient=-1,
        velocity_gradient=0.1
    )

    assert result == pytest.approx(0.981)


def test_gradient_unstable():
    result = gradient_richardson_number(
        density_gradient=1,
        velocity_gradient=0.1
    )

    assert result == pytest.approx(-0.981)


def test_gradient_neutral():
    assert gradient_richardson_number(
        0, 0.1
    ) == 0


def test_gradient_array():
    density_gradient = np.array([-1, 0, 1])

    np.testing.assert_allclose(
        gradient_richardson_number(
            density_gradient, 0.1
        ),
        [0.981, 0, -0.981]
    )


@pytest.mark.parametrize(
    "shear", [0, np.nan, np.inf]
)
def test_invalid_shear(shear):
    with pytest.raises(ValueError):
        gradient_richardson_number(-1, shear)


@pytest.mark.parametrize(
    "density", [0, -1, np.nan, np.inf]
)
def test_invalid_reference_density(density):
    with pytest.raises(ValueError):
        gradient_richardson_number(
            -1, 0.1, density
        )


@pytest.mark.parametrize(
    "gravity", [0, -1, np.nan, np.inf]
)
def test_invalid_gravity(gravity):
    with pytest.raises(ValueError):
        gradient_richardson_number(
            -1, 0.1, gravity=gravity
        )


@pytest.mark.parametrize(
    "gradient", [np.nan, np.inf]
)
def test_invalid_density_gradient(gradient):
    with pytest.raises(ValueError):
        gradient_richardson_number(
            gradient, 0.1
        )