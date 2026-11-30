import numpy as np
import pytest

from fluidpy.core import (
    oscillatory_frequency_parameter,
    stokes_boundary_layer_thickness,
)


def test_stokes_thickness():
    assert stokes_boundary_layer_thickness(
        1e-6, np.pi
    ) == pytest.approx(0.001)


def test_period_scaling():
    delta1 = stokes_boundary_layer_thickness(1e-6, 4)
    delta2 = stokes_boundary_layer_thickness(1e-6, 16)

    assert delta2 == pytest.approx(2 * delta1)


def test_array_input():
    np.testing.assert_allclose(
        stokes_boundary_layer_thickness(
            1e-6, np.array([np.pi, 4 * np.pi])
        ),
        [0.001, 0.002],
    )


@pytest.mark.parametrize(
    "viscosity", [0, -1, np.nan, np.inf]
)
def test_invalid_viscosity(viscosity):
    with pytest.raises(ValueError):
        stokes_boundary_layer_thickness(viscosity, 8)


@pytest.mark.parametrize(
    "period", [0, -1, np.nan, np.inf]
)
def test_invalid_period(period):
    with pytest.raises(ValueError):
        stokes_boundary_layer_thickness(1e-6, period)


def test_beta_delta_relationship():
    diameter = 1
    period = 8
    viscosity = 1e-6

    beta = oscillatory_frequency_parameter(
        diameter, period, viscosity
    )

    delta = stokes_boundary_layer_thickness(
        viscosity, period
    )

    assert delta / diameter == pytest.approx(
        1 / np.sqrt(np.pi * beta)
    )