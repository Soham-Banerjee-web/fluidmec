import numpy as np
import pytest

from fluidpy.core import (
    relative_roughness,
    laminar_friction_factor,
    haaland_friction_factor,
    swamee_jain_friction_factor,
    colebrook_friction_factor,
    darcy_friction_factor,
    darcy_head_loss,
    minor_head_loss,
    pressure_loss,
    extended_bernoulli_head,
    pump_power,
    reynolds_number,
    circular_area,
    volumetric_flow_rate,
)


# Relative roughness


def test_relative_roughness():
    assert relative_roughness(0.0002, 0.2) == pytest.approx(0.001)


def test_smooth_pipe():
    assert relative_roughness(0, 1) == 0


def test_relative_roughness_array():
    np.testing.assert_allclose(
        relative_roughness([0, 0.001, 0.002], 0.2),
        [0, 0.005, 0.01],
    )


# Laminar friction factor


@pytest.mark.parametrize(
    "re,expected",
    [
        (100, 0.64),
        (500, 0.128),
        (1000, 0.064),
        (2000, 0.032),
    ],
)
def test_laminar_friction(re, expected):
    assert laminar_friction_factor(re) == pytest.approx(expected)


def test_laminar_vectorization():
    re = np.array([100, 500, 1000])

    np.testing.assert_allclose(
        laminar_friction_factor(re),
        64 / re,
    )


def test_laminar_regime_rejection():
    with pytest.raises(ValueError):
        laminar_friction_factor(2300)


# Explicit turbulent correlations


def test_haaland_reference():
    assert haaland_friction_factor(100000, 0.001) == pytest.approx(0.021966, rel=1e-4)


def test_swamee_jain_reference():
    assert swamee_jain_friction_factor(100000, 0.001) == pytest.approx(
        0.022342, rel=1e-4
    )


@pytest.mark.parametrize(
    "solver",
    [
        haaland_friction_factor,
        swamee_jain_friction_factor,
        colebrook_friction_factor,
    ],
)
def test_roughness_increases_friction(solver):
    assert solver(100000, 0.01) > solver(100000, 0.001)


@pytest.mark.parametrize(
    "solver",
    [
        haaland_friction_factor,
        swamee_jain_friction_factor,
        colebrook_friction_factor,
    ],
)
def test_turbulent_regime_rejection(solver):
    with pytest.raises(ValueError):
        solver(1000, 0.001)


def test_swamee_jain_lower_limit():
    with pytest.raises(ValueError):
        swamee_jain_friction_factor(4500, 0.001)


# Colebrook numerical solver


def test_colebrook_reference():
    assert colebrook_friction_factor(100000, 0.001) == pytest.approx(
        0.0221745359, rel=1e-8
    )


@pytest.mark.parametrize("re", [4000, 10000, 100000, 1000000])
@pytest.mark.parametrize("roughness", [0, 0.0001, 0.001, 0.01, 0.05])
def test_colebrook_equation_residual(re, roughness):
    f = colebrook_friction_factor(re, roughness)

    x = 1 / np.sqrt(f)

    residual = x + 2 * np.log10(roughness / 3.7 + 2.51 * x / re)

    assert abs(residual) < 1e-8


def test_colebrook_array():
    re = np.array([1e4, 1e5, 1e6])

    result = colebrook_friction_factor(re, 0.001)

    expected = [colebrook_friction_factor(value, 0.001) for value in re]

    np.testing.assert_allclose(result, expected)


def test_colebrook_broadcasting():
    re = np.array([[1e4], [1e5]])
    roughness = np.array([0, 0.001, 0.01])

    result = colebrook_friction_factor(re, roughness)

    assert result.shape == (2, 3)


def test_colebrook_nonconvergence():
    with pytest.raises(RuntimeError):
        colebrook_friction_factor(
            100000,
            0.001,
            tolerance=1e-15,
            max_iterations=1,
        )


def test_colebrook_invalid_tolerance_shape():
    with pytest.raises(ValueError):
        colebrook_friction_factor(
            100000,
            tolerance=[1e-8, 1e-10],
        )


@pytest.mark.parametrize("iterations", [0, -1, 1.5, True])
def test_invalid_iterations(iterations):
    with pytest.raises(ValueError):
        colebrook_friction_factor(
            100000,
            max_iterations=iterations,
        )


# Automatic friction factor


def test_automatic_laminar():
    assert darcy_friction_factor(1000) == pytest.approx(0.064)


def test_automatic_turbulent():
    assert darcy_friction_factor(100000, 0.001) == pytest.approx(
        colebrook_friction_factor(100000, 0.001)
    )


def test_automatic_haaland():
    assert darcy_friction_factor(
        100000,
        0.001,
        method="haaland",
    ) == pytest.approx(haaland_friction_factor(100000, 0.001))


def test_automatic_swamee_jain():
    assert darcy_friction_factor(
        100000,
        0.001,
        method="swamee_jain",
    ) == pytest.approx(swamee_jain_friction_factor(100000, 0.001))


def test_transition_rejection():
    with pytest.raises(ValueError):
        darcy_friction_factor(3000)


def test_transition_interpolation():
    f1 = 64 / 2300

    f2 = colebrook_friction_factor(4000, 0.001)

    weight = (3000 - 2300) / 1700

    expected = (1 - weight) * f1 + weight * f2

    assert darcy_friction_factor(
        3000,
        0.001,
        transition="interpolate",
    ) == pytest.approx(expected)


def test_transition_swamee_jain_rejection():
    with pytest.raises(ValueError):
        darcy_friction_factor(
            3000,
            method="swamee_jain",
            transition="interpolate",
        )


def test_mixed_flow_regimes():
    result = darcy_friction_factor(
        [1000, 2000, 100000],
        0.001,
    )

    expected = [
        0.064,
        0.032,
        colebrook_friction_factor(100000, 0.001),
    ]

    np.testing.assert_allclose(result, expected)


def test_unknown_method():
    with pytest.raises(ValueError):
        darcy_friction_factor(100000, method="unknown")


def test_unknown_transition():
    with pytest.raises(ValueError):
        darcy_friction_factor(100000, transition="unknown")


# Major losses


def test_darcy_head_loss():
    expected = 0.02 * 100 / 0.2 * 4 / 19.62

    assert darcy_head_loss(0.02, 100, 0.2, 2) == pytest.approx(expected)


def test_zero_velocity_loss():
    assert darcy_head_loss(0.02, 100, 0.2, 0) == 0


def test_zero_length_loss():
    assert darcy_head_loss(0.02, 0, 0.2, 2) == 0


def test_reverse_velocity_loss():
    assert darcy_head_loss(0.02, 100, 0.2, -2) == darcy_head_loss(0.02, 100, 0.2, 2)


def test_velocity_squared_scaling():
    assert darcy_head_loss(0.02, 100, 0.2, 4) == pytest.approx(
        4 * darcy_head_loss(0.02, 100, 0.2, 2)
    )


def test_head_loss_array():
    np.testing.assert_allclose(
        darcy_head_loss(
            0.02,
            100,
            0.2,
            [0, 1, 2],
        ),
        10 * np.array([0, 1, 4]) / 19.62,
    )


# Minor losses


def test_minor_head_loss():
    assert minor_head_loss(5, 2) == pytest.approx(20 / 19.62)


def test_zero_minor_loss():
    assert minor_head_loss(0, 2) == 0


def test_minor_loss_array():
    np.testing.assert_allclose(
        minor_head_loss([1, 2, 3], 2),
        np.array([4, 8, 12]) / 19.62,
    )


# Pressure loss


def test_pressure_loss():
    assert pressure_loss(10, 1000) == pytest.approx(98100)


def test_zero_pressure_loss():
    assert pressure_loss(0) == 0


# Extended Bernoulli


def test_extended_bernoulli():
    assert extended_bernoulli_head(20, 10, 3, 2) == 25


def test_ideal_energy_limit():
    assert extended_bernoulli_head(20) == 20


def test_energy_head_with_losses():
    assert extended_bernoulli_head(20, head_loss=5) == 15


def test_signed_energy_datum():
    assert extended_bernoulli_head(-5, pump_head=10) == 5


# Pump power


def test_pump_power():
    assert pump_power(0.1, 10, 0.8, 1000) == pytest.approx(12262.5)


def test_ideal_pump_power():
    assert pump_power(0.1, 10, 1, 1000) == pytest.approx(9810)


def test_zero_discharge_power():
    assert pump_power(0, 10) == 0


def test_pump_efficiency_scaling():
    assert pump_power(0.1, 10, 0.5) == pytest.approx(2 * pump_power(0.1, 10, 1))


# Input validation


@pytest.mark.parametrize("re", [0, -1, np.nan, np.inf])
def test_invalid_reynolds_number(re):
    with pytest.raises(ValueError):
        darcy_friction_factor(re)


@pytest.mark.parametrize("roughness", [-1, 0.1, np.nan, np.inf])
def test_invalid_roughness(roughness):
    with pytest.raises(ValueError):
        colebrook_friction_factor(100000, roughness)


@pytest.mark.parametrize("diameter", [0, -1, np.nan, np.inf])
def test_invalid_diameter(diameter):
    with pytest.raises(ValueError):
        relative_roughness(0.001, diameter)


@pytest.mark.parametrize("efficiency", [0, -1, 1.1, np.nan, np.inf])
def test_invalid_efficiency(efficiency):
    with pytest.raises(ValueError):
        pump_power(0.1, 10, efficiency)


@pytest.mark.parametrize("coefficient", [-1, np.nan, np.inf])
def test_invalid_loss_coefficient(coefficient):
    with pytest.raises(ValueError):
        minor_head_loss(coefficient, 2)


@pytest.mark.parametrize("loss", [-1, np.nan, np.inf])
def test_invalid_head_loss(loss):
    with pytest.raises(ValueError):
        pressure_loss(loss)


@pytest.mark.parametrize("tolerance", [0, -1, np.nan, np.inf])
def test_invalid_tolerance(tolerance):
    with pytest.raises(ValueError):
        colebrook_friction_factor(100000, tolerance=tolerance)


# Cross-module engineering validation


def test_hagen_poiseuille_consistency():
    rho = 1000
    nu = 1e-6
    mu = rho * nu

    diameter = 0.01
    velocity = 0.1
    length = 10

    re = reynolds_number(velocity, diameter, nu)

    f = laminar_friction_factor(re)

    hf = darcy_head_loss(f, length, diameter, velocity)

    dp = pressure_loss(hf, rho)

    analytical = 32 * mu * velocity * length / diameter**2

    assert dp == pytest.approx(analytical)


def test_explicit_correlations_agreement():
    re = np.logspace(4, 7, 100)

    reference = colebrook_friction_factor(re, 0.001)

    haaland = haaland_friction_factor(re, 0.001)

    swamee = swamee_jain_friction_factor(re, 0.001)

    assert np.all(np.abs(haaland / reference - 1) < 0.03)

    assert np.all(np.abs(swamee / reference - 1) < 0.03)


def test_pumping_system():
    rho = 1000
    nu = 1e-6
    diameter = 0.2
    velocity = 2

    re = reynolds_number(velocity, diameter, nu)

    f = colebrook_friction_factor(re, 0.001)

    hf = darcy_head_loss(f, 100, diameter, velocity)

    hm = minor_head_loss(5, velocity)

    q = volumetric_flow_rate(velocity, circular_area(diameter))

    power = pump_power(q, 10 + hf + hm, 0.8, rho)

    assert 10000 < power < 10300
