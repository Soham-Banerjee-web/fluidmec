"""Scientific verification of suspended sediment transport."""

import numpy as np
import pytest

from fluidmec import sediment
from fluidmec.sediment import (
    equilibrium_concentration_gradient,
    mass_sediment_concentration,
    rouse_number,
    sediment_diffusive_flux,
    sediment_mixture_density,
    sediment_settling_flux,
    sediment_suspension_regime,
    suspended_sediment_discharge,
    total_sediment_transport_rate,
    turbulent_momentum_diffusivity,
    turbulent_sediment_diffusivity,
    volumetric_sediment_concentration,
)


@pytest.mark.parametrize("cv", [0, 0.001, 0.1, 0.5, 1])
def test_concentration_round_trip(cv):
    cm = mass_sediment_concentration(cv, 2650)

    assert volumetric_sediment_concentration(cm, 2650) == pytest.approx(cv)


def test_mass_concentration_reference():
    assert mass_sediment_concentration(0.001, 2650) == pytest.approx(2.65)


def test_mixture_density_reference():
    assert sediment_mixture_density(0.001, 2650, 1000) == pytest.approx(1001.65)


def test_pure_water_limit():
    assert sediment_mixture_density(0, 2650, 1000) == 1000


def test_pure_sediment_limit():
    assert sediment_mixture_density(1, 2650, 1000) == 2650


def test_equal_density_limit():
    assert sediment_mixture_density(0.5, 1000, 1000) == 1000


def test_rouse_reference():
    assert rouse_number(0.02, 0.05) == pytest.approx(1)


def test_zero_settling_velocity():
    assert rouse_number(0, 0.05) == 0


def test_rouse_beta_scaling():
    p1 = rouse_number(0.02, 0.05, beta=1)
    p2 = rouse_number(0.02, 0.05, beta=2)

    assert p2 == pytest.approx(p1 / 2)


def test_rouse_shear_scaling():
    p1 = rouse_number(0.02, 0.05)
    p2 = rouse_number(0.02, 0.10)

    assert p2 == pytest.approx(p1 / 2)


@pytest.mark.parametrize(
    "value, expected",
    [
        (0, "strong_suspension"),
        (0.8, "strong_suspension"),
        (0.81, "suspension_dominated"),
        (1.2, "suspension_dominated"),
        (1.21, "mixed_transport"),
        (2.5, "mixed_transport"),
        (2.51, "bedload_dominated"),
        (10, "bedload_dominated"),
    ],
)
def test_suspension_regimes(value, expected):
    assert sediment_suspension_regime(value) == expected


def test_vectorised_regimes():
    result = sediment_suspension_regime([0.5, 1, 2, 3])

    assert result.tolist() == [
        "strong_suspension",
        "suspension_dominated",
        "mixed_transport",
        "bedload_dominated",
    ]


@pytest.mark.parametrize("z", [0, 5])
def test_diffusivity_boundaries(z):
    assert turbulent_momentum_diffusivity(z, 5, 0.05) == 0


def test_mid_depth_diffusivity():
    assert turbulent_momentum_diffusivity(2.5, 5, 0.05) == pytest.approx(0.025)


def test_zero_shear_diffusivity():
    assert turbulent_momentum_diffusivity(2.5, 5, 0) == 0


def test_diffusivity_symmetry():
    a = turbulent_momentum_diffusivity(1, 5, 0.05)

    b = turbulent_momentum_diffusivity(4, 5, 0.05)

    assert a == pytest.approx(b)


def test_sediment_diffusivity_ratio():
    assert turbulent_sediment_diffusivity(2.5, 5, 0.05, beta=1.5) == pytest.approx(
        0.0375
    )


def test_diffusivity_maximum():
    z = np.linspace(0, 5, 101)

    epsilon = turbulent_sediment_diffusivity(z, 5, 0.05)

    assert np.argmax(epsilon) == 50

    assert np.max(epsilon) == pytest.approx(0.025)


def test_settling_flux():
    assert sediment_settling_flux(0.001, 0.02) == pytest.approx(-2e-5)


def test_zero_concentration_flux():
    assert sediment_settling_flux(0, 0.02) == 0


def test_upward_diffusive_flux():
    assert sediment_diffusive_flux(-0.0008, 0.025) == pytest.approx(2e-5)


def test_downward_diffusive_flux():
    assert sediment_diffusive_flux(0.0008, 0.025) == pytest.approx(-2e-5)


def test_zero_diffusivity_flux():
    assert sediment_diffusive_flux(-1, 0) == 0


def test_equilibrium_gradient():
    assert equilibrium_concentration_gradient(0.001, 0.02, 0.025) == pytest.approx(
        -0.0008
    )


def test_vertical_flux_balance():
    cv = 0.001
    ws = 0.02
    epsilon = 0.025

    gradient = equilibrium_concentration_gradient(cv, ws, epsilon)

    settling = sediment_settling_flux(cv, ws)

    diffusion = sediment_diffusive_flux(gradient, epsilon)

    assert settling + diffusion == pytest.approx(0, abs=1e-14)


def test_uniform_suspended_discharge():
    z = np.linspace(0, 5, 101)

    assert suspended_sediment_discharge(z, 1.2, 0.001) == pytest.approx(0.006)


def test_reverse_current():
    z = np.linspace(0, 5, 101)

    assert suspended_sediment_discharge(z, -1.2, 0.001) == pytest.approx(-0.006)


def test_zero_concentration_discharge():
    assert suspended_sediment_discharge([0, 5], 1.2, 0) == 0


def test_linear_velocity_profile():
    z = np.linspace(0, 5, 101)
    u = 0.4 * z

    # Integral of 0.4*z*0.001 from 0 to 5.
    assert suspended_sediment_discharge(z, u, 0.001) == pytest.approx(0.005)


def test_nonuniform_elevation_grid():
    z = np.array([0, 0.1, 0.3, 1, 2, 5])

    assert suspended_sediment_discharge(z, 0.4 * z, 0.001) == pytest.approx(0.005)


def test_partial_depth_integration():
    z = np.linspace(1, 4, 101)

    assert suspended_sediment_discharge(z, 2, 0.001) == pytest.approx(0.006)


def test_quadratic_profile_convergence():
    errors = []
    exact = 0.001 * 5**3 / 3

    for n in [11, 21, 41, 81]:
        z = np.linspace(0, 5, n)

        result = suspended_sediment_discharge(z, z**2, 0.001)

        errors.append(abs(result - exact))

    assert np.all(np.diff(errors) < 0)

    assert errors[0] / errors[1] == pytest.approx(4)

    assert errors[1] / errors[2] == pytest.approx(4)


def test_multiple_velocity_profiles():
    z = np.linspace(0, 5, 101)

    u = np.array([[1], [2], [-1]])

    result = suspended_sediment_discharge(z, u, 0.001)

    np.testing.assert_allclose(result, [0.005, 0.01, -0.005])


def test_total_transport():
    assert total_sediment_transport_rate(0.001, 0.006) == pytest.approx(0.007)


def test_opposing_transport():
    assert total_sediment_transport_rate(0.001, -0.002) == pytest.approx(-0.001)


def test_vectorised_total_transport():
    result = total_sediment_transport_rate([0.001, 0.002], 0.003)

    np.testing.assert_allclose(result, [0.004, 0.005])


def test_concentration_broadcasting():
    cv = np.array([[0.001], [0.002]])
    rho_p = np.array([2000, 2650, 3000])

    result = mass_sediment_concentration(cv, rho_p)

    assert result.shape == (2, 3)


def test_scalar_output():
    assert isinstance(rouse_number(0.02, 0.05), float)


@pytest.mark.parametrize("value", [-1, 1.01, np.nan, np.inf])
def test_invalid_concentration(value):
    with pytest.raises(ValueError):
        mass_sediment_concentration(value, 2650)


def test_invalid_mass_concentration():
    with pytest.raises(ValueError):
        volumetric_sediment_concentration(3000, 2650)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_particle_density(value):
    with pytest.raises(ValueError):
        mass_sediment_concentration(0.001, value)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_shear_velocity(value):
    with pytest.raises(ValueError):
        rouse_number(0.02, value)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_beta(value):
    with pytest.raises(ValueError):
        rouse_number(0.02, 0.05, beta=value)


@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
def test_invalid_settling_velocity(value):
    with pytest.raises(ValueError):
        rouse_number(value, 0.05)


@pytest.mark.parametrize("value", [-1, 5.01, np.nan, np.inf])
def test_invalid_elevation(value):
    with pytest.raises(ValueError):
        turbulent_momentum_diffusivity(value, 5, 0.05)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_depth(value):
    with pytest.raises(ValueError):
        turbulent_momentum_diffusivity(1, value, 0.05)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_equilibrium_diffusivity(value):
    with pytest.raises(ValueError):
        equilibrium_concentration_gradient(0.001, 0.02, value)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_invalid_gradient(value):
    with pytest.raises(ValueError):
        sediment_diffusive_flux(value, 0.025)


@pytest.mark.parametrize(
    "z",
    [
        [0],
        [],
        [0, 2, 1],
        [0, 1, 1],
        [[0, 1], [2, 3]],
        [0, np.nan],
    ],
)
def test_invalid_integration_grid(z):
    with pytest.raises(ValueError):
        suspended_sediment_discharge(z, 1, 0.001)


def test_incompatible_profile_shape():
    with pytest.raises(ValueError):
        suspended_sediment_discharge(
            [0, 1, 2],
            [1, 2],
            0.001,
        )


def test_nonfinite_velocity():
    with pytest.raises(ValueError):
        suspended_sediment_discharge([0, 1], np.nan, 0.001)


def test_public_api():
    assert len(sediment.__all__) == 94

    assert len(set(sediment.__all__)) == 94

    assert all(hasattr(sediment, name) for name in sediment.__all__)
