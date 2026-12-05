"""Scientific verification of sediment exchange models."""

import numpy as np
import pytest

from fluidmec import sediment
from fluidmec.sediment import (
    analytical_exchange_concentration,
    equilibrium_mass_concentration,
    erosion_stress_ratio,
    explicit_exchange_step,
    krone_deposition_efficiency,
    krone_deposition_flux,
    net_sediment_exchange,
    noncohesive_exchange_fluxes,
    partheniades_erosion_flux,
    sediment_exchange_status,
    simulate_sediment_exchange,
    van_rijn_reference_concentration,
)


@pytest.mark.parametrize(
    "tau,expected",
    [(0, 0), (0.15, 0.5), (0.3, 1), (0.6, 2)],
)
def test_stress_ratio(tau, expected):
    assert erosion_stress_ratio(tau, 0.3) == pytest.approx(expected)


@pytest.mark.parametrize("tau", [0, 0.1, 0.3])
def test_erosion_below_threshold(tau):
    assert partheniades_erosion_flux(tau, 0.3, 0.001) == 0


def test_partheniades_reference():
    assert partheniades_erosion_flux(0.6, 0.3, 0.001) == pytest.approx(0.001)


def test_generalised_erosion():
    assert partheniades_erosion_flux(0.9, 0.3, 0.001, 2) == pytest.approx(0.004)


def test_zero_erodibility():
    assert partheniades_erosion_flux(0.9, 0.3, 0) == 0


def test_vectorised_erosion():
    result = partheniades_erosion_flux(
        [0, 0.3, 0.6, 0.9],
        0.3,
        0.001,
    )

    np.testing.assert_allclose(
        result,
        [0, 0, 0.001, 0.002],
        atol=1e-15,
    )


@pytest.mark.parametrize(
    "tau,expected",
    [(0, 1), (0.1, 0.5), (0.2, 0), (0.4, 0)],
)
def test_krone_efficiency(tau, expected):
    assert krone_deposition_efficiency(tau, 0.2) == pytest.approx(expected)


def test_krone_deposition_reference():
    assert krone_deposition_flux(0.1, 0.2, 0.002, 0.5) == pytest.approx(0.0005)


def test_zero_settling_velocity():
    assert krone_deposition_flux(0.1, 0.2, 0, 0.5) == 0


def test_zero_concentration():
    assert krone_deposition_flux(0.1, 0.2, 0.002, 0) == 0


def test_deposition_monotonicity():
    tau = np.linspace(0, 0.5, 101)

    flux = krone_deposition_flux(tau, 0.2, 0.002, 0.5)

    assert np.all(np.diff(flux) <= 0)


@pytest.mark.parametrize("theta", [0, 0.01, 0.05])
def test_van_rijn_below_threshold(theta):
    assert van_rijn_reference_concentration(0.0002, 0.01, 5, theta, 0.05) == 0


def test_van_rijn_reference():
    expected = 0.015 * 0.0002 / 0.01 * 2**1.5 / 5**0.3

    actual = van_rijn_reference_concentration(0.0002, 0.01, 5, 0.15, 0.05)

    assert actual == pytest.approx(expected)


def test_van_rijn_reference_height_scaling():
    first = van_rijn_reference_concentration(0.0002, 0.01, 5, 0.15, 0.05)

    second = van_rijn_reference_concentration(0.0002, 0.02, 5, 0.15, 0.05)

    assert second == pytest.approx(first / 2)


def test_van_rijn_vectorisation():
    theta = np.linspace(0, 0.3, 101)

    cv = van_rijn_reference_concentration(0.0002, 0.01, 5, theta, 0.05)

    assert np.all(cv >= 0)
    assert np.all(np.diff(cv) >= 0)


def test_van_rijn_invalid_reference_elevation():
    with pytest.raises(ValueError):
        van_rijn_reference_concentration(0.001, 0.0001, 5, 0.15, 0.05)


def test_van_rijn_unphysical_concentration():
    with pytest.raises(ValueError):
        van_rijn_reference_concentration(0.001, 0.001, 5, 100, 0.05)


def test_noncohesive_exchange():
    result = noncohesive_exchange_fluxes(0.01, 0.001, 0.0005, 2650)

    assert result["erosion_flux"] == pytest.approx(0.0265)

    assert result["deposition_flux"] == pytest.approx(0.01325)

    assert result["net_exchange"] == pytest.approx(0.01325)


def test_noncohesive_equilibrium():
    result = noncohesive_exchange_fluxes(0.01, 0.001, 0.001, 2650)

    assert result["net_exchange"] == 0


def test_noncohesive_vectorisation():
    result = noncohesive_exchange_fluxes(0.01, 0.001, [0, 0.001, 0.002], 2650)

    np.testing.assert_allclose(
        result["net_exchange"],
        [0.0265, 0, -0.0265],
        atol=1e-15,
    )


@pytest.mark.parametrize("ceq,ca", [(1.1, 0.1), (0.1, 1.1)])
def test_invalid_volume_fraction(ceq, ca):
    with pytest.raises(ValueError):
        noncohesive_exchange_fluxes(0.01, ceq, ca, 2650)


@pytest.mark.parametrize(
    "erosion,deposition,expected",
    [
        (0.002, 0.001, 0.001),
        (0.001, 0.002, -0.001),
        (0.001, 0.001, 0),
    ],
)
def test_net_exchange(erosion, deposition, expected):
    assert net_sediment_exchange(erosion, deposition) == pytest.approx(expected)


def test_exchange_status():
    assert sediment_exchange_status(0.002, 0.001) == "erosion"

    assert sediment_exchange_status(0.001, 0.002) == "deposition"

    assert sediment_exchange_status(0.001, 0.001) == "equilibrium"


def test_exchange_status_vector():
    result = sediment_exchange_status(
        [0.002, 0.001, 0],
        [0.001, 0.001, 0.001],
    )

    np.testing.assert_array_equal(
        result,
        ["erosion", "equilibrium", "deposition"],
    )


def test_exchange_status_tolerance():
    assert sediment_exchange_status(0.0010001, 0.001, 1e-6) == "equilibrium"


def test_equilibrium_concentration():
    assert equilibrium_mass_concentration(0.0002, 0.001) == pytest.approx(0.2)


def test_zero_deposition_equilibrium_rejected():
    with pytest.raises(ValueError):
        equilibrium_mass_concentration(0.001, 0)


def test_analytical_initial_condition():
    assert analytical_exchange_concentration(0, 0.8, 2, 0.0002, 0.001) == pytest.approx(
        0.8
    )


def test_analytical_pure_erosion():
    assert analytical_exchange_concentration(1000, 0.1, 2, 0.001, 0) == pytest.approx(
        0.6
    )


def test_analytical_pure_deposition():
    result = analytical_exchange_concentration(2000, 0.8, 2, 0, 0.001)

    assert result == pytest.approx(0.8 * np.exp(-1))


def test_analytical_mixed_exchange():
    result = analytical_exchange_concentration(2000, 0.8, 2, 0.0002, 0.001)

    assert result == pytest.approx(0.2 + 0.6 * np.exp(-1))


def test_analytical_long_time_limit():
    result = analytical_exchange_concentration(1e6, 0.8, 2, 0.0002, 0.001)

    assert result == pytest.approx(0.2)


def test_analytical_zero_exchange():
    t = np.linspace(0, 1000, 101)

    result = analytical_exchange_concentration(t, 0.8, 2, 0, 0)

    np.testing.assert_allclose(result, 0.8)


def test_small_deposition_coefficient():
    result = analytical_exchange_concentration(1000, 0.1, 2, 0.001, 1e-20)

    assert result == pytest.approx(0.6, rel=1e-12)


def test_analytical_broadcasting():
    t = np.linspace(0, 1000, 101)

    result = analytical_exchange_concentration(
        t,
        [[0.1], [0.8]],
        2,
        0.0002,
        0.001,
    )

    assert result.shape == (2, 101)

    np.testing.assert_allclose(result[:, 0], [0.1, 0.8])


def test_explicit_step():
    result = explicit_exchange_step(0.8, 2, 0.0002, 0.001, 100)

    assert result == pytest.approx(0.77)


def test_explicit_equilibrium_preserved():
    assert explicit_exchange_step(0.2, 2, 0.0002, 0.001, 100) == pytest.approx(0.2)


def test_explicit_positivity_boundary():
    assert explicit_exchange_step(0.8, 2, 0, 0.001, 2000) == 0


def test_explicit_unstable_step():
    with pytest.raises(ValueError):
        explicit_exchange_step(0.8, 2, 0, 0.001, 2001)


def test_simulation_initial_conditions():
    result = simulate_sediment_exchange([0, 100, 200], 0.8, 2, 10, 0.0002, 0.001)

    assert result["concentration"][0] == 0.8
    assert result["suspended_mass"][0] == 1.6
    assert result["bed_mass"][0] == 10


def test_mass_conservation():
    t = np.linspace(0, 10000, 1001)

    result = simulate_sediment_exchange(t, 0.8, 2, 10, 0.0002, 0.001)

    np.testing.assert_allclose(
        result["total_mass"],
        11.6,
        rtol=0,
        atol=1e-11,
    )

    assert np.all(result["bed_mass"] >= 0)
    assert np.all(result["suspended_mass"] >= 0)


def test_finite_bed_exhaustion():
    result = simulate_sediment_exchange(
        [0, 100, 200, 300],
        0.1,
        2,
        0.15,
        0.001,
        0,
    )

    np.testing.assert_allclose(
        result["bed_mass"],
        [0.15, 0.05, 0, 0],
        atol=1e-15,
    )

    assert result["concentration"][-1] == pytest.approx(0.175)

    assert result["erosion_flux"][-1] == 0


def test_no_available_bed():
    result = simulate_sediment_exchange([0, 100, 200], 0.1, 2, 0, 0.001, 0)

    np.testing.assert_allclose(result["concentration"], 0.1)


def test_pure_deposition_mass_transfer():
    result = simulate_sediment_exchange([0, 2000], 0.8, 2, 0, 0, 0.001)

    assert result["suspended_mass"][-1] == 0

    assert result["bed_mass"][-1] == pytest.approx(1.6)


def test_deposited_mass_can_be_reeroded():
    result = simulate_sediment_exchange(
        [0, 100, 200],
        1,
        1,
        0,
        [0, 0.01],
        [0.01, 0],
    )

    np.testing.assert_allclose(result["suspended_mass"], [1, 0, 1])

    np.testing.assert_allclose(result["bed_mass"], [0, 1, 0])


def test_nonuniform_time_grid():
    t = [0, 10, 50, 120, 200]

    result = simulate_sediment_exchange(t, 0.1, 2, 10, 0.001, 0)

    expected = 0.1 + 0.001 * np.asarray(t) / 2

    np.testing.assert_allclose(result["concentration"], expected)


def test_time_dependent_forcing():
    t = [0, 100, 200, 300]

    result = simulate_sediment_exchange(
        t,
        0.1,
        2,
        10,
        [0.001, 0, 0.002],
        [0, 0.001, 0],
    )

    expected = [0.1, 0.15, 0.1425, 0.2425]

    np.testing.assert_allclose(result["concentration"], expected)


def test_realised_flux_matches_mass_change():
    t = np.linspace(0, 1000, 101)

    result = simulate_sediment_exchange(t, 0.8, 2, 0.01, 0.001, 0.001)

    np.testing.assert_allclose(
        np.diff(result["suspended_mass"]),
        result["net_exchange"] * np.diff(t),
        atol=1e-14,
    )


def test_first_order_convergence():
    exact = analytical_exchange_concentration(2000, 0.8, 2, 0.0002, 0.001)

    errors = []

    for n in [20, 40, 80, 160]:
        t = np.linspace(0, 2000, n + 1)

        result = simulate_sediment_exchange(t, 0.8, 2, 100, 0.0002, 0.001)

        errors.append(abs(result["concentration"][-1] - exact))

    assert np.all(np.diff(errors) < 0)

    order = np.log2(errors[-2] / errors[-1])

    assert order == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize(
    "time",
    [
        [],
        [0],
        [0, 0],
        [10, 0],
        [-1, 0],
        [0, np.nan],
        [0, np.inf],
        [[0, 1], [2, 3]],
    ],
)
def test_invalid_time_grid(time):
    with pytest.raises(ValueError):
        simulate_sediment_exchange(time, 0.1, 2, 10, 0.001, 0.001)


def test_invalid_forcing_shape():
    with pytest.raises(ValueError):
        simulate_sediment_exchange(
            [0, 100, 200],
            0.1,
            2,
            10,
            [0.001, 0.002, 0.003],
            0.001,
        )


def test_invalid_scalar_depth():
    with pytest.raises(ValueError):
        simulate_sediment_exchange([0, 100], 0.1, [2, 2], 10, 0.001, 0.001)


def test_simulation_unstable_step():
    with pytest.raises(ValueError):
        simulate_sediment_exchange([0, 3000], 0.1, 2, 10, 0.001, 0.001)


@pytest.mark.parametrize("value", [-1, np.nan, np.inf, -np.inf])
def test_invalid_bed_stress(value):
    with pytest.raises(ValueError):
        erosion_stress_ratio(value, 0.3)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_critical_stress(value):
    with pytest.raises(ValueError):
        erosion_stress_ratio(0.3, value)


@pytest.mark.parametrize(
    "function,args",
    [
        (partheniades_erosion_flux, (0.6, 0.3, -1)),
        (partheniades_erosion_flux, (0.6, 0.3, 1, 0)),
        (krone_deposition_flux, (0.1, 0.2, -1, 0.5)),
        (krone_deposition_flux, (0.1, 0.2, 1, -0.5)),
        (net_sediment_exchange, (-1, 0)),
        (net_sediment_exchange, (0, -1)),
        (sediment_exchange_status, (1, 1, -1)),
        (equilibrium_mass_concentration, (-1, 1)),
        (analytical_exchange_concentration, (-1, 1, 2, 1, 1)),
        (analytical_exchange_concentration, (1, 1, 0, 1, 1)),
        (analytical_exchange_concentration, (1, 1, 2, 1, -1)),
        (explicit_exchange_step, (1, 2, 1, 1, 0)),
        (simulate_sediment_exchange, ([0, 1], 1, 2, -1, 1, 1)),
        (simulate_sediment_exchange, ([0, 1], -1, 2, 1, 1, 1)),
    ],
)
def test_invalid_inputs(function, args):
    with pytest.raises(ValueError):
        function(*args)


def test_nonfinite_result_rejected():
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError):
            erosion_stress_ratio(1e308, 1e-308)


def test_scalar_output():
    assert isinstance(
        analytical_exchange_concentration(100, 0.8, 2, 0.0002, 0.001),
        float,
    )


def test_public_api():
    assert len(sediment.__all__) == 82
    assert len(set(sediment.__all__)) == 82

    assert all(hasattr(sediment, name) for name in sediment.__all__)
