"""Scientific verification of stratified parcel dynamics."""

import numpy as np
import pytest

import fluidmec.buoyancy as b

N2 = 0.004905
N = np.sqrt(N2)
PERIOD = 2 * np.pi / N


@pytest.mark.parametrize(
    "gradient,expected",
    [
        (-0.5, N2),
        (0.0, 0.0),
        (0.5, -N2),
        (-1.0, 2 * N2),
    ],
)
def test_frequency_squared(gradient, expected):
    assert b.brunt_vaisala_frequency_squared(
        gradient, 1000
    ) == pytest.approx(expected)


def test_buoyancy_gradient_identity():
    gradient = np.linspace(-1, 1, 101)

    np.testing.assert_allclose(
        b.brunt_vaisala_frequency_squared(
            gradient, 1000
        ),
        b.buoyancy_gradient(gradient, 1000),
    )


def test_frequency():
    assert b.brunt_vaisala_frequency(
        -0.5, 1000
    ) == pytest.approx(N)


def test_neutral_frequency():
    assert b.brunt_vaisala_frequency(
        0, 1000
    ) == 0


def test_unstable_frequency_rejected():
    with pytest.raises(ValueError):
        b.brunt_vaisala_frequency(0.5, 1000)


def test_frequency_vectorization():
    np.testing.assert_allclose(
        b.brunt_vaisala_frequency(
            [-0.5, -2.0, 0], 1000
        ),
        [N, 2 * N, 0],
    )


def test_period():
    assert b.buoyancy_oscillation_period(
        N
    ) == pytest.approx(PERIOD)


def test_zero_frequency_period():
    assert np.isposinf(
        b.buoyancy_oscillation_period(0)
    )


def test_period_vectorization():
    result = b.buoyancy_oscillation_period(
        [N, 2 * N, 0]
    )

    np.testing.assert_allclose(
        result, [PERIOD, PERIOD / 2, np.inf]
    )


def test_growth_rate():
    np.testing.assert_allclose(
        b.convective_growth_rate([-N2, 0, N2]),
        [N, 0, 0],
    )


@pytest.mark.parametrize(
    "eta,n2,expected",
    [
        (0.2, N2, -0.000981),
        (-0.2, N2, 0.000981),
        (0.2, -N2, 0.000981),
        (0.2, 0, 0),
        (0, N2, 0),
    ],
)
def test_acceleration(eta, n2, expected):
    assert b.restoring_acceleration(
        eta, n2
    ) == pytest.approx(expected)


def test_restoring_force():
    assert b.restoring_force(
        0.2, N2, 1000, 0.01
    ) == pytest.approx(-0.00981)


def test_force_balance():
    eta = 0.2
    volume = 0.01
    density_difference = -0.5 * eta

    expected = 9.81 * volume * density_difference

    assert b.restoring_force(
        eta, N2, 1000, volume
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "fraction,expected",
    [
        (0, 0.2),
        (0.25, 0),
        (0.5, -0.2),
        (0.75, 0),
        (1, 0.2),
    ],
)
def test_stable_displacement(fraction, expected):
    assert b.parcel_displacement(
        fraction * PERIOD, 0.2, 0, N2
    ) == pytest.approx(expected, abs=1e-12)


def test_quarter_period_velocity():
    assert b.parcel_vertical_velocity(
        PERIOD / 4, 0.2, 0, N2
    ) == pytest.approx(-0.2 * N)


@pytest.mark.parametrize("n2", [-N2, 0, N2])
def test_initial_conditions(n2):
    assert b.parcel_displacement(
        0, 0.2, 0.03, n2
    ) == pytest.approx(0.2)

    assert b.parcel_vertical_velocity(
        0, 0.2, 0.03, n2
    ) == pytest.approx(0.03)


def test_nonzero_initial_velocity():
    assert b.parcel_displacement(
        PERIOD / 4, 0, 0.03, N2
    ) == pytest.approx(0.03 / N)


def test_neutral_motion():
    t = np.array([0, 1, 2, 3])

    np.testing.assert_allclose(
        b.parcel_displacement(t, 0.2, 0.03, 0),
        0.2 + 0.03 * t,
    )

    np.testing.assert_allclose(
        b.parcel_vertical_velocity(t, 0.2, 0.03, 0),
        0.03,
    )


def test_unstable_motion():
    t = np.linspace(0, 10, 101)

    np.testing.assert_allclose(
        b.parcel_displacement(t, 0.2, 0.03, -N2),
        0.2 * np.cosh(N * t)
        + 0.03 * np.sinh(N * t) / N,
    )

    np.testing.assert_allclose(
        b.parcel_vertical_velocity(t, 0.2, 0.03, -N2),
        0.2 * N * np.sinh(N * t)
        + 0.03 * np.cosh(N * t),
    )


def test_near_neutral_limit():
    for n2 in [-1e-24, 0, 1e-24]:
        assert b.parcel_displacement(
            10, 0.2, 0.03, n2
        ) == pytest.approx(0.5)


def test_mixed_regime_broadcasting():
    time = np.array([[0], [10], [20]])
    n2 = np.array([-N2, 0, N2])

    result = b.parcel_displacement(
        time, 0.2, 0, n2
    )

    assert result.shape == (3, 3)

    np.testing.assert_allclose(
        result[:, 0],
        0.2 * np.cosh(N * time[:, 0]),
    )

    np.testing.assert_allclose(
        result[:, 1], 0.2
    )

    np.testing.assert_allclose(
        result[:, 2],
        0.2 * np.cos(N * time[:, 0]),
    )


def test_analytical_energy_conservation():
    t = np.linspace(0, 5 * PERIOD, 2001)

    eta = b.parcel_displacement(
        t, 0.2, 0.03, N2
    )

    w = b.parcel_vertical_velocity(
        t, 0.2, 0.03, N2
    )

    energy = b.parcel_specific_energy(
        eta, w, N2
    )

    np.testing.assert_allclose(
        energy, energy[0], atol=1e-14
    )


def test_unstable_energy_invariant():
    t = np.linspace(0, 20, 101)

    eta = b.parcel_displacement(
        t, 0.2, 0, -N2
    )

    w = b.parcel_vertical_velocity(
        t, 0.2, 0, -N2
    )

    energy = b.parcel_specific_energy(
        eta, w, -N2
    )

    np.testing.assert_allclose(
        energy, -0.0000981, atol=1e-14
    )


def test_initial_energy():
    assert b.parcel_specific_energy(
        0.2, 0, N2
    ) == pytest.approx(0.0000981)


@pytest.mark.parametrize(
    "du,dv,expected",
    [
        (0.2, 0, 0.122625),
        (-0.2, 0, 0.122625),
        (0, 0.2, 0.122625),
        (0.1, 0.1, 0.24525),
        (0.1, 0, 0.4905),
    ],
)
def test_richardson_number(du, dv, expected):
    assert b.gradient_richardson_number(
        N2, du, dv
    ) == pytest.approx(expected)


def test_zero_shear_limits():
    result = b.gradient_richardson_number(
        [N2, 0, -N2], 0
    )

    assert np.isposinf(result[0])
    assert np.isnan(result[1])
    assert np.isneginf(result[2])


def test_neutral_nonzero_shear():
    assert b.gradient_richardson_number(
        0, 0.1
    ) == 0


@pytest.mark.parametrize(
    "ri,expected",
    [
        (-1, "convectively_unstable"),
        (0, "criterion_not_met"),
        (0.1, "criterion_not_met"),
        (0.25, "threshold"),
        (0.5, "above_threshold"),
        (np.inf, "above_threshold"),
        (-np.inf, "convectively_unstable"),
        (np.nan, "undefined"),
    ],
)
def test_richardson_status(ri, expected):
    assert b.richardson_stability_status(
        ri
    ) == expected


def test_richardson_vectorization():
    np.testing.assert_array_equal(
        b.richardson_stability_status(
            [-1, 0.1, 0.25, 1]
        ),
        [
            "convectively_unstable",
            "criterion_not_met",
            "threshold",
            "above_threshold",
        ],
    )


def test_custom_richardson_threshold():
    assert b.richardson_stability_status(
        0.5, critical_value=0.5
    ) == "threshold"


def test_numerical_oscillator():
    result = b.solve_buoyancy_oscillator(
        0.2, 0, N2, PERIOD, 1000
    )

    expected = b.parcel_displacement(
        result["time"], 0.2, 0, N2
    )

    error = np.max(
        np.abs(result["displacement"] - expected)
    )

    assert error < 1e-5

    assert result["time"].size == 1001

    np.testing.assert_allclose(
        result["acceleration"],
        -N2 * result["displacement"],
    )


def test_numerical_energy_error():
    result = b.solve_buoyancy_oscillator(
        0.2, 0, N2, 10 * PERIOD, 2000
    )

    relative_error = (
        np.max(np.abs(result["energy_error"]))
        / result["specific_energy"][0]
    )

    assert relative_error < 0.001


def test_second_order_convergence():
    errors = []

    for steps in [40, 80, 160, 320]:
        result = b.solve_buoyancy_oscillator(
            0.2, 0, N2, PERIOD, steps
        )

        exact = 0.2 * np.cos(
            N * result["time"]
        )

        errors.append(
            np.max(
                np.abs(result["displacement"] - exact)
            )
        )

    orders = np.log2(
        np.array(errors[:-1])
        / np.array(errors[1:])
    )

    assert np.all(np.diff(errors) < 0)

    np.testing.assert_allclose(
        orders, 2, atol=0.05
    )


def test_numerical_neutral_motion():
    result = b.solve_buoyancy_oscillator(
        0.2, 0.03, 0, 10, 100
    )

    np.testing.assert_allclose(
        result["displacement"],
        0.2 + 0.03 * result["time"],
    )

    np.testing.assert_allclose(
        result["velocity"], 0.03
    )


def test_numerical_unstable_motion():
    result = b.solve_buoyancy_oscillator(
        0.2, 0, -N2, 20, 1000
    )

    expected = 0.2 * np.cosh(
        N * result["time"]
    )

    np.testing.assert_allclose(
        result["displacement"],
        expected,
        atol=1e-6,
    )


def test_zero_gravity():
    assert b.brunt_vaisala_frequency_squared(
        -0.5, 1000, 0
    ) == 0


@pytest.mark.parametrize(
    "function,args",
    [
        (
            b.brunt_vaisala_frequency_squared,
            (-0.5, 0),
        ),
        (
            b.brunt_vaisala_frequency_squared,
            (-0.5, 1000, -1),
        ),
        (b.buoyancy_oscillation_period, (-1,)),
        (b.convective_growth_rate, (np.nan,)),
        (b.restoring_acceleration, (np.inf, N2)),
        (b.restoring_force, (0.2, N2, 0, 1)),
        (b.restoring_force, (0.2, N2, 1000, 0)),
        (b.parcel_displacement, (-1, 0.2, 0, N2)),
        (b.parcel_displacement, (1, np.nan, 0, N2)),
        (b.parcel_displacement, (1, 0.2, np.inf, N2)),
        (b.parcel_displacement, (1, 0.2, 0, np.nan)),
        (b.parcel_specific_energy, (0.2, np.nan, N2)),
        (b.gradient_richardson_number, (N2, np.inf)),
        (b.richardson_stability_status, (0.2, 0)),
        (b.richardson_stability_status, (0.2, 0.25, -1)),
        (b.richardson_stability_status, (0.2, 0.25, 0.25)),
        (b.solve_buoyancy_oscillator, (0.2, 0, N2, 0, 10)),
        (b.solve_buoyancy_oscillator, (0.2, 0, N2, 1, 0)),
        (b.solve_buoyancy_oscillator, (0.2, 0, N2, 1, True)),
        (b.solve_buoyancy_oscillator, (0.2, 0, N2, 1, 1.5)),
        (b.solve_buoyancy_oscillator, ([0.2], 0, N2, 1, 10)),
        (b.solve_buoyancy_oscillator, (0.2, 0, 4, 1, 1)),
        (b.parcel_displacement, (1000, 1, 0, -1)),
        (b.solve_buoyancy_oscillator, (1, 0, -1e200, 10, 100)),
    ],
)
def test_invalid_inputs(function, args):
    with pytest.raises(ValueError):
        function(*args)


def test_public_api():
    expected = {
        "brunt_vaisala_frequency_squared",
        "brunt_vaisala_frequency",
        "buoyancy_oscillation_period",
        "convective_growth_rate",
        "restoring_acceleration",
        "restoring_force",
        "parcel_displacement",
        "parcel_vertical_velocity",
        "parcel_specific_energy",
        "gradient_richardson_number",
        "richardson_stability_status",
        "solve_buoyancy_oscillator",
    }

    assert len(b.__all__) == len(set(b.__all__))
    assert expected.issubset(b.__all__)

    for name in expected:
        assert callable(getattr(b, name))
        assert getattr(b, name).__doc__
