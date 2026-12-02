"""Scientific validation of phase and group velocities."""

import numpy as np
import pytest

from fluidmec.waves import (
    deep_water_group_velocity,
    deep_water_phase_velocity,
    dispersion_angular_frequency,
    dispersion_derivative,
    group_velocity,
    group_velocity_factor,
    group_velocity_from_period,
    phase_velocity,
    phase_velocity_from_period,
    phase_velocity_from_wave_number,
    shallow_water_group_velocity,
    shallow_water_phase_velocity,
    solve_wave_number,
    solve_wavelength,
    wave_travel_time,
)

G = 9.81


@pytest.mark.parametrize(
    "period",
    [1.0, 2.0, 4.0, 8.0, 12.0, 20.0],
)
def test_deep_water_phase_velocity(period):
    expected = G * period / (2.0 * np.pi)

    assert deep_water_phase_velocity(period) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "period",
    [1.0, 2.0, 4.0, 8.0, 12.0, 20.0],
)
def test_deep_water_group_velocity(period):
    expected = G * period / (4.0 * np.pi)

    assert deep_water_group_velocity(period) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "depth",
    [0.01, 0.1, 1.0, 5.0, 20.0, 100.0],
)
def test_shallow_water_phase_velocity(depth):
    expected = np.sqrt(G * depth)

    assert shallow_water_phase_velocity(depth) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "depth",
    [0.01, 0.1, 1.0, 5.0, 20.0, 100.0],
)
def test_shallow_water_group_velocity(depth):
    expected = np.sqrt(G * depth)

    assert shallow_water_group_velocity(depth) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "kh",
    [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
)
def test_group_factor_analytical_formula(kh):
    expected = 0.5 * (
        1.0 + 2.0 * kh / np.sinh(2.0 * kh)
    )

    assert group_velocity_factor(kh) == pytest.approx(
        expected,
        rel=1e-13,
    )


def test_group_factor_zero_limit():
    assert group_velocity_factor(0.0) == 1.0


@pytest.mark.parametrize(
    "kh",
    [20.0, 100.0, 1000.0, 1e100, 1e308],
)
def test_group_factor_large_arguments(kh):
    with np.errstate(over="raise", invalid="raise"):
        result = group_velocity_factor(kh)

    assert result == 0.5


@pytest.mark.parametrize(
    "kh",
    [1e-15, 1e-12, 1e-9, 1e-6],
)
def test_group_factor_small_arguments(kh):
    result = group_velocity_factor(kh)

    assert result == pytest.approx(
        1.0,
        abs=1e-10,
    )


def test_group_factor_physical_bounds():
    kh = np.geomspace(1e-12, 1e6, 1000)

    result = group_velocity_factor(kh)

    assert np.all(result >= 0.5)
    assert np.all(result <= 1.0)


def test_group_factor_monotonicity():
    kh = np.geomspace(1e-8, 100.0, 1000)

    result = group_velocity_factor(kh)

    assert np.all(np.diff(result) <= 1e-14)


@pytest.mark.parametrize(
    "k",
    [0.01, 0.05, 0.1, 0.5, 1.0],
)
@pytest.mark.parametrize(
    "depth",
    [0.1, 1.0, 10.0, 100.0],
)
def test_phase_velocity_dispersion_identity(k, depth):
    omega = dispersion_angular_frequency(k, depth)

    expected = omega / k

    result = phase_velocity_from_wave_number(k, depth)

    assert result == pytest.approx(
        expected,
        rel=1e-12,
    )


@pytest.mark.parametrize(
    "k",
    [0.01, 0.05, 0.1, 0.5, 1.0],
)
@pytest.mark.parametrize(
    "depth",
    [0.1, 1.0, 10.0, 100.0],
)
def test_group_velocity_numerical_derivative(k, depth):
    delta = 1e-5 * k

    omega_plus = dispersion_angular_frequency(
        k + delta,
        depth,
    )

    omega_minus = dispersion_angular_frequency(
        k - delta,
        depth,
    )

    numerical = (
        omega_plus - omega_minus
    ) / (2.0 * delta)

    analytical = group_velocity(k, depth)

    assert analytical == pytest.approx(
        numerical,
        rel=1e-7,
    )


@pytest.mark.parametrize(
    "k",
    [0.01, 0.1, 1.0],
)
@pytest.mark.parametrize(
    "depth",
    [0.1, 10.0, 100.0],
)
def test_group_velocity_dispersion_derivative(k, depth):
    omega = dispersion_angular_frequency(k, depth)

    derivative = dispersion_derivative(k, depth)

    expected = derivative / (2.0 * omega)

    assert group_velocity(k, depth) == pytest.approx(
        expected,
        rel=1e-12,
    )


@pytest.mark.parametrize(
    "period",
    [2.0, 4.0, 8.0, 12.0, 20.0],
)
@pytest.mark.parametrize(
    "depth",
    [0.1, 1.0, 20.0, 100.0],
)
def test_phase_velocity_period_consistency(period, depth):
    length = solve_wavelength(period, depth)

    expected = phase_velocity(length, period)

    result = phase_velocity_from_period(period, depth)

    assert result == pytest.approx(
        expected,
        rel=1e-9,
    )


@pytest.mark.parametrize(
    "period",
    [2.0, 8.0, 20.0],
)
@pytest.mark.parametrize(
    "depth",
    [0.1, 20.0, 100.0],
)
def test_group_velocity_period_consistency(period, depth):
    k = solve_wave_number(period, depth)

    expected = group_velocity(k, depth)

    result = group_velocity_from_period(period, depth)

    assert result == pytest.approx(
        expected,
        rel=1e-12,
    )


@pytest.mark.parametrize(
    "method",
    ["newton", "bisection"],
)
def test_phase_velocity_solver_options(method):
    result = phase_velocity_from_period(
        8.0,
        20.0,
        method=method,
        tolerance=1e-9,
        max_iterations=100,
    )

    expected = phase_velocity_from_period(8.0, 20.0)

    assert result == pytest.approx(
        expected,
        rel=1e-8,
    )


@pytest.mark.parametrize(
    "method",
    ["newton", "bisection"],
)
def test_group_velocity_solver_options(method):
    result = group_velocity_from_period(
        8.0,
        20.0,
        method=method,
        tolerance=1e-9,
        max_iterations=100,
    )

    expected = group_velocity_from_period(8.0, 20.0)

    assert result == pytest.approx(
        expected,
        rel=1e-8,
    )


def test_exact_deep_water_phase_limit():
    result = phase_velocity_from_period(8.0, 10000.0)

    expected = deep_water_phase_velocity(8.0)

    assert result == pytest.approx(
        expected,
        rel=1e-10,
    )


def test_exact_deep_water_group_limit():
    result = group_velocity_from_period(8.0, 10000.0)

    expected = deep_water_group_velocity(8.0)

    assert result == pytest.approx(
        expected,
        rel=1e-10,
    )


def test_exact_shallow_water_phase_limit():
    result = phase_velocity_from_period(10.0, 0.0001)

    expected = shallow_water_phase_velocity(0.0001)

    assert result == pytest.approx(
        expected,
        rel=1e-5,
    )


def test_exact_shallow_water_group_limit():
    result = group_velocity_from_period(10.0, 0.0001)

    expected = shallow_water_group_velocity(0.0001)

    assert result == pytest.approx(
        expected,
        rel=1e-5,
    )


def test_group_velocity_physical_bounds():
    depths = np.geomspace(0.001, 10000.0, 500)

    cp = phase_velocity_from_period(8.0, depths)
    cg = group_velocity_from_period(8.0, depths)

    assert np.all(cg <= cp * (1.0 + 1e-12))
    assert np.all(cg >= 0.5 * cp * (1.0 - 1e-12))


def test_phase_velocity_increases_with_depth():
    depths = np.geomspace(0.001, 10000.0, 500)

    cp = phase_velocity_from_period(8.0, depths)

    assert np.all(np.diff(cp) >= -1e-8)


def test_group_velocity_intermediate_depth_maximum():
    depths = np.geomspace(0.01, 1000.0, 500)

    cg = group_velocity_from_period(8.0, depths)

    deep_limit = deep_water_group_velocity(8.0)

    # At fixed period, group speed can exceed its
    # deep-water limiting value in intermediate water.
    assert np.max(cg) > deep_limit
    assert 0 < np.argmax(cg) < len(depths) - 1


def test_group_factor_vectorisation():
    kh = np.array([0.0, 0.1, 1.0, 10.0, 1000.0])

    result = group_velocity_factor(kh)

    expected = np.array(
        [group_velocity_factor(x) for x in kh]
    )

    np.testing.assert_allclose(result, expected)


def test_phase_velocity_broadcasting():
    periods = np.array([[4.0], [8.0], [12.0]])
    depths = np.array([1.0, 10.0, 100.0])

    result = phase_velocity_from_period(periods, depths)

    assert result.shape == (3, 3)

    expected = np.array(
        [
            [
                phase_velocity_from_period(t, h)
                for h in depths
            ]
            for t in periods[:, 0]
        ]
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-9,
    )


def test_group_velocity_broadcasting():
    periods = np.array([[4.0], [8.0], [12.0]])
    depths = np.array([1.0, 10.0, 100.0])

    result = group_velocity_from_period(periods, depths)

    assert result.shape == (3, 3)

    expected = np.array(
        [
            [
                group_velocity_from_period(t, h)
                for h in depths
            ]
            for t in periods[:, 0]
        ]
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-9,
    )


def test_custom_gravity():
    gravity = 1.62
    depth = 10.0

    result = shallow_water_phase_velocity(
        depth,
        gravity,
    )

    assert result == pytest.approx(
        np.sqrt(gravity * depth)
    )


def test_gravity_broadcasting():
    result = phase_velocity_from_wave_number(
        0.1,
        20.0,
        [1.62, 3.71, 9.81],
    )

    assert result.shape == (3,)
    assert np.all(np.diff(result) > 0)


@pytest.mark.parametrize(
    "distance, speed, expected",
    [
        (0.0, 10.0, 0.0),
        (100.0, 10.0, 10.0),
        (1000.0, 5.0, 200.0),
        (10000.0, 2.0, 5000.0),
    ],
)
def test_wave_travel_time(distance, speed, expected):
    assert wave_travel_time(
        distance,
        speed,
    ) == pytest.approx(expected)


def test_travel_time_broadcasting():
    result = wave_travel_time(
        [100.0, 200.0, 300.0],
        10.0,
    )

    np.testing.assert_allclose(
        result,
        [10.0, 20.0, 30.0],
    )


@pytest.mark.parametrize(
    "function, arguments",
    [
        (phase_velocity_from_wave_number, (0.0, 10.0)),
        (phase_velocity_from_wave_number, (-1.0, 10.0)),
        (phase_velocity_from_wave_number, (0.1, 0.0)),
        (phase_velocity_from_wave_number, (0.1, -1.0)),
        (phase_velocity_from_wave_number, (0.1, 10.0, 0.0)),
        (phase_velocity_from_period, (0.0, 10.0)),
        (phase_velocity_from_period, (8.0, 0.0)),
        (group_velocity_factor, (-1.0,)),
        (group_velocity, (0.0, 10.0)),
        (group_velocity, (0.1, 0.0)),
        (group_velocity, (0.1, 10.0, -1.0)),
        (group_velocity_from_period, (-1.0, 10.0)),
        (group_velocity_from_period, (8.0, -1.0)),
        (deep_water_phase_velocity, (0.0,)),
        (deep_water_group_velocity, (-1.0,)),
        (deep_water_phase_velocity, (8.0, 0.0)),
        (shallow_water_phase_velocity, (0.0,)),
        (shallow_water_group_velocity, (-1.0,)),
        (shallow_water_phase_velocity, (10.0, 0.0)),
        (wave_travel_time, (-100.0, 10.0)),
        (wave_travel_time, (100.0, 0.0)),
        (wave_travel_time, (100.0, -1.0)),
    ],
)
def test_invalid_inputs(function, arguments):
    with pytest.raises(ValueError):
        function(*arguments)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_inputs(value):
    with pytest.raises(ValueError):
        group_velocity_factor(value)

    with pytest.raises(ValueError):
        phase_velocity_from_wave_number(value, 10.0)

    with pytest.raises(ValueError):
        group_velocity(0.1, value)

    with pytest.raises(ValueError):
        wave_travel_time(value, 10.0)


@pytest.mark.parametrize(
    "function",
    [
        phase_velocity_from_period,
        group_velocity_from_period,
    ],
)
def test_invalid_solver_method(function):
    with pytest.raises(ValueError):
        function(8.0, 20.0, method="invalid")


@pytest.mark.parametrize(
    "function",
    [
        phase_velocity_from_period,
        group_velocity_from_period,
    ],
)
def test_solver_non_convergence(function):
    with pytest.raises(RuntimeError):
        function(
            8.0,
            20.0,
            max_iterations=1,
        )


def test_scalar_output():
    assert isinstance(group_velocity_factor(1.0), float)

    assert isinstance(
        group_velocity_from_period(8.0, 20.0),
        float,
    )


def test_array_output():
    assert isinstance(
        group_velocity_factor([1.0]),
        np.ndarray,
    )

    assert isinstance(
        phase_velocity_from_period([8.0], 20.0),
        np.ndarray,
    )


def test_incompatible_shapes():
    with pytest.raises(ValueError):
        group_velocity(
            [0.1, 0.2],
            [1.0, 10.0, 100.0],
        )
