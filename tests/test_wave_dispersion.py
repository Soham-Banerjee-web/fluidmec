"""Mathematical tests for linear wave dispersion."""

import numpy as np
import pytest

from fluidmec.waves import (
    angular_frequency,
    deep_water_wave_number,
    deep_water_wavelength,
    dispersion_angular_frequency,
    dispersion_derivative,
    dispersion_period,
    dispersion_residual,
    shallow_water_wave_number,
    shallow_water_wavelength,
    solve_wave_number,
    solve_wavelength,
    wave_number,
)

G = 9.81


@pytest.mark.parametrize("period", [2.0, 5.0, 8.0, 15.0])
def test_deep_water_wave_number(period):
    expected = (2.0 * np.pi / period) ** 2 / G

    assert deep_water_wave_number(period) == pytest.approx(expected)


@pytest.mark.parametrize("period", [2.0, 5.0, 8.0, 15.0])
def test_deep_water_wavelength(period):
    expected = G * period**2 / (2.0 * np.pi)

    assert deep_water_wavelength(period) == pytest.approx(expected)


@pytest.mark.parametrize("period", [2.0, 8.0, 15.0])
@pytest.mark.parametrize("depth", [0.1, 1.0, 10.0])
def test_shallow_water_wave_number(period, depth):
    expected = 2.0 * np.pi / (period * np.sqrt(G * depth))

    assert shallow_water_wave_number(period, depth) == pytest.approx(expected)


@pytest.mark.parametrize("period", [2.0, 8.0, 15.0])
@pytest.mark.parametrize("depth", [0.1, 1.0, 10.0])
def test_shallow_water_wavelength(period, depth):
    expected = period * np.sqrt(G * depth)

    assert shallow_water_wavelength(period, depth) == pytest.approx(expected)


def test_residual_at_zero_wave_number():
    period = 8.0

    expected = -(angular_frequency(period) ** 2)

    assert dispersion_residual(0.0, period, 20.0) == pytest.approx(expected)


def test_derivative_at_zero():
    assert dispersion_derivative(0.0, 20.0) == 0.0


@pytest.mark.parametrize("k", [0.01, 0.1, 1.0, 10.0])
@pytest.mark.parametrize("depth", [0.1, 5.0, 100.0])
def test_analytical_derivative(k, depth):
    delta = 1e-6 * k

    forward = dispersion_residual(k + delta, 8.0, depth)

    backward = dispersion_residual(k - delta, 8.0, depth)

    numerical = (forward - backward) / (2.0 * delta)

    analytical = dispersion_derivative(k, depth)

    assert analytical == pytest.approx(
        numerical,
        rel=1e-5,
        abs=1e-7,
    )


@pytest.mark.parametrize("method", ["newton", "bisection"])
@pytest.mark.parametrize("period", [1.0, 4.0, 8.0, 20.0])
@pytest.mark.parametrize(
    "depth",
    [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
)
def test_dispersion_solver_residual(method, period, depth):
    k = solve_wave_number(
        period,
        depth,
        method=method,
    )

    omega = angular_frequency(period)

    residual = dispersion_residual(k, period, depth)

    assert k > 0

    assert abs(residual) / omega**2 <= 1.01e-10


@pytest.mark.parametrize("method", ["newton", "bisection"])
@pytest.mark.parametrize("kh", [0.001, 0.1, 1.0, 3.0, 20.0])
def test_manufactured_solution(method, kh):
    depth = 10.0
    expected_k = kh / depth

    omega = np.sqrt(G * expected_k * np.tanh(kh))

    period = 2.0 * np.pi / omega

    result = solve_wave_number(
        period,
        depth,
        method=method,
    )

    assert result == pytest.approx(
        expected_k,
        rel=1e-9,
    )


@pytest.mark.parametrize("period", [2.0, 5.0, 8.0, 20.0])
@pytest.mark.parametrize("depth", [0.1, 10.0, 100.0])
def test_solver_agreement(period, depth):
    newton = solve_wave_number(
        period,
        depth,
        method="newton",
    )

    bisection = solve_wave_number(
        period,
        depth,
        method="bisection",
    )

    assert newton == pytest.approx(
        bisection,
        rel=1e-9,
    )


def test_deep_water_limit():
    period = 8.0
    depth = 10000.0

    result = solve_wave_number(period, depth)
    expected = deep_water_wave_number(period)

    assert result == pytest.approx(
        expected,
        rel=1e-10,
    )


def test_shallow_water_limit():
    period = 10.0
    depth = 0.0001

    result = solve_wave_number(period, depth)

    expected = shallow_water_wave_number(
        period,
        depth,
    )

    assert result == pytest.approx(
        expected,
        rel=1e-5,
    )


def test_intermediate_water_benchmark():
    result = solve_wavelength(8.0, 20.0)

    assert 88.0 < result < 90.0


@pytest.mark.parametrize("period", [2.0, 8.0, 20.0])
@pytest.mark.parametrize("depth", [0.1, 10.0, 100.0])
def test_period_wavelength_round_trip(period, depth):
    length = solve_wavelength(period, depth)

    recovered_period = dispersion_period(
        length,
        depth,
    )

    assert recovered_period == pytest.approx(
        period,
        rel=1e-9,
    )


def test_dispersion_angular_frequency():
    period = 8.0
    depth = 20.0

    k = solve_wave_number(period, depth)

    result = dispersion_angular_frequency(k, depth)

    assert result == pytest.approx(
        angular_frequency(period),
        rel=1e-9,
    )


def test_wavelength_wave_number_consistency():
    k = solve_wave_number(8.0, 20.0)
    length = solve_wavelength(8.0, 20.0)

    assert wave_number(length) == pytest.approx(k)


def test_wavelength_increases_with_depth():
    depths = np.geomspace(0.01, 1000.0, 200)

    lengths = solve_wavelength(8.0, depths)

    # Allow small numerical differences in the deep limit.
    assert np.all(np.diff(lengths) >= -1e-8)


def test_wavelength_increases_with_period():
    periods = np.linspace(1.0, 30.0, 200)

    lengths = solve_wavelength(periods, 20.0)

    assert np.all(np.diff(lengths) > 0)


def test_wavelength_approximation_bounds():
    depths = np.geomspace(0.01, 1000.0, 100)
    period = 8.0

    exact = solve_wavelength(period, depths)

    deep = deep_water_wavelength(period)

    shallow = shallow_water_wavelength(
        period,
        depths,
    )

    assert np.all(exact <= deep * (1.0 + 1e-9))
    assert np.all(exact <= shallow * (1.0 + 1e-9))


@pytest.mark.parametrize("method", ["newton", "bisection"])
def test_vectorised_solver(method):
    periods = np.array([4.0, 8.0, 12.0])
    depths = np.array([5.0, 20.0, 50.0])

    result = solve_wave_number(
        periods,
        depths,
        method=method,
    )

    expected = [solve_wave_number(t, h, method=method) for t, h in zip(periods, depths)]

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-9,
    )


def test_broadcasting():
    periods = np.array([[4.0], [8.0], [12.0]])
    depths = np.array([1.0, 10.0, 100.0])

    result = solve_wave_number(periods, depths)

    assert result.shape == (3, 3)

    residual = dispersion_residual(
        result,
        periods,
        depths,
    )

    omega = angular_frequency(periods)

    assert np.all(np.abs(residual) / omega**2 <= 1.01e-10)


def test_custom_gravity():
    gravity = 1.62
    period = 8.0
    depth = 20.0

    k = solve_wave_number(
        period,
        depth,
        gravity,
    )

    residual = dispersion_residual(
        k,
        period,
        depth,
        gravity,
    )

    assert abs(residual) < 1e-9


def test_gravity_broadcasting():
    result = solve_wave_number(
        8.0,
        20.0,
        [1.62, 3.71, 9.81],
    )

    assert result.shape == (3,)
    assert np.all(np.diff(result) < 0)


@pytest.mark.parametrize(
    "function, arguments",
    [
        (solve_wave_number, (0.0, 20.0)),
        (solve_wave_number, (-1.0, 20.0)),
        (solve_wave_number, (8.0, 0.0)),
        (solve_wave_number, (8.0, -1.0)),
        (solve_wave_number, (8.0, 20.0, 0.0)),
        (solve_wavelength, (0.0, 20.0)),
        (dispersion_residual, (-1.0, 8.0, 20.0)),
        (dispersion_derivative, (-1.0, 20.0)),
        (dispersion_angular_frequency, (0.0, 20.0)),
        (dispersion_period, (0.0, 20.0)),
        (deep_water_wave_number, (0.0,)),
        (deep_water_wavelength, (-1.0,)),
        (shallow_water_wave_number, (8.0, 0.0)),
        (shallow_water_wavelength, (8.0, -1.0)),
    ],
)
def test_invalid_physical_inputs(function, arguments):
    with pytest.raises(ValueError):
        function(*arguments)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_inputs(value):
    with pytest.raises(ValueError):
        solve_wave_number(value, 20.0)

    with pytest.raises(ValueError):
        solve_wave_number(8.0, value)

    with pytest.raises(ValueError):
        solve_wave_number(8.0, 20.0, value)


@pytest.mark.parametrize(
    "method",
    ["invalid", "secant", "", None],
)
def test_invalid_method(method):
    with pytest.raises(ValueError):
        solve_wave_number(
            8.0,
            20.0,
            method=method,
        )


@pytest.mark.parametrize(
    "tolerance",
    [0.0, -1.0, 1.0, np.nan, np.inf, [1e-8]],
)
def test_invalid_tolerance(tolerance):
    with pytest.raises(ValueError):
        solve_wave_number(
            8.0,
            20.0,
            tolerance=tolerance,
        )


@pytest.mark.parametrize(
    "iterations",
    [0, -1, 1.5, True],
)
def test_invalid_iteration_limit(iterations):
    with pytest.raises(ValueError):
        solve_wave_number(
            8.0,
            20.0,
            max_iterations=iterations,
        )


@pytest.mark.parametrize("method", ["newton", "bisection"])
def test_non_convergence(method):
    with pytest.raises(RuntimeError, match="converge"):
        solve_wave_number(
            8.0,
            20.0,
            method=method,
            max_iterations=1,
        )


def test_custom_tolerance():
    period = 8.0
    depth = 20.0

    k = solve_wave_number(
        period,
        depth,
        tolerance=1e-6,
    )

    omega = angular_frequency(period)

    residual = dispersion_residual(k, period, depth)

    assert abs(residual) / omega**2 <= 1.01e-6


def test_incompatible_shapes():
    with pytest.raises(ValueError):
        solve_wave_number(
            [4.0, 8.0],
            [1.0, 10.0, 100.0],
        )


def test_scalar_output():
    assert isinstance(
        solve_wave_number(8.0, 20.0),
        float,
    )


def test_array_output():
    assert isinstance(
        solve_wave_number([8.0], 20.0),
        np.ndarray,
    )


def test_extreme_dimensionless_parameter():
    with pytest.raises(ValueError):
        solve_wave_number(1e-150, 1e100)


def test_underflow_dimensionless_parameter():
    with pytest.raises(ValueError):
        solve_wave_number(1e150, 1e-100)


def test_wavelength_solver_options():
    result = solve_wavelength(
        8.0,
        20.0,
        method="bisection",
        tolerance=1e-8,
        max_iterations=100,
    )

    assert result == pytest.approx(
        solve_wavelength(8.0, 20.0),
        rel=1e-7,
    )
