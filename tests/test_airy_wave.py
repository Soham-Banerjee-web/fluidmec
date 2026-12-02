"""Scientific validation of linear Airy wave theory."""

import numpy as np
import pytest

from fluidmec.waves import (
    angular_frequency,
    cosh_depth_factor,
    dispersion_angular_frequency,
    sinh_depth_factor,
    solve_wave_number,
    stream_function,
    stream_function_from_period,
    surface_elevation,
    surface_elevation_from_period,
    surface_elevation_time_derivative,
    velocity_potential,
    velocity_potential_from_period,
    wave_phase,
)

G = 9.81
A = 1.0
T = 8.0
H = 20.0
K = solve_wave_number(T, H)
OMEGA = dispersion_angular_frequency(K, H)
L = 2.0 * np.pi / K


@pytest.mark.parametrize("x", [-20.0, 0.0, 10.0, 100.0])
@pytest.mark.parametrize("time", [0.0, 1.0, 4.0, 8.0])
def test_wave_phase(x, time):
    expected = K * x - OMEGA * time

    assert wave_phase(x, time, K, OMEGA) == pytest.approx(expected)


def test_phase_offset():
    result = wave_phase(0.0, 0.0, K, OMEGA, np.pi)

    assert result == pytest.approx(np.pi)


@pytest.mark.parametrize(
    "phase, expected",
    [
        (0.0, A),
        (np.pi / 2.0, 0.0),
        (np.pi, -A),
        (3.0 * np.pi / 2.0, 0.0),
        (2.0 * np.pi, A),
    ],
)
def test_surface_elevation_characteristic_points(phase, expected):
    result = surface_elevation(A, 0.0, 0.0, K, OMEGA, phase)

    assert result == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("time", [0.0, 1.0, 3.0, 10.0])
def test_surface_elevation_spatial_periodicity(time):
    first = surface_elevation(A, 5.0, time, K, OMEGA)

    second = surface_elevation(A, 5.0 + L, time, K, OMEGA)

    assert first == pytest.approx(second, abs=1e-12)


@pytest.mark.parametrize("x", [0.0, 10.0, 20.0, 100.0])
def test_surface_elevation_temporal_periodicity(x):
    first = surface_elevation(A, x, 1.0, K, OMEGA)

    second = surface_elevation(A, x, 1.0 + 2.0 * np.pi / OMEGA, K, OMEGA)

    assert first == pytest.approx(second, abs=1e-12)


def test_surface_elevation_bounds():
    x = np.linspace(0.0, 10.0 * L, 1000)

    eta = surface_elevation(A, x, 0.0, K, OMEGA)

    assert np.all(np.abs(eta) <= A)


@pytest.mark.parametrize("period", [2.0, 5.0, 8.0, 15.0])
@pytest.mark.parametrize("depth", [0.5, 5.0, 20.0, 100.0])
def test_period_based_surface_elevation(period, depth):
    k = solve_wave_number(period, depth)
    omega = angular_frequency(period)

    expected = surface_elevation(A, 10.0, 2.0, k, omega)

    result = surface_elevation_from_period(A, 10.0, 2.0, period, depth)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize("k", [0.001, 0.01, 0.1, 1.0])
@pytest.mark.parametrize("fraction", [0.0, 0.25, 0.5, 1.0])
def test_cosh_depth_factor_analytical(k, fraction):
    z = -H * fraction

    expected = np.cosh(k * (z + H)) / np.cosh(k * H)

    assert cosh_depth_factor(k, z, H) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("k", [0.001, 0.01, 0.1, 1.0])
@pytest.mark.parametrize("fraction", [0.0, 0.25, 0.5, 1.0])
def test_sinh_depth_factor_analytical(k, fraction):
    z = -H * fraction

    expected = np.sinh(k * (z + H)) / np.cosh(k * H)

    assert sinh_depth_factor(k, z, H) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("k", [1e-8, 0.001, 0.1, 1.0, 100.0, 1e308])
def test_cosh_surface_boundary(k):
    assert cosh_depth_factor(k, 0.0, H) == pytest.approx(1.0)


@pytest.mark.parametrize("k", [1e-8, 0.001, 0.1, 1.0, 100.0, 1e308])
def test_sinh_seabed_boundary(k):
    assert sinh_depth_factor(k, -H, H) == 0.0


@pytest.mark.parametrize("k", [0.001, 0.1, 1.0, 100.0])
def test_sinh_surface_boundary(k):
    assert sinh_depth_factor(k, 0.0, H) == pytest.approx(np.tanh(k * H))


def test_depth_factor_bounds():
    z = np.linspace(-H, 0.0, 1000)

    c = cosh_depth_factor(K, z, H)
    s = sinh_depth_factor(K, z, H)

    assert np.all(c >= 0.0)
    assert np.all(c <= 1.0 + 1e-14)

    assert np.all(s >= 0.0)
    assert np.all(s <= c + 1e-14)


def test_depth_factor_monotonicity():
    z = np.linspace(-H, 0.0, 1000)

    c = cosh_depth_factor(K, z, H)
    s = sinh_depth_factor(K, z, H)

    assert np.all(np.diff(c) >= -1e-14)
    assert np.all(np.diff(s) >= -1e-14)


@pytest.mark.parametrize("z", [-10.0, -5.0, -1.0, 0.0])
def test_deep_water_cosh_limit(z):
    k = 0.1
    depth = 100000.0

    with np.errstate(over="raise", invalid="raise"):
        result = cosh_depth_factor(k, z, depth)

    assert result == pytest.approx(
        np.exp(k * z),
        rel=1e-12,
    )


@pytest.mark.parametrize("z", [-10.0, -5.0, -1.0, 0.0])
def test_deep_water_sinh_limit(z):
    k = 0.1
    depth = 100000.0

    with np.errstate(over="raise", invalid="raise"):
        result = sinh_depth_factor(k, z, depth)

    assert result == pytest.approx(
        np.exp(k * z),
        rel=1e-12,
    )


def test_sinh_near_seabed():
    z = -H + 1e-10

    expected = K * (z + H) / np.cosh(K * H)

    assert sinh_depth_factor(K, z, H) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("x", [0.0, 5.0, 20.0, 40.0])
@pytest.mark.parametrize("z", [-20.0, -10.0, 0.0])
def test_velocity_potential_formula(x, z):
    time = 1.5
    theta = K * x - OMEGA * time

    expected = G * A / OMEGA * np.cosh(K * (z + H)) / np.cosh(K * H) * np.sin(theta)

    result = velocity_potential(A, x, z, time, K, H)

    assert result == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("x", [0.0, 5.0, 20.0, 40.0])
@pytest.mark.parametrize("z", [-20.0, -10.0, 0.0])
def test_stream_function_formula(x, z):
    time = 1.5
    theta = K * x - OMEGA * time

    expected = G * A / OMEGA * np.sinh(K * (z + H)) / np.cosh(K * H) * np.cos(theta)

    result = stream_function(A, x, z, time, K, H)

    assert result == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("method", ["newton", "bisection"])
def test_period_based_velocity_potential(method):
    result = velocity_potential_from_period(
        A,
        10.0,
        -5.0,
        2.0,
        T,
        H,
        method=method,
    )

    expected = velocity_potential(A, 10.0, -5.0, 2.0, K, H)

    assert result == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("method", ["newton", "bisection"])
def test_period_based_stream_function(method):
    result = stream_function_from_period(
        A,
        10.0,
        -5.0,
        2.0,
        T,
        H,
        method=method,
    )

    expected = stream_function(A, 10.0, -5.0, 2.0, K, H)

    assert result == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("x", [5.0, 15.0, 25.0])
@pytest.mark.parametrize("z", [-15.0, -10.0, -5.0])
def test_laplace_equation(x, z):
    time = 1.0
    delta = 0.01

    def phi(xx, zz):
        return velocity_potential(A, xx, zz, time, K, H)

    centre = phi(x, z)

    phi_xx = (phi(x + delta, z) - 2.0 * centre + phi(x - delta, z)) / delta**2

    phi_zz = (phi(x, z + delta) - 2.0 * centre + phi(x, z - delta)) / delta**2

    assert abs(phi_xx + phi_zz) < 1e-7


@pytest.mark.parametrize("x", [0.0, 5.0, 20.0])
@pytest.mark.parametrize("time", [0.0, 1.0, 3.0])
def test_dynamic_free_surface_boundary(x, time):
    delta = 1e-4

    phi_plus = velocity_potential(A, x, 0.0, time + delta, K, H)

    phi_minus = velocity_potential(A, x, 0.0, time - delta, K, H)

    phi_t = (phi_plus - phi_minus) / (2.0 * delta)

    eta = surface_elevation(A, x, time, K, OMEGA)

    assert abs(phi_t + G * eta) < 1e-7


@pytest.mark.parametrize("x", [0.0, 5.0, 20.0])
@pytest.mark.parametrize("time", [0.0, 1.0, 3.0])
def test_kinematic_free_surface_boundary(x, time):
    delta = 1e-3

    # Second-order backward derivative at z = 0.
    phi_0 = velocity_potential(A, x, 0.0, time, K, H)

    phi_1 = velocity_potential(A, x, -delta, time, K, H)

    phi_2 = velocity_potential(A, x, -2.0 * delta, time, K, H)

    phi_z = (3.0 * phi_0 - 4.0 * phi_1 + phi_2) / (2.0 * delta)

    eta_t = surface_elevation_time_derivative(A, x, time, K, OMEGA)

    assert phi_z == pytest.approx(
        eta_t,
        abs=1e-7,
    )


@pytest.mark.parametrize("x", [0.0, 5.0, 20.0])
def test_impermeable_seabed(x):
    delta = 1e-3
    time = 1.0

    phi_0 = velocity_potential(A, x, -H, time, K, H)

    phi_1 = velocity_potential(A, x, -H + delta, time, K, H)

    phi_2 = velocity_potential(A, x, -H + 2.0 * delta, time, K, H)

    # Second-order forward derivative at the bed.
    phi_z = (-3.0 * phi_0 + 4.0 * phi_1 - phi_2) / (2.0 * delta)

    assert abs(phi_z) < 1e-7


def test_stream_function_zero_at_seabed():
    x = np.linspace(0.0, L, 100)

    psi = stream_function(A, x, -H, 0.0, K, H)

    np.testing.assert_allclose(psi, 0.0, atol=1e-12)


@pytest.mark.parametrize("x", [5.0, 15.0, 25.0])
@pytest.mark.parametrize("z", [-15.0, -10.0, -5.0])
def test_potential_stream_function_consistency(x, z):
    delta = 1e-3
    time = 1.0

    def phi(xx, zz):
        return velocity_potential(A, xx, zz, time, K, H)

    def psi(xx, zz):
        return stream_function(A, xx, zz, time, K, H)

    phi_x = (phi(x + delta, z) - phi(x - delta, z)) / (2.0 * delta)

    phi_z = (phi(x, z + delta) - phi(x, z - delta)) / (2.0 * delta)

    psi_x = (psi(x + delta, z) - psi(x - delta, z)) / (2.0 * delta)

    psi_z = (psi(x, z + delta) - psi(x, z - delta)) / (2.0 * delta)

    assert phi_x == pytest.approx(psi_z, abs=1e-7)

    assert phi_z == pytest.approx(-psi_x, abs=1e-7)


@pytest.mark.parametrize("time", [0.0, 1.0, 3.0, 5.0])
def test_surface_elevation_time_derivative(time):
    delta = 1e-4
    x = 10.0

    eta_plus = surface_elevation(A, x, time + delta, K, OMEGA)

    eta_minus = surface_elevation(A, x, time - delta, K, OMEGA)

    numerical = (eta_plus - eta_minus) / (2.0 * delta)

    analytical = surface_elevation_time_derivative(A, x, time, K, OMEGA)

    assert analytical == pytest.approx(numerical, abs=1e-8)


def test_zero_amplitude():
    assert surface_elevation(0.0, 10.0, 2.0, K, OMEGA) == 0.0

    assert velocity_potential(0.0, 10.0, -5.0, 2.0, K, H) == 0.0

    assert stream_function(0.0, 10.0, -5.0, 2.0, K, H) == 0.0


def test_wave_field_broadcasting():
    x = np.linspace(0.0, L, 50)
    z = np.linspace(-H, 0.0, 30)

    xx, zz = np.meshgrid(x, z)

    phi = velocity_potential(A, xx, zz, 0.0, K, H)

    psi = stream_function(A, xx, zz, 0.0, K, H)

    assert phi.shape == (30, 50)
    assert psi.shape == (30, 50)

    assert np.all(np.isfinite(phi))
    assert np.all(np.isfinite(psi))

    np.testing.assert_allclose(psi[0], 0.0, atol=1e-12)


def test_space_time_broadcasting():
    x = np.linspace(0.0, L, 50)
    time = np.linspace(0.0, T, 20)[:, None]

    result = surface_elevation(A, x, time, K, OMEGA)

    assert result.shape == (20, 50)


def test_custom_gravity():
    gravity = 3.71
    omega = dispersion_angular_frequency(K, H, gravity)

    result = velocity_potential(
        A,
        0.0,
        0.0,
        0.0,
        K,
        H,
        gravity,
        phase_offset=np.pi / 2.0,
    )

    assert result == pytest.approx(gravity * A / omega)


@pytest.mark.parametrize(
    "function, args",
    [
        (wave_phase, (0.0, 0.0, 0.0, OMEGA)),
        (wave_phase, (0.0, 0.0, K, -1.0)),
        (surface_elevation, (-1.0, 0.0, 0.0, K, OMEGA)),
        (cosh_depth_factor, (K, 1.0, H)),
        (cosh_depth_factor, (K, -21.0, H)),
        (cosh_depth_factor, (0.0, -5.0, H)),
        (sinh_depth_factor, (K, 1.0, H)),
        (sinh_depth_factor, (K, -21.0, H)),
        (sinh_depth_factor, (K, 0.0, 0.0)),
        (velocity_potential, (-1.0, 0.0, -5.0, 0.0, K, H)),
        (velocity_potential, (A, 0.0, 1.0, 0.0, K, H)),
        (stream_function, (-1.0, 0.0, -5.0, 0.0, K, H)),
        (stream_function, (A, 0.0, -21.0, 0.0, K, H)),
        (surface_elevation_from_period, (A, 0.0, 0.0, 0.0, H)),
        (velocity_potential_from_period, (A, 0.0, -5.0, 0.0, T, 0.0)),
        (stream_function_from_period, (A, 0.0, -5.0, 0.0, -1.0, H)),
        (surface_elevation_time_derivative, (-1.0, 0.0, 0.0, K, OMEGA)),
    ],
)
def test_invalid_inputs(function, args):
    with pytest.raises(ValueError):
        function(*args)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_inputs(value):
    with pytest.raises(ValueError):
        wave_phase(value, 0.0, K, OMEGA)

    with pytest.raises(ValueError):
        cosh_depth_factor(K, value, H)

    with pytest.raises(ValueError):
        surface_elevation(value, 0.0, 0.0, K, OMEGA)


def test_phase_overflow():
    with pytest.raises(ValueError, match="numerical range"):
        wave_phase(1e308, 0.0, 1e308, 1.0)


def test_surface_derivative_overflow():
    with pytest.raises(ValueError, match="numerical range"):
        surface_elevation_time_derivative(
            1e308,
            0.0,
            0.0,
            1.0,
            1e308,
            np.pi / 2.0,
        )


def test_invalid_broadcasting():
    with pytest.raises(ValueError):
        cosh_depth_factor(
            [0.1, 0.2],
            [-1.0, -2.0, -3.0],
            H,
        )


def test_scalar_output():
    assert isinstance(
        velocity_potential(A, 0.0, -5.0, 0.0, K, H),
        float,
    )

    assert isinstance(
        cosh_depth_factor(K, -5.0, H),
        float,
    )


def test_array_output():
    assert isinstance(
        stream_function(A, [0.0], -5.0, 0.0, K, H),
        np.ndarray,
    )
