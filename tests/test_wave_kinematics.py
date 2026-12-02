"""Mathematical and physical validation of linear wave kinematics."""

import numpy as np
import pytest

from fluidmec.waves import (
    dispersion_angular_frequency,
    horizontal_orbital_amplitude,
    horizontal_particle_acceleration,
    horizontal_particle_velocity,
    orbital_acceleration_amplitudes,
    orbital_velocity_amplitudes,
    particle_acceleration,
    particle_displacement,
    particle_position,
    particle_velocity,
    solve_wave_number,
    surface_elevation_time_derivative,
    velocity_potential,
    vertical_orbital_amplitude,
    vertical_particle_acceleration,
    vertical_particle_velocity,
)

G = 9.81
A = 1.0
T = 8.0
H = 20.0
K = solve_wave_number(T, H, G)
OMEGA = dispersion_angular_frequency(K, H, G)
L = 2.0 * np.pi / K


@pytest.mark.parametrize("z", [-20.0, -15.0, -5.0, 0.0])
@pytest.mark.parametrize("x", [0.0, 5.0, 10.0, 20.0])
@pytest.mark.parametrize("t", [0.0, 1.0, 2.0, 4.0])
def test_velocity_against_direct_formula(z, x, t):
    theta = K * x - OMEGA * t

    expected_u = A * OMEGA * np.cosh(K * (z + H)) / np.sinh(K * H) * np.cos(theta)

    expected_w = A * OMEGA * np.sinh(K * (z + H)) / np.sinh(K * H) * np.sin(theta)

    u, w = particle_velocity(A, x, z, t, K, H, G)

    np.testing.assert_allclose(
        [u, w],
        [expected_u, expected_w],
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
@pytest.mark.parametrize("x", [0.0, 5.0, 10.0])
@pytest.mark.parametrize("t", [0.0, 1.0, 3.0])
def test_acceleration_against_direct_formula(z, x, t):
    theta = K * x - OMEGA * t

    expected_ax = A * OMEGA**2 * np.cosh(K * (z + H)) / np.sinh(K * H) * np.sin(theta)

    expected_az = -A * OMEGA**2 * np.sinh(K * (z + H)) / np.sinh(K * H) * np.cos(theta)

    actual = particle_acceleration(A, x, z, t, K, H, G)

    np.testing.assert_allclose(
        actual,
        [expected_ax, expected_az],
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("x", [0.0, 5.0, 20.0])
@pytest.mark.parametrize("t", [0.0, 1.0, 2.0, 4.0])
def test_seabed_boundary_conditions(x, t):
    _, w = particle_velocity(A, x, -H, t, K, H)
    _, az = particle_acceleration(A, x, -H, t, K, H)
    _, zeta = particle_displacement(A, x, -H, t, K, H)

    assert w == 0.0
    assert az == 0.0
    assert zeta == 0.0


@pytest.mark.parametrize("x", [0.0, 5.0, 15.0])
@pytest.mark.parametrize("t", [0.0, 1.0, 3.0])
def test_surface_kinematic_boundary_condition(x, t):
    _, w = particle_velocity(A, x, 0.0, t, K, H)

    eta_t = surface_elevation_time_derivative(A, x, t, K, OMEGA)

    assert w == pytest.approx(eta_t, abs=1e-12)


@pytest.mark.parametrize("z", [-15.0, -10.0, -5.0])
@pytest.mark.parametrize("x", [0.0, 10.0, 20.0])
def test_velocity_from_potential_gradient(z, x):
    delta = 1e-3
    t = 1.5

    phi_x_plus = velocity_potential(A, x + delta, z, t, K, H)
    phi_x_minus = velocity_potential(A, x - delta, z, t, K, H)

    phi_z_plus = velocity_potential(A, x, z + delta, t, K, H)
    phi_z_minus = velocity_potential(A, x, z - delta, t, K, H)

    numerical_u = (phi_x_plus - phi_x_minus) / (2 * delta)
    numerical_w = (phi_z_plus - phi_z_minus) / (2 * delta)

    u, w = particle_velocity(A, x, z, t, K, H)

    np.testing.assert_allclose(
        [u, w],
        [numerical_u, numerical_w],
        rtol=1e-7,
        atol=1e-8,
    )


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
@pytest.mark.parametrize("t", [0.0, 1.0, 2.0, 3.0])
def test_acceleration_from_velocity_derivative(z, t):
    dt = 1e-4
    x = 10.0

    plus = np.asarray(particle_velocity(A, x, z, t + dt, K, H))
    minus = np.asarray(particle_velocity(A, x, z, t - dt, K, H))

    numerical = (plus - minus) / (2 * dt)
    analytical = particle_acceleration(A, x, z, t, K, H)

    np.testing.assert_allclose(analytical, numerical, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
@pytest.mark.parametrize("t", [0.0, 1.0, 2.0, 3.0])
def test_velocity_from_displacement_derivative(z, t):
    dt = 1e-4
    x = 10.0

    plus = np.asarray(particle_displacement(A, x, z, t + dt, K, H))
    minus = np.asarray(particle_displacement(A, x, z, t - dt, K, H))

    numerical = (plus - minus) / (2 * dt)
    analytical = particle_velocity(A, x, z, t, K, H)

    np.testing.assert_allclose(analytical, numerical, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("z", [-15.0, -10.0, -5.0])
@pytest.mark.parametrize("x", [0.0, 10.0, 20.0])
def test_incompressibility_and_irrotationality(z, x):
    delta = 1e-3
    t = 1.0

    plus_x = np.asarray(particle_velocity(A, x + delta, z, t, K, H))
    minus_x = np.asarray(particle_velocity(A, x - delta, z, t, K, H))
    plus_z = np.asarray(particle_velocity(A, x, z + delta, t, K, H))
    minus_z = np.asarray(particle_velocity(A, x, z - delta, t, K, H))

    du_dx, dw_dx = (plus_x - minus_x) / (2 * delta)
    du_dz, dw_dz = (plus_z - minus_z) / (2 * delta)

    assert abs(du_dx + dw_dz) < 1e-8
    assert abs(dw_dx - du_dz) < 1e-8


@pytest.mark.parametrize("z", [-19.0, -15.0, -10.0, -5.0, 0.0])
def test_elliptical_orbit(z):
    times = np.linspace(0.0, T, 200)

    ax = horizontal_orbital_amplitude(A, K, z, H)
    az = vertical_orbital_amplitude(A, K, z, H)

    xi, zeta = particle_displacement(A, 10.0, z, times, K, H)

    ellipse = (xi / ax) ** 2 + (zeta / az) ** 2

    np.testing.assert_allclose(ellipse, 1.0, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
@pytest.mark.parametrize("x", [0.0, 5.0, 10.0])
def test_orbit_periodicity(z, x):
    period = 2.0 * np.pi / OMEGA

    initial = particle_position(A, x, z, 0.0, K, H)
    final = particle_position(A, x, z, period, K, H)

    np.testing.assert_allclose(initial, final, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
def test_velocity_amplitudes(z):
    period = 2.0 * np.pi / OMEGA
    times = np.linspace(0.0, period, 1001)

    u, w = particle_velocity(A, 0.0, z, times, K, H)

    u_max, w_max = orbital_velocity_amplitudes(A, K, z, H)

    assert np.max(np.abs(u)) == pytest.approx(u_max)
    assert np.max(np.abs(w)) == pytest.approx(w_max)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
def test_acceleration_amplitudes(z):
    period = 2.0 * np.pi / OMEGA
    times = np.linspace(0.0, period, 1001)

    ax, az = particle_acceleration(A, 0.0, z, times, K, H)

    ax_max, az_max = orbital_acceleration_amplitudes(A, K, z, H)

    assert np.max(np.abs(ax)) == pytest.approx(ax_max)
    assert np.max(np.abs(az)) == pytest.approx(az_max)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
def test_component_wrappers(z):
    args = (A, 10.0, z, 1.0, K, H)

    u, w = particle_velocity(*args)
    ax, az = particle_acceleration(*args)

    assert horizontal_particle_velocity(*args) == u
    assert vertical_particle_velocity(*args) == w
    assert horizontal_particle_acceleration(*args) == ax
    assert vertical_particle_acceleration(*args) == az


@pytest.mark.parametrize("z", [-10.0, -5.0, -1.0, 0.0])
def test_deep_water_limit(z):
    k = 0.1
    h = 100000.0

    with np.errstate(over="raise", invalid="raise"):
        ax = horizontal_orbital_amplitude(A, k, z, h)
        az = vertical_orbital_amplitude(A, k, z, h)

        u, w = particle_velocity(A, 5.0, z, 1.0, k, h)

    expected = A * np.exp(k * z)

    assert ax == pytest.approx(expected, rel=1e-12)
    assert az == pytest.approx(expected, rel=1e-12)
    assert np.isfinite(u)
    assert np.isfinite(w)


@pytest.mark.parametrize("z", [-2.0, -1.5, -1.0, -0.5, 0.0])
def test_shallow_water_horizontal_velocity(z):
    k = 1e-5
    h = 2.0
    a = 0.001

    u_max, _ = orbital_velocity_amplitudes(a, k, z, h)

    expected = a * np.sqrt(G / h)

    assert u_max == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
def test_zero_amplitude(z):
    args = (0.0, 10.0, z, 1.0, K, H)

    assert particle_velocity(*args) == (0.0, 0.0)
    assert particle_acceleration(*args) == (0.0, 0.0)
    assert particle_displacement(*args) == (0.0, 0.0)
    assert particle_position(*args) == (10.0, z)


def test_vectorised_spatial_grid():
    x = np.linspace(0.0, L, 50)
    z = np.linspace(-H, 0.0, 30)

    X, Z = np.meshgrid(x, z)

    u, w = particle_velocity(A, X, Z, 0.0, K, H)

    assert u.shape == (30, 50)
    assert w.shape == (30, 50)
    assert np.all(np.isfinite(u))
    assert np.all(np.isfinite(w))


def test_vectorised_time_depth_grid():
    z = np.linspace(-H, 0.0, 30)[:, None]
    t = np.linspace(0.0, T, 100)[None, :]

    ax, az = particle_acceleration(A, 0.0, z, t, K, H)

    assert ax.shape == (30, 100)
    assert az.shape == (30, 100)


def test_broadcasting_multiple_wave_cases():
    amplitudes = np.array([0.5, 1.0, 1.5])[:, None]
    depths = np.array([10.0, 20.0, 30.0])[:, None]
    periods = np.array([6.0, 8.0, 10.0])[:, None]

    k = solve_wave_number(periods, depths)
    times = np.linspace(0.0, 10.0, 40)[None, :]

    u, w = particle_velocity(amplitudes, 0.0, -5.0, times, k, depths)

    assert u.shape == (3, 40)
    assert w.shape == (3, 40)


def test_scalar_return_types():
    u, w = particle_velocity(A, 0.0, -5.0, 0.0, K, H)

    assert isinstance(u, float)
    assert isinstance(w, float)


def test_phase_offset():
    shifted = particle_velocity(
        A,
        0.0,
        -5.0,
        0.0,
        K,
        H,
        phase_offset=np.pi / 2,
    )

    equivalent = particle_velocity(A, np.pi / (2 * K), -5.0, 0.0, K, H)

    np.testing.assert_allclose(shifted, equivalent, atol=1e-12)


def test_custom_gravity():
    gravity = 3.71
    k = solve_wave_number(T, H, gravity)

    omega = dispersion_angular_frequency(k, H, gravity)
    ax = horizontal_orbital_amplitude(A, k, -5.0, H)

    u, _ = particle_velocity(A, 0.0, -5.0, 0.0, k, H, gravity)

    assert u == pytest.approx(omega * ax)


def test_particle_position_consistency():
    xi, zeta = particle_displacement(A, 10.0, -5.0, 1.0, K, H)

    xp, zp = particle_position(A, 10.0, -5.0, 1.0, K, H)

    assert xp == pytest.approx(10.0 + xi)
    assert zp == pytest.approx(-5.0 + zeta)


def test_surface_particle_can_move_above_mean_water_level():
    _, zp = particle_position(A, 0.0, 0.0, 0.0, K, H)

    assert zp == pytest.approx(A)


@pytest.mark.parametrize(
    "index,value",
    [
        (0, -1.0),
        (0, np.nan),
        (0, np.inf),
        (1, np.nan),
        (2, 0.1),
        (2, -21.0),
        (2, np.inf),
        (3, np.nan),
        (4, 0.0),
        (4, -0.1),
        (4, np.inf),
        (5, 0.0),
        (5, -20.0),
        (5, np.nan),
        (6, 0.0),
        (6, -9.81),
        (6, np.inf),
    ],
)
def test_invalid_inputs(index, value):
    args = [A, 0.0, -5.0, 0.0, K, H, G]
    args[index] = value

    with pytest.raises(ValueError):
        particle_velocity(*args)


def test_invalid_phase_offset():
    with pytest.raises(ValueError):
        particle_velocity(
            A,
            0.0,
            -5.0,
            0.0,
            K,
            H,
            phase_offset=np.nan,
        )


def test_invalid_broadcasting():
    with pytest.raises(ValueError):
        particle_velocity(A, np.ones(3), -5.0, np.ones(4), K, H)


def test_orbital_amplitude_overflow():
    with pytest.raises(ValueError):
        horizontal_orbital_amplitude(1e308, 1e-4, 0.0, 1.0)


def test_dimensionless_depth_underflow():
    with pytest.raises(ValueError):
        horizontal_orbital_amplitude(A, 1e-300, 0.0, 1e-300)


def test_velocity_overflow():
    with pytest.raises(ValueError):
        particle_velocity(1e308, 0.0, 0.0, 0.0, 10.0, 20.0)
