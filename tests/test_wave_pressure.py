"""Scientific validation of linear wave pressure and reconstruction."""

import numpy as np
import pytest

from fluidmec.waves import (
    dispersion_angular_frequency,
    extract_wave_pressure,
    particle_acceleration,
    pressure_correction_factor,
    pressure_response_factor,
    pressure_response_factor_from_period,
    solve_wave_number,
    surface_elevation,
    surface_elevation_from_pressure,
    velocity_potential,
    wave_absolute_pressure,
    wave_dynamic_pressure,
    wave_gauge_pressure,
    wave_height_from_pressure_amplitude,
    wave_height_from_pressure_range,
    wave_hydrostatic_pressure,
    wave_pressure_amplitude,
)

RHO = 1025.0
G = 9.81
PATM = 101325.0

A = 1.0
T = 8.0
H = 20.0

K = solve_wave_number(T, H, G)
OMEGA = dispersion_angular_frequency(K, H, G)
L = 2.0 * np.pi / K
PERIOD = 2.0 * np.pi / OMEGA


@pytest.mark.parametrize("z", [0.0, -1.0, -5.0, -20.0])
@pytest.mark.parametrize("rho", [998.2, 1000.0, 1025.0])
def test_hydrostatic_pressure(z, rho):
    actual = wave_hydrostatic_pressure(z, rho, G)

    assert actual == pytest.approx(-rho * G * z)


@pytest.mark.parametrize("k", [0.001, 0.01, 0.1, 1.0])
@pytest.mark.parametrize("z", [-20.0, -15.0, -5.0, 0.0])
def test_pressure_response_direct_formula(k, z):
    expected = np.cosh(k * (z + H)) / np.cosh(k * H)

    actual = pressure_response_factor(k, z, H)

    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("k", [1e-8, 0.001, 0.1, 1.0, 100.0, 1e308])
def test_surface_pressure_response(k):
    assert pressure_response_factor(k, 0.0, H) == pytest.approx(1.0)


@pytest.mark.parametrize("k", [0.001, 0.01, 0.1, 1.0])
def test_seabed_pressure_response(k):
    expected = 1.0 / np.cosh(k * H)

    assert pressure_response_factor(k, -H, H) == pytest.approx(expected)


@pytest.mark.parametrize("period", [4.0, 6.0, 8.0, 12.0])
@pytest.mark.parametrize("method", ["newton", "bisection"])
def test_pressure_response_from_period(period, method):
    k = solve_wave_number(period, H)

    expected = pressure_response_factor(k, -5.0, H)

    actual = pressure_response_factor_from_period(period, -5.0, H, method=method)

    assert actual == pytest.approx(expected, rel=1e-8, abs=1e-12)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
@pytest.mark.parametrize("x", [0.0, 5.0, 10.0, 20.0])
@pytest.mark.parametrize("t", [0.0, 1.0, 2.0, 4.0])
def test_dynamic_pressure_direct_formula(z, x, t):
    theta = K * x - OMEGA * t

    expected = RHO * G * A * np.cosh(K * (z + H)) / np.cosh(K * H) * np.cos(theta)

    actual = wave_dynamic_pressure(A, x, z, t, K, H, RHO, G)

    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-9)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
@pytest.mark.parametrize("x", [0.0, 5.0, 15.0])
def test_unsteady_bernoulli_pressure(z, x):
    t = 1.0
    dt = 1e-4

    phi_plus = velocity_potential(A, x, z, t + dt, K, H, G)

    phi_minus = velocity_potential(A, x, z, t - dt, K, H, G)

    expected = -RHO * (phi_plus - phi_minus) / (2.0 * dt)

    actual = wave_dynamic_pressure(A, x, z, t, K, H, RHO, G)

    assert actual == pytest.approx(expected, rel=1e-7, abs=1e-5)


@pytest.mark.parametrize("z", [-15.0, -10.0, -5.0])
@pytest.mark.parametrize("x", [0.0, 5.0, 15.0])
def test_linear_momentum_equations(z, x):
    delta = 1e-3
    t = 1.0

    px_plus = wave_dynamic_pressure(A, x + delta, z, t, K, H)

    px_minus = wave_dynamic_pressure(A, x - delta, z, t, K, H)

    pz_plus = wave_dynamic_pressure(A, x, z + delta, t, K, H)

    pz_minus = wave_dynamic_pressure(A, x, z - delta, t, K, H)

    dp_dx = (px_plus - px_minus) / (2 * delta)
    dp_dz = (pz_plus - pz_minus) / (2 * delta)

    ax, az = particle_acceleration(A, x, z, t, K, H)

    np.testing.assert_allclose(
        [dp_dx, dp_dz],
        [-RHO * ax, -RHO * az],
        rtol=1e-7,
        atol=1e-5,
    )


@pytest.mark.parametrize("x", [0.0, 5.0, 10.0])
@pytest.mark.parametrize("t", [0.0, 1.0, 3.0])
def test_surface_dynamic_pressure(x, t):
    eta = surface_elevation(A, x, t, K, OMEGA)

    pressure = wave_dynamic_pressure(A, x, 0.0, t, K, H)

    assert pressure == pytest.approx(RHO * G * eta, abs=1e-9)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
@pytest.mark.parametrize("t", [0.0, 1.0, 3.0])
def test_pressure_decomposition(z, t):
    args = (A, 5.0, z, t, K, H)

    hydrostatic = wave_hydrostatic_pressure(z)
    dynamic = wave_dynamic_pressure(*args)
    gauge = wave_gauge_pressure(*args)
    absolute = wave_absolute_pressure(*args)

    assert gauge == pytest.approx(hydrostatic + dynamic)

    assert absolute == pytest.approx(PATM + hydrostatic + dynamic)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
def test_pressure_periodicity(z):
    initial = wave_dynamic_pressure(A, 5.0, z, 0.0, K, H)

    final = wave_dynamic_pressure(A, 5.0, z, PERIOD, K, H)

    assert final == pytest.approx(initial, abs=1e-9)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
def test_pressure_amplitude(z):
    t = np.linspace(0.0, PERIOD, 1001)

    pressure = wave_dynamic_pressure(A, 0.0, z, t, K, H)

    expected = wave_pressure_amplitude(A, K, z, H)

    assert np.max(np.abs(pressure)) == pytest.approx(expected)

    assert np.ptp(pressure) == pytest.approx(2.0 * expected)


@pytest.mark.parametrize("a", [0.0, 0.1, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
def test_wave_height_amplitude_roundtrip(a, z):
    pressure = wave_pressure_amplitude(a, K, z, H)

    recovered = wave_height_from_pressure_amplitude(pressure, K, z, H)

    assert recovered == pytest.approx(2.0 * a, abs=1e-12)


@pytest.mark.parametrize("a", [0.0, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
def test_wave_height_range_roundtrip(a, z):
    pressure_range = 2.0 * wave_pressure_amplitude(a, K, z, H)

    recovered = wave_height_from_pressure_range(pressure_range, K, z, H)

    assert recovered == pytest.approx(2.0 * a, abs=1e-12)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
@pytest.mark.parametrize("x", [0.0, 5.0, 15.0])
def test_surface_elevation_reconstruction(z, x):
    t = np.linspace(0.0, PERIOD, 200)

    pressure = wave_dynamic_pressure(A, x, z, t, K, H)

    reconstructed = surface_elevation_from_pressure(pressure, K, z, H)

    expected = surface_elevation(A, x, t, K, OMEGA)

    np.testing.assert_allclose(
        reconstructed,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
def test_gauge_sensor_pressure_extraction(z):
    t = np.linspace(0.0, PERIOD, 100)

    measured = wave_gauge_pressure(A, 0.0, z, t, K, H)

    expected = wave_dynamic_pressure(A, 0.0, z, t, K, H)

    extracted = extract_wave_pressure(measured, z)

    np.testing.assert_allclose(extracted, expected, atol=1e-9)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
def test_absolute_sensor_pressure_extraction(z):
    t = np.linspace(0.0, PERIOD, 100)

    measured = wave_absolute_pressure(A, 0.0, z, t, K, H)

    expected = wave_dynamic_pressure(A, 0.0, z, t, K, H)

    extracted = extract_wave_pressure(
        measured,
        z,
        atmospheric_pressure=PATM,
    )

    np.testing.assert_allclose(extracted, expected, atol=1e-9)


@pytest.mark.parametrize("z", [-10.0, -5.0, -1.0, 0.0])
def test_deep_water_limit(z):
    k = 0.1
    h = 100000.0

    with np.errstate(over="raise", invalid="raise"):
        actual = pressure_response_factor(k, z, h)

    assert actual == pytest.approx(np.exp(k * z), rel=1e-12)


@pytest.mark.parametrize("z", [-2.0, -1.5, -1.0, -0.5, 0.0])
def test_shallow_water_limit(z):
    k = 1e-5
    h = 2.0

    actual = pressure_response_factor(k, z, h)

    assert actual == pytest.approx(1.0, rel=1e-8)


def test_response_monotonic_with_elevation():
    z = np.linspace(-H, 0.0, 200)

    kp = pressure_response_factor(K, z, H)

    assert np.all(np.diff(kp) >= 0.0)
    assert np.all(kp >= 0.0)
    assert np.all(kp <= 1.0)


@pytest.mark.parametrize("z", [-20.0, -10.0, -5.0, 0.0])
def test_pressure_correction_factor(z):
    kp = pressure_response_factor(K, z, H)

    correction = pressure_correction_factor(K, z, H)

    assert kp * correction == pytest.approx(1.0)


def test_reject_excessive_pressure_correction():
    with pytest.raises(ValueError, match="threshold"):
        pressure_correction_factor(1.0, -20.0, 20.0)


def test_custom_pressure_response_threshold():
    k = 0.2
    h = 20.0
    z = -h

    kp = pressure_response_factor(k, z, h)

    assert kp < 0.1

    correction = pressure_correction_factor(k, z, h, minimum_response=0.01)

    assert correction == pytest.approx(1.0 / kp)


def test_threshold_equality_is_accepted():
    correction = pressure_correction_factor(K, 0.0, H, minimum_response=1.0)

    assert correction == 1.0


def test_underflowed_response_is_rejected():
    kp = pressure_response_factor(1.0, -10000.0, 10000.0)

    assert kp == 0.0

    with pytest.raises(ValueError):
        pressure_correction_factor(1.0, -10000.0, 10000.0)


@pytest.mark.parametrize(
    "threshold",
    [
        0.0,
        -0.1,
        1.1,
        np.nan,
        np.inf,
        [0.1, 0.2],
    ],
)
def test_invalid_reconstruction_threshold(threshold):
    with pytest.raises(ValueError):
        pressure_correction_factor(
            K,
            -5.0,
            H,
            minimum_response=threshold,
        )


def test_vectorised_spatial_pressure():
    x = np.linspace(0.0, L, 50)
    z = np.linspace(-H, 0.0, 30)

    X, Z = np.meshgrid(x, z)

    pressure = wave_dynamic_pressure(A, X, Z, 0.0, K, H)

    assert pressure.shape == (30, 50)
    assert np.all(np.isfinite(pressure))


def test_vectorised_time_depth_pressure():
    z = np.linspace(-H, 0.0, 30)[:, None]
    t = np.linspace(0.0, T, 100)[None, :]

    pressure = wave_gauge_pressure(A, 0.0, z, t, K, H)

    assert pressure.shape == (30, 100)


def test_multiple_wave_cases():
    periods = np.array([6.0, 8.0, 10.0])[:, None]
    depths = np.array([10.0, 20.0, 30.0])[:, None]

    k = solve_wave_number(periods, depths)

    times = np.linspace(0.0, 10.0, 40)[None, :]

    pressure = wave_dynamic_pressure(A, 0.0, -5.0, times, k, depths)

    assert pressure.shape == (3, 40)


def test_scalar_return_types():
    assert isinstance(
        pressure_response_factor(K, -5.0, H),
        float,
    )

    assert isinstance(
        wave_dynamic_pressure(A, 0.0, -5.0, 0.0, K, H),
        float,
    )


def test_custom_density_and_gravity():
    rho = 998.2
    gravity = 3.71

    k = solve_wave_number(T, H, gravity)

    pressure = wave_dynamic_pressure(A, 0.0, 0.0, 0.0, k, H, rho, gravity)

    assert pressure == pytest.approx(rho * gravity * A)


def test_phase_offset():
    shifted = wave_dynamic_pressure(
        A,
        0.0,
        -5.0,
        0.0,
        K,
        H,
        phase_offset=np.pi / 2,
    )

    equivalent = wave_dynamic_pressure(A, np.pi / (2 * K), -5.0, 0.0, K, H)

    assert shifted == pytest.approx(equivalent, abs=1e-9)


def test_custom_atmospheric_pressure():
    atmospheric = 98000.0

    args = (A, 0.0, -5.0, 0.0, K, H)

    gauge = wave_gauge_pressure(*args)

    absolute = wave_absolute_pressure(*args, atmospheric_pressure=atmospheric)

    assert absolute == pytest.approx(gauge + atmospheric)


@pytest.mark.parametrize("z", [-20.0, -5.0, 0.0])
def test_zero_wave_amplitude(z):
    args = (0.0, 0.0, z, 0.0, K, H)

    assert wave_dynamic_pressure(*args) == 0.0

    assert wave_gauge_pressure(*args) == pytest.approx(wave_hydrostatic_pressure(z))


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
        (6, -1025.0),
        (6, np.inf),
        (7, 0.0),
        (7, -9.81),
        (7, np.inf),
    ],
)
def test_invalid_wave_pressure_inputs(index, value):
    args = [A, 0.0, -5.0, 0.0, K, H, RHO, G]
    args[index] = value

    with pytest.raises(ValueError):
        wave_dynamic_pressure(*args)


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_invalid_pressure_amplitude(value):
    with pytest.raises(ValueError):
        wave_height_from_pressure_amplitude(value, K, -5.0, H)


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_invalid_pressure_range(value):
    with pytest.raises(ValueError):
        wave_height_from_pressure_range(value, K, -5.0, H)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_invalid_pressure_perturbation(value):
    with pytest.raises(ValueError):
        surface_elevation_from_pressure(value, K, -5.0, H)


def test_invalid_hydrostatic_elevation():
    with pytest.raises(ValueError):
        wave_hydrostatic_pressure(1.0)


def test_invalid_atmospheric_pressure():
    with pytest.raises(ValueError):
        wave_absolute_pressure(
            A,
            0.0,
            -5.0,
            0.0,
            K,
            H,
            atmospheric_pressure=-1.0,
        )


def test_invalid_broadcasting():
    with pytest.raises(ValueError):
        wave_dynamic_pressure(A, np.ones(3), -5.0, np.ones(4), K, H)


def test_hydrostatic_overflow():
    with pytest.raises(ValueError):
        wave_hydrostatic_pressure(-1e308)


def test_wave_pressure_overflow():
    with pytest.raises(ValueError):
        wave_pressure_amplitude(1e308, K, 0.0, H)


def test_specific_weight_overflow():
    with pytest.raises(ValueError):
        wave_hydrostatic_pressure(-1.0, density=1e308, gravity=10.0)


def test_reconstruction_overflow():
    with pytest.raises(ValueError):
        surface_elevation_from_pressure(
            1e308,
            K,
            0.0,
            H,
            density=1e-100,
            gravity=1.0,
        )


def test_signed_pressure_reconstruction():
    pressure = np.array([-1000.0, 0.0, 1000.0])

    eta = surface_elevation_from_pressure(pressure, K, -5.0, H)

    assert eta[0] < 0.0
    assert eta[1] == 0.0
    assert eta[2] > 0.0
    assert eta[0] == pytest.approx(-eta[2])


def test_time_varying_atmospheric_reference():
    times = np.linspace(0.0, PERIOD, 100)

    atmospheric = PATM + 100.0 * np.sin(times)

    measured = wave_absolute_pressure(
        A,
        0.0,
        -5.0,
        times,
        K,
        H,
        atmospheric_pressure=atmospheric,
    )

    extracted = extract_wave_pressure(
        measured,
        -5.0,
        atmospheric_pressure=atmospheric,
    )

    expected = wave_dynamic_pressure(A, 0.0, -5.0, times, K, H)

    np.testing.assert_allclose(extracted, expected, atol=1e-9)


def test_invalid_extraction_pressure():
    with pytest.raises(ValueError):
        extract_wave_pressure(np.nan, -5.0)


def test_invalid_phase_offset():
    with pytest.raises(ValueError):
        wave_dynamic_pressure(
            A,
            0.0,
            -5.0,
            0.0,
            K,
            H,
            phase_offset=np.nan,
        )
