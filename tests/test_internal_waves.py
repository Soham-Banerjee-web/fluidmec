"""Scientific tests for linear internal gravity waves."""

import numpy as np
import pytest

import fluidmec.buoyancy as b

LAYERS = (20.0, 80.0, 1000.0, 1025.0)
G = 9.81
DRHO = 25.0
GP = G * DRHO / 1025.0

C0 = np.sqrt(
    G * DRHO / (1000 / 20 + 1025 / 80)
)


@pytest.mark.parametrize(
    "h1,h2,expected",
    [
        (20, 80, 16),
        (50, 50, 25),
        (1, 1, 0.5),
        (80, 20, 16),
    ],
)
def test_effective_depth(h1, h2, expected):
    assert b.internal_effective_depth(
        h1, h2
    ) == pytest.approx(expected)


def test_effective_depth_vectorization():
    np.testing.assert_allclose(
        b.internal_effective_depth(
            [20, 50, 80], [80, 50, 20]
        ),
        [16, 25, 16],
    )


def test_equal_depth_maximum():
    h1 = np.linspace(1, 99, 99)

    speed = b.internal_long_wave_speed(
        GP, h1, 100 - h1
    )

    assert h1[np.argmax(speed)] == 50


def test_boussinesq_speed():
    assert b.internal_long_wave_speed(
        GP, 20, 80
    ) == pytest.approx(np.sqrt(16 * GP))


def test_full_density_speed():
    assert b.two_layer_long_wave_speed(
        *LAYERS
    ) == pytest.approx(C0)


@pytest.mark.parametrize(
    "k", [0.0001, 0.001, 0.01, 0.025, 0.1, 1]
)
def test_dispersion(k):
    expected = np.sqrt(
        G * DRHO * k
        / (
            1000 / np.tanh(20 * k)
            + 1025 / np.tanh(80 * k)
        )
    )

    assert b.internal_wave_angular_frequency(
        k, *LAYERS
    ) == pytest.approx(expected)


def test_long_wave_limit():
    k = 1e-8

    assert b.internal_wave_phase_velocity(
        k, *LAYERS
    ) == pytest.approx(C0, rel=1e-10)

    assert b.internal_wave_group_velocity(
        k, *LAYERS
    ) == pytest.approx(C0, rel=1e-10)


def test_zero_wavenumber():
    assert b.internal_wave_angular_frequency(
        0, *LAYERS
    ) == 0

    assert b.internal_wave_phase_velocity(
        0, *LAYERS
    ) == pytest.approx(C0)

    assert b.internal_wave_group_velocity(
        0, *LAYERS
    ) == pytest.approx(C0)


def test_deep_layer_limit():
    k = 10.0
    atwood = DRHO / 2025.0

    omega = b.internal_wave_angular_frequency(
        k, *LAYERS
    )

    assert omega**2 == pytest.approx(
        atwood * G * k
    )


def test_deep_group_velocity():
    k = 10.0

    cp = b.internal_wave_phase_velocity(
        k, *LAYERS
    )

    cg = b.internal_wave_group_velocity(
        k, *LAYERS
    )

    assert cg == pytest.approx(cp / 2)


@pytest.mark.parametrize(
    "k", [0.001, 0.01, 0.025, 0.1, 1.0]
)
def test_group_velocity_derivative(k):
    dk = k * 1e-5

    upper = b.internal_wave_angular_frequency(
        k + dk, *LAYERS
    )

    lower = b.internal_wave_angular_frequency(
        k - dk, *LAYERS
    )

    derivative = (upper - lower) / (2 * dk)

    assert b.internal_wave_group_velocity(
        k, *LAYERS
    ) == pytest.approx(
        derivative, rel=1e-7
    )


def test_phase_group_bounds():
    k = np.geomspace(1e-5, 10, 200)

    cp = b.internal_wave_phase_velocity(
        k, *LAYERS
    )

    cg = b.internal_wave_group_velocity(
        k, *LAYERS
    )

    assert np.all(cg <= cp * (1 + 1e-12))
    assert np.all(cg >= cp / 2)


@pytest.mark.parametrize(
    "k", [1e-5, 0.001, 0.025, 0.1, 1, 10]
)
def test_inverse_dispersion(k):
    omega = b.internal_wave_angular_frequency(
        k, *LAYERS
    )

    recovered = b.internal_wave_wavenumber(
        omega, *LAYERS
    )

    assert recovered == pytest.approx(
        k, rel=1e-8
    )


def test_inverse_vectorization():
    k = np.array([0, 0.001, 0.01, 0.1, 1])

    omega = b.internal_wave_angular_frequency(
        k, *LAYERS
    )

    recovered = b.internal_wave_wavenumber(
        omega, *LAYERS
    )

    np.testing.assert_allclose(
        recovered, k, rtol=1e-8, atol=1e-12
    )


def test_dispersion_vectorization():
    k = np.array([[0.01], [0.1]])

    result = b.internal_wave_angular_frequency(
        k, [10, 20, 30], 80, 1000, 1025
    )

    assert result.shape == (2, 3)


def test_wave_elevation():
    k = 0.025
    omega = b.internal_wave_angular_frequency(
        k, *LAYERS
    )

    period = 2 * np.pi / omega

    assert b.internal_wave_elevation(
        0, 0, 1, k, omega
    ) == pytest.approx(1)

    assert b.internal_wave_elevation(
        0, period / 2, 1, k, omega
    ) == pytest.approx(-1)

    assert b.internal_wave_elevation(
        0, period, 1, k, omega
    ) == pytest.approx(1)


def test_wave_translation():
    k = 0.025
    omega = b.internal_wave_angular_frequency(
        k, *LAYERS
    )

    cp = omega / k
    x = np.linspace(0, 100, 101)

    np.testing.assert_allclose(
        b.internal_wave_elevation(
            x + cp * 10, 10, 1, k, omega
        ),
        b.internal_wave_elevation(
            x, 0, 1, k, omega
        ),
    )


def test_layer_velocities():
    u1, u2 = b.internal_long_wave_velocities(
        1, C0, 20, 80
    )

    assert u1 == pytest.approx(-C0 / 20)
    assert u2 == pytest.approx(C0 / 80)

    assert 20 * u1 + 80 * u2 == pytest.approx(0)


def test_layer_transport_vectorization():
    eta = np.linspace(-1, 1, 101)

    u1, u2 = b.internal_long_wave_velocities(
        eta, C0, 20, 80
    )

    np.testing.assert_allclose(
        20 * u1 + 80 * u2,
        0,
        atol=1e-12,
    )


def test_leftward_wave():
    u1, u2 = b.internal_long_wave_velocities(
        1, -C0, 20, 80
    )

    assert u1 > 0
    assert u2 < 0


def test_wave_energy():
    assert b.internal_wave_energy(
        1, 1000, 1025
    ) == pytest.approx(122.625)


def test_energy_amplitude_scaling():
    e1 = b.internal_wave_energy(
        1, 1000, 1025
    )

    e2 = b.internal_wave_energy(
        2, 1000, 1025
    )

    assert e2 == pytest.approx(4 * e1)


def test_energy_flux():
    assert b.internal_wave_energy_flux(
        1, 2, 1000, 1025
    ) == pytest.approx(245.25)


def test_signed_energy_flux():
    assert b.internal_wave_energy_flux(
        1, -2, 1000, 1025
    ) == pytest.approx(-245.25)


def test_continuous_stratification():
    assert b.continuous_internal_wave_frequency(
        1, 1, 0.1
    ) == pytest.approx(0.1 / np.sqrt(2))


def test_continuous_frequency_bounds():
    m = np.linspace(-10, 10, 101)

    omega = b.continuous_internal_wave_frequency(
        1, m, 0.1
    )

    assert np.all(omega >= 0)
    assert np.all(omega <= 0.1)


def test_continuous_vertical_limit():
    assert b.continuous_internal_wave_frequency(
        0, 1, 0.1
    ) == 0


def test_continuous_horizontal_limit():
    assert b.continuous_internal_wave_frequency(
        1, 0, 0.1
    ) == pytest.approx(0.1)


def test_neutral_density():
    args = (20, 80, 1000, 1000)

    assert b.two_layer_long_wave_speed(*args) == 0

    assert b.internal_wave_angular_frequency(
        1, *args
    ) == 0

    assert b.internal_wave_group_velocity(
        1, *args
    ) == 0

    assert b.internal_wave_wavenumber(
        0, *args
    ) == 0

    assert b.internal_wave_energy(
        1, 1000, 1000
    ) == 0


def test_zero_gravity():
    assert b.internal_wave_angular_frequency(
        1, *LAYERS, gravity=0
    ) == 0


def test_zero_amplitude():
    assert b.internal_wave_energy(
        0, 1000, 1025
    ) == 0


@pytest.mark.parametrize(
    "function,args",
    [
        (b.internal_effective_depth, (0, 80)),
        (b.internal_effective_depth, (20, -1)),
        (b.internal_effective_depth, (np.nan, 80)),
        (b.internal_long_wave_speed, (-1, 20, 80)),
        (b.two_layer_long_wave_speed, (20, 80, 0, 1025)),
        (b.two_layer_long_wave_speed, (20, 80, 1025, 1000)),
        (b.internal_wave_angular_frequency, (-1, *LAYERS)),
        (b.internal_wave_phase_velocity, (np.inf, *LAYERS)),
        (b.internal_wave_group_velocity, (1, 20, 0, 1000, 1025)),
        (b.internal_wave_wavenumber, (-1, *LAYERS)),
        (b.internal_wave_wavenumber, (1, 20, 80, 1000, 1000)),
        (b.internal_wave_wavenumber, (1, [20], 80, 1000, 1025)),
        (b.internal_wave_elevation, (0, 0, -1, 1, 1)),
        (b.internal_wave_energy, (-1, 1000, 1025)),
        (b.internal_wave_energy_flux, (1, np.nan, 1000, 1025)),
        (b.continuous_internal_wave_frequency, (0, 0, 0.1)),
        (b.continuous_internal_wave_frequency, (1, 1, -0.1)),
    ],
)
def test_invalid_inputs(function, args):
    with pytest.raises(ValueError):
        function(*args)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rtol": 0},
        {"rtol": 1},
        {"rtol": [0.1]},
        {"max_iterations": 0},
        {"max_iterations": True},
        {"max_iterations": 1.5},
    ],
)
def test_invalid_solver_options(kwargs):
    with pytest.raises(ValueError):
        b.internal_wave_wavenumber(
            1, *LAYERS, **kwargs
        )


def test_solver_nonconvergence():
    with pytest.raises(RuntimeError):
        b.internal_wave_wavenumber(
            10, *LAYERS, max_iterations=1
        )


def test_public_api():
    expected = {
        "internal_effective_depth",
        "internal_long_wave_speed",
        "two_layer_long_wave_speed",
        "internal_wave_angular_frequency",
        "internal_wave_phase_velocity",
        "internal_wave_group_velocity",
        "internal_wave_wavenumber",
        "internal_wave_elevation",
        "internal_long_wave_velocities",
        "internal_wave_energy",
        "internal_wave_energy_flux",
        "continuous_internal_wave_frequency",
    }

    assert expected.issubset(b.__all__)

    for name in expected:
        assert callable(getattr(b, name))
        assert getattr(b, name).__doc__
