"""Analytical and validation tests for buoyancy fundamentals."""

import numpy as np
import pytest

import fluidmec.buoyancy as b


@pytest.mark.parametrize(
    "function,args,expected",
    [
        (b.density_anomaly, (1025, 1000), 25),
        (b.density_anomaly, (975, 1000), -25),
        (b.density_anomaly, (1000, 1000), 0),
        (b.relative_density_anomaly, (1025, 1000), 0.025),
        (b.relative_density_anomaly, (975, 1000), -0.025),
        (b.reduced_gravity, (1025, 1000), 0.24525),
        (b.reduced_gravity, (975, 1000), 0.24525),
        (b.reduced_gravity, (1000, 1000), 0),
        (b.buoyancy, (1025, 1000), -0.24525),
        (b.buoyancy, (975, 1000), 0.24525),
        (b.buoyancy, (1000, 1000), 0),
        (b.atwood_number, (1025, 1000), 25 / 2025),
        (b.atwood_number, (1000, 1025), 25 / 2025),
        (b.atwood_number, (1000, 1000), 0),
        (b.archimedes_force, (1000, 0.01), 98.1),
        (b.parcel_weight, (1025, 0.01), 100.5525),
        (b.net_buoyancy_force, (1025, 1000, 0.01), -2.4525),
        (b.net_buoyancy_force, (975, 1000, 0.01), 2.4525),
        (b.net_buoyancy_force, (1000, 1000, 0.01), 0),
        (
            b.parcel_buoyancy_acceleration,
            (1025, 1000),
            -245.25 / 1025,
        ),
        (
            b.parcel_buoyancy_acceleration,
            (975, 1000),
            245.25 / 975,
        ),
        (b.buoyancy_velocity_scale, (0.25, 4), 1),
        (b.buoyancy_time_scale, (0.25, 4), 4),
        (b.densimetric_froude_number, (2, 0.25, 4), 2),
        (b.densimetric_froude_number, (-2, 0.25, 4), 2),
        (b.densimetric_froude_number, (0, 0.25, 4), 0),
    ],
)
def test_analytical_benchmarks(function, args, expected):
    result = function(*args)

    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("invalid", [0, -1, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "function,args,index",
    [
        (b.density_anomaly, (1025, 1000), 0),
        (b.density_anomaly, (1025, 1000), 1),
        (b.relative_density_anomaly, (1025, 1000), 0),
        (b.reduced_gravity, (1025, 1000), 1),
        (b.buoyancy, (1025, 1000), 0),
        (b.atwood_number, (1025, 1000), 0),
        (b.atwood_number, (1025, 1000), 1),
        (b.archimedes_force, (1000, 0.01), 0),
        (b.parcel_weight, (1025, 0.01), 0),
        (b.net_buoyancy_force, (1025, 1000, 0.01), 1),
        (b.parcel_buoyancy_acceleration, (1025, 1000), 0),
        (b.buoyancy_velocity_scale, (0.25, 1), 1),
        (b.buoyancy_time_scale, (0.25, 1), 1),
        (b.densimetric_froude_number, (1, 0.25, 1), 1),
        (b.densimetric_froude_number, (1, 0.25, 1), 2),
    ],
)
def test_invalid_positive_inputs(function, args, index, invalid):
    values = list(args)
    values[index] = invalid

    with pytest.raises(ValueError):
        function(*values)


@pytest.mark.parametrize("invalid", [-1, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "function,args,index",
    [
        (b.reduced_gravity, (1025, 1000, 9.81), 2),
        (b.buoyancy, (1025, 1000, 9.81), 2),
        (b.archimedes_force, (1000, 1, 9.81), 1),
        (b.archimedes_force, (1000, 1, 9.81), 2),
        (b.parcel_weight, (1025, 1, 9.81), 1),
        (b.parcel_weight, (1025, 1, 9.81), 2),
        (b.net_buoyancy_force, (1025, 1000, 1, 9.81), 2),
        (b.net_buoyancy_force, (1025, 1000, 1, 9.81), 3),
        (b.parcel_buoyancy_acceleration, (1025, 1000, 9.81), 2),
        (b.buoyancy_velocity_scale, (0.25, 1), 0),
        (b.buoyancy_time_scale, (0.25, 1), 0),
    ],
)
def test_invalid_non_negative_inputs(function, args, index, invalid):
    values = list(args)
    values[index] = invalid

    with pytest.raises(ValueError):
        function(*values)


@pytest.mark.parametrize("function", [b.reduced_gravity, b.buoyancy])
@pytest.mark.parametrize("invalid", [0, -1, np.nan, np.inf])
def test_invalid_reference_density(function, invalid):
    with pytest.raises(ValueError):
        function(1025, 1000, reference_density=invalid)


@pytest.mark.parametrize("velocity", [np.nan, np.inf, -np.inf])
def test_invalid_velocity(velocity):
    with pytest.raises(ValueError):
        b.densimetric_froude_number(velocity, 0.25, 1)


def test_reference_density():
    assert b.reduced_gravity(
        1025, 1000, reference_density=1025
    ) == pytest.approx(245.25 / 1025)

    assert b.buoyancy(
        1025, 1000, reference_density=1025
    ) == pytest.approx(-245.25 / 1025)


def test_vectorized_density():
    parcel = np.array([975, 1000, 1025])

    np.testing.assert_allclose(
        b.density_anomaly(parcel, 1000),
        [-25, 0, 25],
    )

    np.testing.assert_allclose(
        b.relative_density_anomaly(parcel, 1000),
        [-0.025, 0, 0.025],
    )

    np.testing.assert_allclose(
        b.reduced_gravity(parcel, 1000),
        [0.24525, 0, 0.24525],
    )

    np.testing.assert_allclose(
        b.buoyancy(parcel, 1000),
        [0.24525, 0, -0.24525],
    )


def test_two_dimensional_broadcasting():
    parcel = np.array([[975], [1000], [1025]])
    ambient = np.array([990, 1000, 1010])

    result = b.density_anomaly(parcel, ambient)

    assert result.shape == (3, 3)

    np.testing.assert_allclose(
        result,
        [
            [-15, -25, -35],
            [10, 0, -10],
            [35, 25, 15],
        ],
    )


def test_vectorized_forces():
    volumes = np.array([0, 0.01, 0.02])

    np.testing.assert_allclose(
        b.archimedes_force(1000, volumes),
        [0, 98.1, 196.2],
    )

    np.testing.assert_allclose(
        b.parcel_weight(1025, volumes),
        [0, 100.5525, 201.105],
    )

    np.testing.assert_allclose(
        b.net_buoyancy_force(1025, 1000, volumes),
        [0, -2.4525, -4.905],
    )


def test_force_balance_identity():
    parcel = np.linspace(950, 1050, 101)
    volume = 0.01

    force = b.net_buoyancy_force(parcel, 1000, volume)

    expected = (
        b.archimedes_force(1000, volume)
        - b.parcel_weight(parcel, volume)
    )

    np.testing.assert_allclose(force, expected, atol=1e-12)


def test_newton_second_law():
    parcel = np.array([975, 1000, 1025])
    volume = 0.01

    acceleration = b.parcel_buoyancy_acceleration(
        parcel, 1000
    )

    force = b.net_buoyancy_force(
        parcel, 1000, volume
    )

    np.testing.assert_allclose(
        force,
        parcel * volume * acceleration,
        atol=1e-12,
    )


def test_buoyancy_reduced_gravity_identity():
    parcel = np.linspace(950, 1050, 101)

    np.testing.assert_allclose(
        np.abs(b.buoyancy(parcel, 1000)),
        b.reduced_gravity(parcel, 1000),
    )


def test_atwood_symmetry():
    rho1 = np.array([975, 1000, 1025])

    np.testing.assert_allclose(
        b.atwood_number(rho1, 1000),
        b.atwood_number(1000, rho1),
    )


def test_atwood_extreme_finite_values():
    result = b.atwood_number(1e308, 5e307)

    assert result == pytest.approx(1 / 3)


def test_zero_gravity():
    assert b.reduced_gravity(1025, 1000, gravity=0) == 0
    assert b.buoyancy(1025, 1000, gravity=0) == 0
    assert b.archimedes_force(1000, 1, gravity=0) == 0
    assert b.parcel_weight(1025, 1, gravity=0) == 0
    assert b.net_buoyancy_force(1025, 1000, 1, gravity=0) == 0
    assert b.parcel_buoyancy_acceleration(1025, 1000, 0) == 0


def test_zero_volume():
    assert b.archimedes_force(1000, 0) == 0
    assert b.parcel_weight(1025, 0) == 0
    assert b.net_buoyancy_force(1025, 1000, 0) == 0


def test_zero_reduced_gravity():
    assert b.buoyancy_velocity_scale(0, 1) == 0
    assert np.isposinf(b.buoyancy_time_scale(0, 1))

    with pytest.raises(ValueError):
        b.densimetric_froude_number(1, 0, 1)


def test_vectorized_scales():
    gp = np.array([0, 0.25, 1])

    np.testing.assert_allclose(
        b.buoyancy_velocity_scale(gp, 4),
        [0, 1, 2],
    )

    np.testing.assert_allclose(
        b.buoyancy_time_scale(gp, 4),
        [np.inf, 4, 2],
    )

    np.testing.assert_allclose(
        b.densimetric_froude_number(
            [-2, 0, 2], 0.25, 4
        ),
        [2, 0, 2],
    )


def test_velocity_time_identity():
    gp = np.array([0.01, 0.1, 0.5])
    length = np.array([0.1, 1, 10])

    velocity = b.buoyancy_velocity_scale(gp, length)
    time = b.buoyancy_time_scale(gp, length)

    np.testing.assert_allclose(velocity * time, length)


def test_incompatible_shapes():
    with pytest.raises(ValueError):
        b.density_anomaly([1000, 1025], [990, 1000, 1010])


def test_public_api():
    expected = {
        "density_anomaly",
        "relative_density_anomaly",
        "reduced_gravity",
        "buoyancy",
        "atwood_number",
        "archimedes_force",
        "parcel_weight",
        "net_buoyancy_force",
        "parcel_buoyancy_acceleration",
        "buoyancy_velocity_scale",
        "buoyancy_time_scale",
        "densimetric_froude_number",
    }

    assert expected.issubset(b.__all__)
    assert len(b.__all__) == len(set(b.__all__))

    for name in b.__all__:
        assert callable(getattr(b, name))
        assert getattr(b, name).__doc__
