"""Scientific tests for Boussinesq flow and stratification."""

import numpy as np
import pytest

import fluidmec.buoyancy as b


@pytest.mark.parametrize(
    "function,args,expected",
    [
        (
            b.thermal_density_anomaly,
            (20, 15, 1025, 0.0002),
            -1.025,
        ),
        (
            b.thermal_density_anomaly,
            (10, 15, 1025, 0.0002),
            1.025,
        ),
        (
            b.thermal_density_anomaly,
            (15, 15, 1025, 0.0002),
            0,
        ),
        (
            b.haline_density_anomaly,
            (37, 35, 1025, 0.00076),
            1.558,
        ),
        (
            b.haline_density_anomaly,
            (33, 35, 1025, 0.00076),
            -1.558,
        ),
        (
            b.haline_density_anomaly,
            (35, 35, 1025, 0.00076),
            0,
        ),
        (
            b.linear_equation_of_state,
            (20, 37, 15, 35, 1025, 0.0002, 0.00076),
            1025.533,
        ),
        (
            b.linear_equation_of_state,
            (15, 35, 15, 35, 1025, 0.0002, 0.00076),
            1025,
        ),
        (
            b.thermal_buoyancy,
            (20, 15, 0.0002),
            0.00981,
        ),
        (
            b.haline_buoyancy,
            (37, 35, 0.00076),
            -0.0149112,
        ),
        (b.boussinesq_parameter, (1025, 1000), 0.025),
        (b.boussinesq_parameter, (975, 1000), 0.025),
        (b.boussinesq_parameter, (1000, 1000), 0),
        (b.linear_density_profile, (-10, 1000, -0.5), 1005),
        (b.linear_density_profile, (0, 1000, -0.5), 1000),
        (b.linear_density_profile, (-10, 1000, 0.5), 995),
        (b.buoyancy_gradient, (-0.5, 1000), 0.004905),
        (b.buoyancy_gradient, (0.5, 1000), -0.004905),
        (b.buoyancy_gradient, (0, 1000), 0),
    ],
)
def test_analytical_values(function, args, expected):
    result = function(*args)

    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    "density,tolerance,expected",
    [
        (1000, 0.05, True),
        (1025, 0.05, True),
        (1050, 0.05, True),
        (1051, 0.05, False),
        (950, 0.05, True),
        (900, 0.05, False),
        (1000, 0, True),
        (1001, 0, False),
    ],
)
def test_boussinesq_screening(density, tolerance, expected):
    assert b.boussinesq_validity(
        density, 1000, tolerance
    ) is expected


@pytest.mark.parametrize(
    "gradient,expected",
    [
        (-0.5, "stable"),
        (0.5, "unstable"),
        (0, "neutral"),
        (1e-12, "neutral"),
        (-1e-12, "neutral"),
    ],
)
def test_stratification_status(gradient, expected):
    assert b.stratification_status(gradient) == expected


def test_thermal_vectorization():
    result = b.thermal_density_anomaly(
        [10, 15, 20], 15, 1000, 0.0002
    )

    np.testing.assert_allclose(result, [1, 0, -1])


def test_haline_vectorization():
    result = b.haline_density_anomaly(
        [33, 35, 37], 35, 1000, 0.001
    )

    np.testing.assert_allclose(result, [-2, 0, 2])


def test_equation_of_state_broadcasting():
    t = np.array([[10], [15], [20]])
    s = np.array([33, 35, 37])

    result = b.linear_equation_of_state(
        t, s, 15, 35, 1000, 0.0002, 0.001
    )

    np.testing.assert_allclose(
        result,
        [
            [999, 1001, 1003],
            [998, 1000, 1002],
            [997, 999, 1001],
        ],
    )


def test_combined_buoyancy_identity():
    t = np.linspace(10, 20, 51)
    s = np.linspace(33, 37, 51)

    rho = b.linear_equation_of_state(
        t, s, 15, 35, 1025, 0.0002, 0.00076
    )

    expected = b.buoyancy(rho, 1025)

    result = (
        b.thermal_buoyancy(t, 15, 0.0002)
        + b.haline_buoyancy(s, 35, 0.00076)
    )

    np.testing.assert_allclose(
        result, expected, atol=1e-12
    )


def test_celsius_kelvin_equivalence():
    first = b.thermal_density_anomaly(
        20, 15, 1025, 0.0002
    )

    second = b.thermal_density_anomaly(
        293.15, 288.15, 1025, 0.0002
    )

    assert first == pytest.approx(second)


def test_negative_thermal_expansion():
    result = b.thermal_density_anomaly(
        20, 15, 1000, -0.0002
    )

    assert result == pytest.approx(1)


def test_zero_coefficients():
    result = b.linear_equation_of_state(
        30, 40, 15, 35, 1025, 0, 0
    )

    assert result == 1025


def test_zero_gravity():
    assert b.thermal_buoyancy(
        20, 15, 0.0002, 0
    ) == 0

    assert b.haline_buoyancy(
        37, 35, 0.00076, 0
    ) == 0

    assert b.buoyancy_gradient(
        -0.5, 1000, 0
    ) == 0


def test_vectorized_screening():
    result = b.boussinesq_validity(
        [900, 975, 1000, 1025, 1100], 1000
    )

    assert result.dtype == bool

    np.testing.assert_array_equal(
        result, [False, True, True, True, False]
    )


def test_vectorized_status():
    result = b.stratification_status(
        [-0.5, 0, 0.5]
    )

    np.testing.assert_array_equal(
        result, ["stable", "neutral", "unstable"]
    )


def test_reference_elevation():
    result = b.linear_density_profile(
        [-10, -5, 0], 1000, -0.5, -5
    )

    np.testing.assert_allclose(
        result, [1002.5, 1000, 997.5]
    )


def test_linear_gradient():
    z = np.linspace(-10, 0, 101)
    rho = 1000 - 0.5 * z

    np.testing.assert_allclose(
        b.density_gradient(z, rho),
        -0.5,
        atol=1e-10,
    )


def test_nonuniform_quadratic_gradient():
    z = np.array([-10, -7, -3, -1, 0])
    rho = 1000 + 0.1 * z**2

    np.testing.assert_allclose(
        b.density_gradient(z, rho),
        0.2 * z,
        atol=1e-10,
    )


def test_two_point_gradient():
    np.testing.assert_allclose(
        b.density_gradient([-10, 0], [1005, 1000]),
        [-0.5, -0.5],
    )


def test_constant_density_pressure():
    z = np.linspace(-10, 0, 101)
    rho = np.full_like(z, 1000)

    pressure = b.stratified_hydrostatic_pressure(z, rho)

    np.testing.assert_allclose(
        pressure, -1000 * 9.81 * z
    )


def test_linear_density_pressure():
    z = np.linspace(-10, 0, 101)
    rho = 1000 - 0.5 * z

    expected = -9.81 * (
        1000 * z - 0.25 * z**2
    )

    result = b.stratified_hydrostatic_pressure(z, rho)

    np.testing.assert_allclose(
        result, expected, atol=1e-9
    )

    assert result[0] == pytest.approx(98345.25)


def test_nonuniform_pressure():
    z = np.array([-10, -8, -3, -1, 0])
    rho = 1000 - 0.5 * z

    expected = -9.81 * (
        1000 * z - 0.25 * z**2
    )

    np.testing.assert_allclose(
        b.stratified_hydrostatic_pressure(z, rho),
        expected,
    )


def test_absolute_pressure():
    result = b.stratified_hydrostatic_pressure(
        [-10, 0],
        [1000, 1000],
        surface_pressure=101325,
    )

    np.testing.assert_allclose(
        result, [199425, 101325]
    )


def test_zero_gravity_pressure():
    result = b.stratified_hydrostatic_pressure(
        [-10, 0], [1005, 1000], 500, 0
    )

    np.testing.assert_allclose(result, [500, 500])


def test_pressure_monotonicity():
    z = np.linspace(-10, 0, 101)
    rho = 1000 - 0.5 * z

    pressure = b.stratified_hydrostatic_pressure(z, rho)

    assert np.all(np.diff(pressure) < 0)


@pytest.mark.parametrize("n", [21, 41, 81, 161])
def test_quadratic_pressure_convergence(n):
    z = np.linspace(-10, 0, n)
    rho = 1000 + 0.1 * z**2

    expected = -9.81 * (
        1000 * z + 0.1 * z**3 / 3
    )

    pressure = b.stratified_hydrostatic_pressure(z, rho)

    error = np.max(np.abs(pressure - expected))

    dz = 10 / (n - 1)

    analytical_error = 9.81 * 0.1 * 10 * dz**2 / 6

    assert error == pytest.approx(
        analytical_error, rel=1e-7
    )


@pytest.mark.parametrize(
    "z,rho",
    [
        ([0], [1000]),
        ([0, 1], [1000]),
        ([1, 0], [1000, 1001]),
        ([0, 0], [1000, 1001]),
        ([0, 1], [1000, -1]),
        ([0, np.nan], [1000, 1001]),
        ([0, 1], [1000, np.inf]),
        ([[0, 1]], [[1000, 1001]]),
    ],
)
@pytest.mark.parametrize(
    "function",
    [
        b.density_gradient,
        b.stratified_hydrostatic_pressure,
    ],
)
def test_invalid_profiles(function, z, rho):
    with pytest.raises(ValueError):
        function(z, rho)


@pytest.mark.parametrize(
    "function,args,index,invalid",
    [
        (b.thermal_density_anomaly, (20, 15, 1000, 0.001), 0, np.nan),
        (b.thermal_density_anomaly, (20, 15, 1000, 0.001), 2, 0),
        (b.thermal_density_anomaly, (20, 15, 1000, 0.001), 3, np.inf),
        (b.haline_density_anomaly, (37, 35, 1000, 0.001), 0, -1),
        (b.haline_density_anomaly, (37, 35, 1000, 0.001), 1, -1),
        (b.haline_density_anomaly, (37, 35, 1000, 0.001), 3, -1),
        (b.thermal_buoyancy, (20, 15, 0.001, 9.81), 3, -1),
        (b.haline_buoyancy, (37, 35, 0.001, 9.81), 0, -1),
        (b.haline_buoyancy, (37, 35, 0.001, 9.81), 3, -1),
        (b.boussinesq_parameter, (1000, 1000), 0, 0),
        (b.boussinesq_parameter, (1000, 1000), 1, 0),
        (b.boussinesq_validity, (1000, 1000, 0.05), 2, -1),
        (b.boussinesq_validity, (1000, 1000, 0.05), 2, 1),
        (b.boussinesq_validity, (1000, 1000, 0.05), 2, np.nan),
        (b.linear_density_profile, (-10, 1000, -0.5), 0, np.nan),
        (b.linear_density_profile, (-10, 1000, -0.5), 1, 0),
        (b.stratification_status, (-0.5, 0.01), 1, -1),
        (b.buoyancy_gradient, (-0.5, 1000, 9.81), 1, 0),
        (b.buoyancy_gradient, (-0.5, 1000, 9.81), 2, -1),
    ],
)
def test_invalid_inputs(function, args, index, invalid):
    values = list(args)
    values[index] = invalid

    with pytest.raises(ValueError):
        function(*values)


def test_nonphysical_equation_of_state():
    with pytest.raises(ValueError):
        b.linear_equation_of_state(
            100, 35, 0, 35, 1000, 0.1, 0.001
        )


def test_nonphysical_density_profile():
    with pytest.raises(ValueError):
        b.linear_density_profile(10, 1000, -200)


@pytest.mark.parametrize(
    "pressure,gravity",
    [
        ([0, 1], 9.81),
        (0, [9.81, 9.81]),
        (np.nan, 9.81),
        (0, -1),
    ],
)
def test_invalid_pressure_parameters(pressure, gravity):
    with pytest.raises(ValueError):
        b.stratified_hydrostatic_pressure(
            [-10, 0], [1005, 1000], pressure, gravity
        )


def test_public_api():
    expected = {
        "thermal_density_anomaly",
        "haline_density_anomaly",
        "linear_equation_of_state",
        "thermal_buoyancy",
        "haline_buoyancy",
        "boussinesq_parameter",
        "boussinesq_validity",
        "linear_density_profile",
        "density_gradient",
        "stratification_status",
        "buoyancy_gradient",
        "stratified_hydrostatic_pressure",
    }

    assert len(b.__all__) == len(set(b.__all__))
    assert expected.issubset(b.__all__)

    for name in expected:
        assert callable(getattr(b, name))
        assert getattr(b, name).__doc__
