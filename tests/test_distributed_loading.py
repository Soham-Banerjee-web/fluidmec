
"""Scientific verification of distributed member loading."""

import numpy as np
import pytest

from fluidmec.hydrodynamics import (
    gauss_legendre_weights,
    integrate_distributed_load,
    integrate_member_loading,
    member_coordinates,
    simpson_weights,
    submerged_member_endpoints,
    submerged_member_interval,
    submerged_member_length,
    trapezoidal_weights,
    wave_current_member_force,
)

RHO = 1025.0
D = 4.0

START = [0, 0, -40]
END = [0, 0, 0]

METHODS = [
    ("trapezoidal", 101),
    ("simpson", 101),
    ("gauss", 16),
]


def calculate_force(
    start=START,
    end=END,
    **overrides,
):
    """Calculate a standard engineering reference case."""
    parameters = {
        "wave_height": 0.0,
        "period": 8.0,
        "depth": 40.0,
        "time": 0.0,
        "diameter": D,
        "current_velocity": 2.0,
        "density": RHO,
        "drag_coefficient": 1.0,
        "inertia_coefficient": 2.0,
    }

    parameters.update(overrides)

    return wave_current_member_force(
        start,
        end,
        **parameters,
    )


@pytest.mark.parametrize(
    "fraction", np.linspace(0, 1, 21)
)
def test_member_coordinates(fraction):
    start = np.array([1, 2, -40])
    end = np.array([31, 12, 0])

    expected = start + fraction * (end - start)

    np.testing.assert_allclose(
        member_coordinates(start, end, fraction),
        expected,
    )


def test_coordinate_array():
    result = member_coordinates(
        START, END, np.linspace(0, 1, 101)
    )

    assert result.shape == (101, 3)

    np.testing.assert_allclose(
        result[0], START
    )
    np.testing.assert_allclose(
        result[-1], END
    )


@pytest.mark.parametrize(
    "za,zb,expected",
    [
        (-40, 0, 40),
        (-30, -10, 20),
        (-50, 10, 40),
        (-30, 10, 30),
        (-50, -20, 20),
        (10, 20, 0),
        (-60, -50, 0),
        (0, 20, 0),
        (-60, -40, 0),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_submerged_vertical_length(
    za, zb, expected, reverse
):
    start = [0, 0, za]
    end = [0, 0, zb]

    if reverse:
        start, end = end, start

    actual = submerged_member_length(
        start, end, 40
    )

    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "z,expected",
    [
        (-50, 0),
        (-40, 30),
        (-20, 30),
        (0, 30),
        (10, 0),
    ],
)
def test_horizontal_submergence(z, expected):
    result = submerged_member_length(
        [0, 0, z],
        [30, 0, z],
        40,
    )

    assert result == pytest.approx(expected)


def test_diagonal_submergence():
    start = [0, 0, -30]
    end = [30, 0, 10]

    assert submerged_member_length(
        start, end, 40
    ) == pytest.approx(37.5)

    interval = submerged_member_interval(
        start, end, 40
    )

    assert interval == pytest.approx((0, 0.75))

    a, b = submerged_member_endpoints(
        start, end, 40
    )

    np.testing.assert_allclose(a, start)
    np.testing.assert_allclose(b, [22.5, 0, 0])


def test_shifted_water_level():
    result = submerged_member_length(
        [0, 0, -40],
        [0, 0, 10],
        depth=40,
        water_level=5,
    )

    assert result == pytest.approx(40)


def test_dry_endpoints():
    assert submerged_member_endpoints(
        [0, 0, 1], [0, 0, 10], 40
    ) is None


@pytest.mark.parametrize(
    "rule,points",
    [
        (trapezoidal_weights, 2),
        (trapezoidal_weights, 101),
        (simpson_weights, 3),
        (simpson_weights, 101),
        (gauss_legendre_weights, 1),
        (gauss_legendre_weights, 16),
        (gauss_legendre_weights, 64),
    ],
)
@pytest.mark.parametrize(
    "lower,upper",
    [(0, 1), (-40, 0), (2, 8), (3, 3)],
)
def test_quadrature_weights(
    rule, points, lower, upper
):
    nodes, weights = rule(
        lower, upper, points
    )

    assert nodes.shape == (points,)
    assert weights.shape == (points,)

    assert np.all(weights >= 0)

    assert np.sum(weights) == pytest.approx(
        upper - lower
    )

    assert np.all(nodes >= lower - 1e-12)
    assert np.all(nodes <= upper + 1e-12)


@pytest.mark.parametrize("degree", [0, 1])
@pytest.mark.parametrize("points", [2, 11, 101])
def test_trapezoidal_polynomials(degree, points):
    nodes, weights = trapezoidal_weights(
        0, 1, points
    )

    actual = integrate_distributed_load(
        nodes**degree, weights
    )

    assert actual == pytest.approx(
        1 / (degree + 1)
    )


@pytest.mark.parametrize("degree", range(4))
@pytest.mark.parametrize("points", [3, 5, 11, 101])
def test_simpson_polynomials(degree, points):
    nodes, weights = simpson_weights(
        0, 1, points
    )

    actual = integrate_distributed_load(
        nodes**degree, weights
    )

    assert actual == pytest.approx(
        1 / (degree + 1),
        abs=1e-13,
    )


@pytest.mark.parametrize("points", [1, 2, 3, 4, 8, 16])
def test_gauss_polynomial_exactness(points):
    nodes, weights = gauss_legendre_weights(
        0, 1, points
    )

    for degree in range(2 * points):
        actual = integrate_distributed_load(
            nodes**degree, weights
        )

        assert actual == pytest.approx(
            1 / (degree + 1),
            abs=1e-13,
        )


@pytest.mark.parametrize("method,points", METHODS)
@pytest.mark.parametrize("length", [1, 10, 40, 50])
def test_constant_member_load(method, points, length):
    def load(coordinates):
        return np.broadcast_to(
            [100, 200, -50],
            coordinates.shape,
        )

    actual = integrate_member_loading(
        [0, 0, 0],
        [0, 0, length],
        load,
        method=method,
        points=points,
    )

    np.testing.assert_allclose(
        actual,
        np.array([100, 200, -50]) * length,
        atol=1e-10,
    )


@pytest.mark.parametrize("method,points", METHODS)
def test_linear_member_load(method, points):
    def load(coordinates):
        return coordinates[:, 2]

    result = integrate_member_loading(
        [0, 0, 0],
        [0, 0, 10],
        load,
        method=method,
        points=points,
    )

    assert result == pytest.approx(50.0)


@pytest.mark.parametrize("method,points", METHODS)
def test_partial_interval(method, points):
    result = integrate_member_loading(
        START,
        END,
        lambda r: np.full(r.shape[0], 100.0),
        interval=(0.25, 0.75),
        method=method,
        points=points,
    )

    assert result == pytest.approx(2000)


def test_vector_time_integration():
    loads = np.ones((11, 20, 3))
    _, weights = trapezoidal_weights(0, 40, 11)

    result = integrate_distributed_load(
        loads, weights
    )

    assert result.shape == (20, 3)

    np.testing.assert_allclose(result, 40)


def test_nondefault_integration_axis():
    loads = np.ones((20, 11, 3))
    _, weights = trapezoidal_weights(0, 40, 11)

    result = integrate_distributed_load(
        loads, weights, axis=1
    )

    assert result.shape == (20, 3)

    np.testing.assert_allclose(result, 40)


@pytest.mark.parametrize("method,points", METHODS)
@pytest.mark.parametrize("speed", [-4, -2, 0, 2, 4])
@pytest.mark.parametrize("diameter", [1, 2, 4])
def test_uniform_current(
    method, points, speed, diameter
):
    drag, inertia, total = calculate_force(
        current_velocity=speed,
        diameter=diameter,
        method=method,
        points=points,
    )

    expected = (
        0.5 * RHO * diameter
        * speed * abs(speed) * 40
    )

    np.testing.assert_allclose(
        drag, [expected, 0, 0],
        atol=1e-8,
    )

    np.testing.assert_allclose(
        inertia, 0, atol=1e-10
    )

    np.testing.assert_allclose(total, drag)


@pytest.mark.parametrize("exponent", [0.5, 1, 2, 3])
@pytest.mark.parametrize("speed", [-2, 1, 2])
def test_power_law_current(exponent, speed):
    _, _, total = calculate_force(
        current_velocity=speed,
        current_exponent=exponent,
        method="gauss",
        points=16,
    )

    expected = (
        0.5 * RHO * D * speed * abs(speed)
        * 40 / (2 * exponent + 1)
    )

    np.testing.assert_allclose(
        total,
        [expected, 0, 0],
        atol=1e-8,
    )


@pytest.mark.parametrize("angle", [0, 30, 45, 90, 180, 270])
def test_current_direction(angle):
    _, _, total = calculate_force(
        current_direction=angle
    )

    theta = np.deg2rad(angle)

    expected = 328000 * np.array(
        [np.cos(theta), np.sin(theta), 0]
    )

    np.testing.assert_allclose(
        total, expected, atol=1e-8
    )


@pytest.mark.parametrize(
    "angle", [0, 15, 30, 45, 60, 75, 90]
)
def test_inclined_member_steady_current(angle):
    theta = np.deg2rad(angle)

    length = 20.0

    start = np.array([0, 0, -30])

    direction = np.array(
        [np.cos(theta), 0, np.sin(theta)]
    )

    end = start + length * direction

    _, _, total = calculate_force(start, end)

    expected = 8200 * length * np.array(
        [
            np.sin(theta)**3,
            0,
            -np.sin(theta)**2 * np.cos(theta),
        ]
    )

    np.testing.assert_allclose(
        total, expected, atol=1e-7
    )


def test_partially_submerged_current():
    _, _, total = calculate_force(
        [0, 0, -30],
        [0, 0, 10],
    )

    np.testing.assert_allclose(
        total, [246000, 0, 0]
    )


@pytest.mark.parametrize("time", [0.0, [0, 1, 2]])
def test_dry_member(time):
    drag, inertia, total = calculate_force(
        [0, 0, 1],
        [0, 0, 10],
        wave_height=2,
        time=time,
    )

    expected_shape = np.shape(time) + (3,)

    assert total.shape == expected_shape

    for force in (drag, inertia, total):
        np.testing.assert_array_equal(force, 0)


@pytest.mark.parametrize("period", [4, 8, 12])
@pytest.mark.parametrize("depth", [10, 20, 40])
@pytest.mark.parametrize("current", [-1, 0, 1])
def test_wave_loading_endpoint_reversal(
    period, depth, current
):
    start = [0, 0, -depth]
    end = [15, 10, 0]

    parameters = {
        "wave_height": 2,
        "period": period,
        "depth": depth,
        "time": np.linspace(0, period, 51),
        "current_velocity": current,
    }

    first = calculate_force(
        start, end, **parameters
    )

    second = calculate_force(
        end, start, **parameters
    )

    for a, b in zip(first, second):
        np.testing.assert_allclose(
            a, b, rtol=1e-9, atol=1e-6
        )


@pytest.mark.parametrize(
    "time",
    [
        0.0,
        np.linspace(0, 8, 21),
        np.zeros((2, 5)),
    ],
)
def test_time_output_shape(time):
    drag, inertia, total = calculate_force(
        wave_height=2,
        time=time,
    )

    assert total.shape == np.shape(time) + (3,)

    np.testing.assert_allclose(
        total, drag + inertia
    )


@pytest.mark.parametrize("period", [4, 8, 12])
@pytest.mark.parametrize("depth", [10, 20, 40])
def test_independent_airy_inertia_integral(
    period, depth
):
    # Independently solve the dispersion relation
    # using scalar bisection.
    gravity = 9.81
    omega = 2 * np.pi / period

    low = 0.0
    high = max(
        2 * omega**2 / gravity,
        2 * omega / np.sqrt(gravity * depth),
    )

    for _ in range(100):
        middle = (low + high) / 2

        residual = (
            gravity * middle
            * np.tanh(middle * depth)
            - omega**2
        )

        if residual > 0:
            high = middle
        else:
            low = middle

    k = (low + high) / 2

    amplitude = 1.0
    time = period / 4

    # Integral of cosh(k(z+h))/sinh(kh)
    # over the water column equals 1/k.
    expected = (
        -RHO * 2 * np.pi * D**2 / 4
        * amplitude * omega**2 / k
    )

    drag, inertia, total = calculate_force(
        [0, 0, -depth],
        [0, 0, 0],
        wave_height=2,
        period=period,
        depth=depth,
        time=time,
        current_velocity=0,
        drag_coefficient=0,
        points=32,
    )

    np.testing.assert_allclose(
        inertia,
        [expected, 0, 0],
        rtol=1e-8,
        atol=1e-5,
    )

    np.testing.assert_allclose(drag, 0)
    np.testing.assert_allclose(total, inertia)


def test_trapezoidal_convergence():
    exact = np.e - 1

    errors = []

    for points in [11, 21, 41]:
        nodes, weights = trapezoidal_weights(
            0, 1, points
        )

        result = integrate_distributed_load(
            np.exp(nodes), weights
        )

        errors.append(abs(result - exact))

    orders = np.log2(
        np.array(errors[:-1]) / errors[1:]
    )

    np.testing.assert_allclose(
        orders, 2, atol=0.03
    )


def test_simpson_convergence():
    exact = np.e - 1

    errors = []

    for points in [11, 21, 41]:
        nodes, weights = simpson_weights(
            0, 1, points
        )

        result = integrate_distributed_load(
            np.exp(nodes), weights
        )

        errors.append(abs(result - exact))

    orders = np.log2(
        np.array(errors[:-1]) / errors[1:]
    )

    np.testing.assert_allclose(
        orders, 4, atol=0.05
    )


def test_gauss_convergence():
    exact = np.e - 1

    nodes, weights = gauss_legendre_weights(
        0, 1, 8
    )

    result = integrate_distributed_load(
        np.exp(nodes), weights
    )

    assert result == pytest.approx(
        exact, abs=1e-13
    )


@pytest.mark.parametrize(
    "method,points", METHODS
)
def test_smooth_wave_quadrature(method, points):
    parameters = {
        "wave_height": 2,
        "current_velocity": 3,
        "time": np.linspace(0, 8, 21),
    }

    _, _, reference = calculate_force(
        **parameters,
        method="gauss",
        points=64,
    )

    _, _, actual = calculate_force(
        **parameters,
        method=method,
        points=points,
    )

    relative_error = (
        np.linalg.norm(actual - reference)
        / np.linalg.norm(reference)
    )

    assert relative_error < 0.002


@pytest.mark.parametrize(
    "fraction", [-1, 1.1, np.nan, np.inf]
)
def test_invalid_fraction(fraction):
    with pytest.raises(ValueError):
        member_coordinates(
            START, END, fraction
        )


@pytest.mark.parametrize(
    "depth", [0, -1, np.nan, np.inf]
)
def test_invalid_depth(depth):
    with pytest.raises(ValueError):
        submerged_member_length(
            START, END, depth
        )


@pytest.mark.parametrize(
    "points", [0, -1, 2.5, True]
)
def test_invalid_quadrature_points(points):
    with pytest.raises(ValueError):
        trapezoidal_weights(0, 1, points)

    with pytest.raises(ValueError):
        gauss_legendre_weights(0, 1, points)


@pytest.mark.parametrize("points", [2, 4, 10, 100])
def test_invalid_simpson_points(points):
    with pytest.raises(ValueError):
        simpson_weights(0, 1, points)


def test_excessive_gauss_points():
    with pytest.raises(ValueError):
        gauss_legendre_weights(0, 1, 101)


@pytest.mark.parametrize(
    "rule",
    [
        trapezoidal_weights,
        simpson_weights,
        gauss_legendre_weights,
    ],
)
def test_reversed_integration_bounds(rule):
    with pytest.raises(ValueError):
        rule(1, 0)


@pytest.mark.parametrize(
    "name,value",
    [
        ("wave_height", -1),
        ("period", 0),
        ("depth", 0),
        ("diameter", 0),
        ("density", -1),
        ("gravity", 0),
        ("drag_coefficient", -1),
        ("inertia_coefficient", -1),
        ("current_exponent", 0),
        ("current_velocity", np.nan),
        ("wave_direction", np.inf),
        ("current_direction", np.nan),
        ("phase_offset", np.inf),
        ("time", np.nan),
        ("method", "unknown"),
    ],
)
def test_invalid_wave_parameters(name, value):
    with pytest.raises(ValueError):
        calculate_force(**{name: value})


def test_zero_length_member():
    with pytest.raises(ValueError):
        calculate_force(START, START)


def test_invalid_endpoint_shape():
    with pytest.raises(ValueError):
        calculate_force([0, 0], END)


def test_mismatched_weights():
    with pytest.raises(ValueError):
        integrate_distributed_load(
            np.ones((5, 3)),
            np.ones(4),
        )


def test_invalid_weights():
    with pytest.raises(ValueError):
        integrate_distributed_load(
            [1, 2, 3],
            [1, -1, 1],
        )


def test_invalid_integration_axis():
    with pytest.raises(ValueError):
        integrate_distributed_load(
            [1, 2, 3],
            [1, 1, 1],
            axis=2,
        )


def test_invalid_callable():
    with pytest.raises(ValueError):
        integrate_member_loading(
            START, END, 10
        )


def test_invalid_member_interval():
    with pytest.raises(ValueError):
        integrate_member_loading(
            START,
            END,
            lambda r: r,
            interval=(-0.5, 1),
        )
