"""Analytical verification of hydrodynamic moments."""

import numpy as np
import pytest

from fluidmec.hydrodynamics import (
    base_shear,
    effective_lever_arm,
    integrate_distributed_moment,
    integrate_member_force_moment,
    moment_force_contributions,
    moment_of_force,
    overturning_moment,
    resultant_line_of_action,
    simpson_weights,
    torsional_moment,
    transfer_moment,
    trapezoidal_weights,
    vertical_resultant,
    wave_current_member_force,
    wave_current_member_force_moment,
)

RHO = 1025.0
DEPTH = 40.0
DIAMETER = 4.0

START = [0, 0, -40]
END = [0, 0, 0]
REFERENCE = [0, 0, -40]

VECTORS = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 2, 3],
    [-2, 4, -1],
    [0, 0, 0],
]

METHODS = [
    ("trapezoidal", 101),
    ("simpson", 101),
    ("gauss", 16),
]


def solve(start=START, end=END, **overrides):
    """Standard engineering benchmark."""
    parameters = {
        "wave_height": 0.0,
        "period": 8.0,
        "depth": DEPTH,
        "time": 0.0,
        "diameter": DIAMETER,
        "current_velocity": 2.0,
        "reference": REFERENCE,
        "density": RHO,
    }

    parameters.update(overrides)

    return wave_current_member_force_moment(
        start,
        end,
        **parameters,
    )


@pytest.mark.parametrize("position", VECTORS)
@pytest.mark.parametrize("force", VECTORS)
def test_cartesian_cross_product(position, force):
    x, y, z = position
    fx, fy, fz = force

    expected = [
        y * fz - z * fy,
        z * fx - x * fz,
        x * fy - y * fx,
    ]

    np.testing.assert_allclose(
        moment_of_force(position, force),
        expected,
    )


@pytest.mark.parametrize("position", VECTORS)
@pytest.mark.parametrize("force", VECTORS)
def test_reference_transfer(position, force):
    old = [1, 2, 3]
    new = [-3, 5, 2]

    initial = moment_of_force(position, force, reference=old)

    expected = moment_of_force(position, force, reference=new)

    actual = transfer_moment(
        initial,
        force,
        old_reference=old,
        new_reference=new,
    )

    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize("position", VECTORS)
@pytest.mark.parametrize("force", VECTORS)
def test_force_contributions(position, force):
    mh, mv, total = moment_force_contributions(position, force)

    x, y, z = position
    fx, fy, fz = force

    expected_h = [
        -z * fy,
        z * fx,
        x * fy - y * fx,
    ]

    expected_v = [
        y * fz,
        -x * fz,
        0,
    ]

    np.testing.assert_allclose(mh, expected_h)
    np.testing.assert_allclose(mv, expected_v)

    np.testing.assert_allclose(
        total,
        moment_of_force(position, force),
    )


def test_coursework_moment_contributions():
    mh, mv, total = moment_force_contributions(
        position=[15, 0, 20],
        force=[100000, 0, -50000],
    )

    np.testing.assert_allclose(mh, [0, 2000000, 0])

    np.testing.assert_allclose(mv, [0, 750000, 0])

    np.testing.assert_allclose(total, [0, 2750000, 0])


@pytest.mark.parametrize("vector", VECTORS)
def test_resultant_components(vector):
    x, y, z = vector

    assert base_shear(vector) == pytest.approx(np.sqrt(x**2 + y**2))

    assert overturning_moment(vector) == pytest.approx(np.sqrt(x**2 + y**2))

    assert vertical_resultant(vector) == z
    assert torsional_moment(vector) == z


@pytest.mark.parametrize("force", VECTORS[:-1])
@pytest.mark.parametrize("moment", VECTORS)
def test_central_axis_reconstruction(force, moment):
    force = np.asarray(force, dtype=float)
    moment = np.asarray(moment, dtype=float)

    position, couple = resultant_line_of_action(force, moment)

    reconstructed = np.cross(position, force) + couple

    np.testing.assert_allclose(reconstructed, moment, atol=1e-12)

    assert np.dot(position, force) == pytest.approx(0, abs=1e-12)

    np.testing.assert_allclose(
        np.cross(couple, force),
        0,
        atol=1e-12,
    )

    assert effective_lever_arm(force, moment) == pytest.approx(np.linalg.norm(position))


def test_pure_parallel_couple():
    position, couple = resultant_line_of_action(
        [100, 0, 0],
        [500, 0, 0],
    )

    np.testing.assert_allclose(position, 0)
    np.testing.assert_allclose(couple, [500, 0, 0])


def test_zero_force_line_of_action():
    with pytest.raises(ValueError):
        resultant_line_of_action(
            [0, 0, 0],
            [1, 2, 3],
        )


@pytest.mark.parametrize("method,points", METHODS)
@pytest.mark.parametrize("length", [1, 10, 20, 40])
@pytest.mark.parametrize("load", [100, 1000, -500])
def test_uniform_distributed_load(method, points, length, load):
    def loading(coordinates):
        return np.broadcast_to(
            [load, 0, 0],
            coordinates.shape,
        )

    force, moment = integrate_member_force_moment(
        [0, 0, 0],
        [0, 0, length],
        loading,
        points=points,
        method=method,
    )

    np.testing.assert_allclose(
        force,
        [load * length, 0, 0],
        atol=1e-9,
    )

    np.testing.assert_allclose(
        moment,
        [0, load * length**2 / 2, 0],
        atol=1e-8,
    )


@pytest.mark.parametrize("degree", range(6))
@pytest.mark.parametrize("length", [1, 10, 40])
def test_polynomial_force_moment(degree, length):
    def loading(coordinates):
        z = coordinates[:, 2] / length

        result = np.zeros_like(coordinates)
        result[:, 0] = 100 * z**degree

        return result

    force, moment = integrate_member_force_moment(
        [0, 0, 0],
        [0, 0, length],
        loading,
        points=16,
        method="gauss",
    )

    expected_force = 100 * length / (degree + 1)

    expected_moment = 100 * length**2 / (degree + 2)

    np.testing.assert_allclose(force, [expected_force, 0, 0])

    np.testing.assert_allclose(moment, [0, expected_moment, 0])


@pytest.mark.parametrize("method,points", METHODS)
@pytest.mark.parametrize("speed", [-4, -2, 0, 2, 4])
@pytest.mark.parametrize("diameter", [1, 2, 4])
def test_uniform_current(method, points, speed, diameter):
    result = solve(
        current_velocity=speed,
        diameter=diameter,
        method=method,
        points=points,
    )

    density_load = 0.5 * RHO * diameter * speed * abs(speed)

    expected_force = density_load * DEPTH
    expected_moment = density_load * DEPTH**2 / 2

    np.testing.assert_allclose(
        result["total_force"],
        [expected_force, 0, 0],
        atol=1e-8,
    )

    np.testing.assert_allclose(
        result["total_moment"],
        [0, expected_moment, 0],
        atol=1e-7,
    )

    np.testing.assert_allclose(result["inertia_moment"], 0)


@pytest.mark.parametrize("exponent", [0.5, 1, 1.5, 2, 3])
@pytest.mark.parametrize("speed", [-2, 1, 2])
@pytest.mark.parametrize("depth", [10, 20, 40])
def test_power_law_current(exponent, speed, depth):
    result = solve(
        [0, 0, -depth],
        [0, 0, 0],
        depth=depth,
        reference=[0, 0, -depth],
        current_exponent=exponent,
        current_velocity=speed,
        points=16,
    )

    k = 0.5 * RHO * DIAMETER * speed * abs(speed)

    expected_force = k * depth / (2 * exponent + 1)

    expected_moment = k * depth**2 / (2 * exponent + 2)

    np.testing.assert_allclose(
        result["total_force"],
        [expected_force, 0, 0],
    )

    np.testing.assert_allclose(
        result["total_moment"],
        [0, expected_moment, 0],
    )

    expected_arm = depth * (2 * exponent + 1) / (2 * exponent + 2)

    assert effective_lever_arm(
        result["total_force"],
        result["total_moment"],
    ) == pytest.approx(expected_arm)


@pytest.mark.parametrize("angle", [0, 30, 45, 60, 90])
def test_diagonal_member_vertical_contribution(angle):
    theta = np.deg2rad(angle)

    start = np.array([5, 0, -40])

    direction = np.array([np.cos(theta), 0, np.sin(theta)])

    length = 20.0
    end = start + length * direction

    result = solve(start, end)

    # Independent steady-current normal drag solution.
    fx = 8200 * np.sin(theta) ** 3

    fz = -8200 * np.sin(theta) ** 2 * np.cos(theta)

    midpoint = (start + end) / 2

    expected_h = (midpoint[2] + 40) * fx * length

    expected_v = -midpoint[0] * fz * length

    np.testing.assert_allclose(
        result["horizontal_force_moment"],
        [0, expected_h, 0],
        atol=1e-7,
    )

    np.testing.assert_allclose(
        result["vertical_force_moment"],
        [0, expected_v, 0],
        atol=1e-7,
    )

    np.testing.assert_allclose(
        result["total_moment"],
        [0, expected_h + expected_v, 0],
        atol=1e-7,
    )


@pytest.mark.parametrize("direction", [0, 30, 45, 90, 180, 270])
def test_directional_base_shear(direction):
    result = solve(current_direction=direction)

    theta = np.deg2rad(direction)

    expected_force = 328000 * np.array([np.cos(theta), np.sin(theta), 0])

    expected_moment = 6560000 * np.array([-np.sin(theta), np.cos(theta), 0])

    np.testing.assert_allclose(
        result["total_force"],
        expected_force,
        atol=1e-7,
    )

    np.testing.assert_allclose(
        result["total_moment"],
        expected_moment,
        atol=1e-7,
    )


@pytest.mark.parametrize("period", [4, 8, 12])
@pytest.mark.parametrize("depth", [10, 20, 40])
def test_independent_airy_inertia_moment(period, depth):
    gravity = 9.81
    omega = 2 * np.pi / period

    # Independent dispersion solution.
    low = 0.0

    high = max(
        2 * omega**2 / gravity,
        2 * omega / np.sqrt(gravity * depth),
    )

    for _ in range(100):
        middle = (low + high) / 2

        residual = gravity * middle * np.tanh(middle * depth) - omega**2

        if residual > 0:
            high = middle
        else:
            low = middle

    k = (low + high) / 2

    # Integral of q*cosh(k*q)/sinh(k*h)
    # from q=0 to q=h.
    integral = depth / k - np.tanh(k * depth / 2) / k**2

    expected = -RHO * 2 * np.pi * DIAMETER**2 / 4 * omega**2 * integral

    result = solve(
        [0, 0, -depth],
        [0, 0, 0],
        depth=depth,
        reference=[0, 0, -depth],
        wave_height=2,
        period=period,
        time=period / 4,
        current_velocity=0,
        drag_coefficient=0,
        points=32,
    )

    np.testing.assert_allclose(
        result["inertia_moment"],
        [0, expected, 0],
        rtol=1e-8,
        atol=1e-5,
    )

    np.testing.assert_allclose(result["drag_moment"], 0)


@pytest.mark.parametrize("period", [4, 8, 12])
@pytest.mark.parametrize("current", [-1, 0, 1])
@pytest.mark.parametrize("direction", [0, 45, 90])
def test_existing_distributed_force_consistency(period, current, direction):
    start = [0, 0, -40]
    end = [30, 10, 0]

    parameters = {
        "wave_height": 2,
        "period": period,
        "depth": 40,
        "time": np.linspace(0, period, 51),
        "diameter": 4,
        "current_velocity": current,
        "wave_direction": direction,
        "current_direction": 30,
        "current_exponent": 1,
    }

    old = wave_current_member_force(start, end, **parameters)

    new = wave_current_member_force_moment(start, end, **parameters)

    for previous, key in zip(
        old,
        [
            "drag_force",
            "inertia_force",
            "total_force",
        ],
    ):
        np.testing.assert_allclose(
            new[key],
            previous,
            rtol=1e-9,
            atol=1e-6,
        )


@pytest.mark.parametrize("period", [4, 8, 12])
@pytest.mark.parametrize("current", [-1, 0, 1])
def test_endpoint_reversal(period, current):
    start = [0, 0, -40]
    end = [30, 10, 0]

    parameters = {
        "wave_height": 2,
        "period": period,
        "current_velocity": current,
        "time": np.linspace(0, period, 31),
    }

    first = solve(start, end, **parameters)
    second = solve(end, start, **parameters)

    for key in first:
        np.testing.assert_allclose(
            first[key],
            second[key],
            rtol=1e-9,
            atol=1e-5,
        )


@pytest.mark.parametrize(
    "time",
    [
        0.0,
        np.linspace(0, 8, 21),
        np.zeros((2, 5)),
    ],
)
def test_time_broadcasting(time):
    result = solve(
        [0, 0, -40],
        [30, 10, 0],
        wave_height=2,
        time=time,
    )

    for value in result.values():
        assert value.shape == np.shape(time) + (3,)

    np.testing.assert_allclose(
        result["total_force"],
        result["drag_force"] + result["inertia_force"],
    )

    np.testing.assert_allclose(
        result["total_moment"],
        result["drag_moment"] + result["inertia_moment"],
    )

    np.testing.assert_allclose(
        result["total_moment"],
        result["horizontal_force_moment"] + result["vertical_force_moment"],
        rtol=1e-9,
        atol=1e-6,
    )


def test_dry_member():
    result = solve(
        [0, 0, 1],
        [0, 0, 10],
        time=np.linspace(0, 8, 21),
        wave_height=2,
    )

    for value in result.values():
        assert value.shape == (21, 3)
        np.testing.assert_array_equal(value, 0)


def test_partial_submergence():
    result = solve(
        [0, 0, -30],
        [0, 0, 10],
    )

    np.testing.assert_allclose(
        result["total_force"],
        [246000, 0, 0],
    )

    # Wet portion extends from 10 to 40 m
    # above the seabed.
    expected = 8200 * (40**2 - 10**2) / 2

    np.testing.assert_allclose(
        result["total_moment"],
        [0, expected, 0],
    )


def test_wave_moment_reference_transfer():
    parameters = {
        "wave_height": 2,
        "time": np.linspace(0, 8, 21),
    }

    first = solve(**parameters)

    new_reference = [10, 20, -30]

    second = solve(
        **parameters,
        reference=new_reference,
    )

    expected = transfer_moment(
        first["total_moment"],
        first["total_force"],
        old_reference=REFERENCE,
        new_reference=new_reference,
    )

    np.testing.assert_allclose(
        second["total_moment"],
        expected,
        rtol=1e-9,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "method,expected_order",
    [("trapezoidal", 2), ("simpson", 4)],
)
def test_moment_convergence(method, expected_order):
    # Integral of z*exp(z) from zero to one is one.
    exact = 1.0
    errors = []

    for points in [11, 21, 41]:
        rule = trapezoidal_weights if method == "trapezoidal" else simpson_weights

        z, weights = rule(0, 1, points)

        coordinates = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])

        loads = np.column_stack(
            [
                np.exp(z),
                np.zeros_like(z),
                np.zeros_like(z),
            ]
        )

        moment = integrate_distributed_moment(
            coordinates,
            loads,
            weights,
        )

        errors.append(abs(moment[1] - exact))

    orders = np.log2(np.array(errors[:-1]) / errors[1:])

    np.testing.assert_allclose(orders, expected_order, atol=0.05)


@pytest.mark.parametrize(
    "value",
    [0, [1, 2], [1, 2, 3, 4], [1, np.nan, 3]],
)
def test_invalid_vector(value):
    with pytest.raises(ValueError):
        moment_of_force(value, [1, 0, 0])


def test_invalid_reference():
    with pytest.raises(ValueError):
        moment_of_force(
            [1, 2, 3],
            [1, 0, 0],
            reference=[1, 2],
        )


def test_invalid_positions():
    with pytest.raises(ValueError):
        integrate_distributed_moment(
            np.zeros((2, 2, 3)),
            np.ones((2, 3)),
            [1, 1],
        )


def test_invalid_load_shape():
    with pytest.raises(ValueError):
        integrate_distributed_moment(
            np.zeros((5, 3)),
            np.ones((4, 3)),
            np.ones(5),
        )


def test_invalid_weights():
    with pytest.raises(ValueError):
        integrate_distributed_moment(
            np.zeros((2, 3)),
            np.ones((2, 3)),
            [1, -1],
        )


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
        ("method", "invalid"),
    ],
)
def test_invalid_wave_parameters(name, value):
    with pytest.raises(ValueError):
        solve(**{name: value})


def test_invalid_callable():
    with pytest.raises(ValueError):
        integrate_member_force_moment(START, END, 10)


def test_invalid_interval():
    with pytest.raises(ValueError):
        integrate_member_force_moment(
            START,
            END,
            lambda coordinates: coordinates,
            interval=(-1, 1),
        )


def test_zero_length():
    with pytest.raises(ValueError):
        solve(START, START)
