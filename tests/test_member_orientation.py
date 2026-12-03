"""Analytical and numerical tests for member orientation."""

import numpy as np
import pytest

from fluidmec.hydrodynamics import (
    axial_projection,
    drag_force_per_unit_length,
    flow_incidence_angle,
    inertia_force_per_unit_length,
    member_length,
    member_unit_vector,
    member_vector,
    morison_force_per_unit_length,
    normal_projection,
    normal_projection_matrix,
    unit_vector_from_angles,
    vector_drag_force_per_unit_length,
    vector_inertia_force_per_unit_length,
    vector_morison_force_components,
    vector_morison_force_per_unit_length,
)
from fluidmec.waves import (
    particle_acceleration,
    particle_velocity,
    solve_wave_number,
)

RHO = 1025.0
D = 4.0
CD = 1.0
CM = 2.0

DIRECTIONS = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 1, 0],
    [1, 0, 1],
    [0, 1, 1],
    [1, 2, 3],
    [-2, 3, -1],
]

VELOCITIES = [
    [0, 0, 0],
    [2, 0, 0],
    [-2, 0, 0],
    [0, 2, 0],
    [0, 0, 2],
    [1, 2, 3],
    [-3, 2, -1],
]


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_member_geometry(direction):
    start = np.array([10.0, 20.0, -40.0])
    end = start + direction

    np.testing.assert_allclose(
        member_vector(start, end),
        direction,
    )

    assert member_length(start, end) == pytest.approx(np.linalg.norm(direction))

    unit = member_unit_vector(start, end)

    assert np.linalg.norm(unit) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "inclination",
    [-90, -60, -45, -30, 0, 30, 45, 60, 90],
)
@pytest.mark.parametrize(
    "azimuth",
    [0, 30, 90, 180, 270, 360],
)
def test_angle_unit_vector(inclination, azimuth):
    direction = unit_vector_from_angles(inclination, azimuth)

    assert np.linalg.norm(direction) == pytest.approx(1.0)

    expected_z = np.sin(np.deg2rad(inclination))

    assert direction[2] == pytest.approx(expected_z)


@pytest.mark.parametrize("angle", [0, 15, 30, 45, 60, 75, 90])
def test_radian_conversion(angle):
    np.testing.assert_allclose(
        unit_vector_from_angles(angle),
        unit_vector_from_angles(
            np.deg2rad(angle),
            degrees=False,
        ),
        atol=1e-14,
    )


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("velocity", VELOCITIES)
def test_projection_reconstruction(direction, velocity):
    axial = axial_projection(velocity, direction)
    normal = normal_projection(velocity, direction)

    np.testing.assert_allclose(
        axial + normal,
        velocity,
        atol=1e-12,
    )


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("velocity", VELOCITIES)
def test_projection_orthogonality(direction, velocity):
    normal = normal_projection(velocity, direction)

    assert np.dot(normal, direction) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("velocity", VELOCITIES)
def test_pythagorean_identity(direction, velocity):
    axial = axial_projection(velocity, direction)
    normal = normal_projection(velocity, direction)

    expected = np.dot(velocity, velocity)

    actual = np.dot(axial, axial) + np.dot(normal, normal)

    assert actual == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_projection_matrix_properties(direction):
    matrix = normal_projection_matrix(direction)

    np.testing.assert_allclose(matrix.T, matrix, atol=1e-12)

    np.testing.assert_allclose(matrix @ matrix, matrix, atol=1e-12)

    np.testing.assert_allclose(
        matrix @ direction,
        np.zeros(3),
        atol=1e-12,
    )

    assert np.trace(matrix) == pytest.approx(2.0)


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("velocity", VELOCITIES)
def test_matrix_projection_equivalence(direction, velocity):
    matrix = normal_projection_matrix(direction)

    np.testing.assert_allclose(
        matrix @ velocity,
        normal_projection(velocity, direction),
        atol=1e-12,
    )


@pytest.mark.parametrize("angle", [0, 15, 30, 45, 60, 75, 90])
def test_incidence_angle(angle):
    direction = unit_vector_from_angles(angle)

    result = flow_incidence_angle([2, 0, 0], direction)

    assert result == pytest.approx(angle, abs=1e-12)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_incidence_axis_reversal(direction):
    first = flow_incidence_angle([1, 2, 3], direction)

    second = flow_incidence_angle([1, 2, 3], -np.asarray(direction))

    assert first == pytest.approx(second)


@pytest.mark.parametrize("speed", [-4, -2, -1, 0, 1, 2, 4])
@pytest.mark.parametrize("diameter", [0.5, 2.0, 4.0])
@pytest.mark.parametrize("density", [998.2, 1025.0])
def test_scalar_drag_compatibility(speed, diameter, density):
    actual = vector_drag_force_per_unit_length(
        velocity=[speed, 0, 0],
        direction=[0, 0, 1],
        diameter=diameter,
        density=density,
    )

    expected = drag_force_per_unit_length(
        velocity=speed,
        diameter=diameter,
        density=density,
    )

    np.testing.assert_allclose(actual, [expected, 0, 0])


@pytest.mark.parametrize("acceleration", [-2, -1, 0, 1, 2])
@pytest.mark.parametrize("diameter", [0.5, 2.0, 4.0])
@pytest.mark.parametrize("cm", [0.0, 1.0, 2.0])
def test_scalar_inertia_compatibility(acceleration, diameter, cm):
    actual = vector_inertia_force_per_unit_length(
        acceleration=[acceleration, 0, 0],
        direction=[0, 0, 1],
        diameter=diameter,
        inertia_coefficient=cm,
    )

    expected = inertia_force_per_unit_length(
        acceleration=acceleration,
        diameter=diameter,
        inertia_coefficient=cm,
    )

    np.testing.assert_allclose(actual, [expected, 0, 0])


@pytest.mark.parametrize("angle", [0, 15, 30, 45, 60, 75, 90])
@pytest.mark.parametrize("speed", [0.5, 1.0, 2.0, 4.0])
def test_inclined_drag_analytical(angle, speed):
    theta = np.deg2rad(angle)
    direction = unit_vector_from_angles(angle)

    actual = vector_drag_force_per_unit_length(
        velocity=[speed, 0, 0],
        direction=direction,
        diameter=D,
        drag_coefficient=CD,
        density=RHO,
    )

    coefficient = 0.5 * RHO * CD * D * speed**2

    expected = coefficient * np.array(
        [
            np.sin(theta) ** 3,
            0,
            -(np.sin(theta) ** 2) * np.cos(theta),
        ]
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-10,
        atol=1e-9,
    )


@pytest.mark.parametrize("angle", [0, 15, 30, 45, 60, 75, 90])
@pytest.mark.parametrize("acceleration", [-2, 0, 1, 2])
def test_inclined_inertia_analytical(angle, acceleration):
    theta = np.deg2rad(angle)
    direction = unit_vector_from_angles(angle)

    actual = vector_inertia_force_per_unit_length(
        acceleration=[acceleration, 0, 0],
        direction=direction,
        diameter=D,
        inertia_coefficient=CM,
        density=RHO,
    )

    coefficient = RHO * CM * np.pi * D**2 / 4 * acceleration

    expected = coefficient * np.array(
        [
            np.sin(theta) ** 2,
            0,
            -np.sin(theta) * np.cos(theta),
        ]
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-10,
        atol=1e-9,
    )


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("velocity", VELOCITIES)
def test_force_normal_to_member(direction, velocity):
    force = vector_morison_force_per_unit_length(
        velocity=velocity,
        acceleration=[1, -2, 3],
        direction=direction,
        diameter=D,
    )

    assert np.dot(force, direction) == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("velocity", VELOCITIES)
def test_member_axis_reversal(direction, velocity):
    first = vector_morison_force_per_unit_length(
        velocity=velocity,
        acceleration=[1, 2, 3],
        direction=direction,
        diameter=D,
    )

    second = vector_morison_force_per_unit_length(
        velocity=velocity,
        acceleration=[1, 2, 3],
        direction=-np.asarray(direction),
        diameter=D,
    )

    np.testing.assert_allclose(first, second, atol=1e-10)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_parallel_flow(direction):
    force = vector_morison_force_per_unit_length(
        velocity=np.asarray(direction) * 2.0,
        acceleration=np.asarray(direction) * 0.5,
        direction=direction,
        diameter=D,
    )

    np.testing.assert_allclose(force, np.zeros(3), atol=1e-9)


@pytest.mark.parametrize("factor", [0.5, 2.0, 3.0])
def test_drag_velocity_scaling(factor):
    velocity = np.array([2.0, 1.0, 0.5])

    original = vector_drag_force_per_unit_length(velocity, [0, 0, 1], D)

    scaled = vector_drag_force_per_unit_length(velocity * factor, [0, 0, 1], D)

    np.testing.assert_allclose(scaled, original * factor**2)


@pytest.mark.parametrize("factor", [0.5, 2.0, 3.0])
def test_inertia_diameter_scaling(factor):
    original = vector_inertia_force_per_unit_length([1, 2, 3], [0, 0, 1], D)

    scaled = vector_inertia_force_per_unit_length([1, 2, 3], [0, 0, 1], D * factor)

    np.testing.assert_allclose(scaled, original * factor**2)


@pytest.mark.parametrize("factor", [0.5, 2.0, 3.0])
def test_density_scaling(factor):
    original = vector_morison_force_per_unit_length(
        [2, 1, 0],
        [1, 2, 0],
        [0, 0, 1],
        D,
        density=RHO,
    )

    scaled = vector_morison_force_per_unit_length(
        [2, 1, 0],
        [1, 2, 0],
        [0, 0, 1],
        D,
        density=RHO * factor,
    )

    np.testing.assert_allclose(scaled, original * factor)


@pytest.mark.parametrize("seed", range(20))
def test_rotational_invariance(seed):
    rng = np.random.default_rng(seed)

    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))

    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1

    velocity = rng.normal(size=3)
    acceleration = rng.normal(size=3)
    direction = rng.normal(size=3)

    original = vector_morison_force_per_unit_length(
        velocity, acceleration, direction, D
    )

    rotated = vector_morison_force_per_unit_length(
        rotation @ velocity,
        rotation @ acceleration,
        rotation @ direction,
        D,
    )

    np.testing.assert_allclose(
        rotated,
        rotation @ original,
        rtol=1e-10,
        atol=1e-8,
    )


@pytest.mark.parametrize("seed", range(20))
def test_independent_vector_formula(seed):
    rng = np.random.default_rng(seed)

    velocity = rng.normal(size=3)
    acceleration = rng.normal(size=3)
    direction = rng.normal(size=3)

    axis = direction / np.linalg.norm(direction)

    # Independent double-cross-product formulation.
    un = np.cross(axis, np.cross(velocity, axis))

    an = np.cross(axis, np.cross(acceleration, axis))

    expected_drag = 0.5 * RHO * CD * D * np.linalg.norm(un) * un

    expected_inertia = RHO * CM * np.pi * D**2 / 4 * an

    drag, inertia, total = vector_morison_force_components(
        velocity,
        acceleration,
        direction,
        D,
        CD,
        CM,
        RHO,
    )

    np.testing.assert_allclose(drag, expected_drag, atol=1e-9)

    np.testing.assert_allclose(inertia, expected_inertia, atol=1e-9)

    np.testing.assert_allclose(
        total,
        expected_drag + expected_inertia,
        atol=1e-9,
    )


def test_reference_45_degree_member():
    direction = unit_vector_from_angles(45)

    drag, inertia, total = vector_morison_force_components(
        [2, 0, 0],
        [1, 0, 0],
        direction,
        D,
    )

    expected_drag = 2050 * np.sqrt(2)
    expected_inertia = 4100 * np.pi

    np.testing.assert_allclose(
        drag,
        [expected_drag, 0, -expected_drag],
        atol=1e-8,
    )

    np.testing.assert_allclose(
        inertia,
        [expected_inertia, 0, -expected_inertia],
        atol=1e-8,
    )

    np.testing.assert_allclose(total, drag + inertia)


def test_time_series_broadcasting():
    time = np.linspace(0, 8, 101)

    velocity = np.column_stack(
        (
            2 * np.cos(time),
            np.zeros_like(time),
            np.sin(time),
        )
    )

    acceleration = np.column_stack(
        (
            -2 * np.sin(time),
            np.zeros_like(time),
            np.cos(time),
        )
    )

    result = vector_morison_force_per_unit_length(velocity, acceleration, [0, 0, 1], D)

    assert result.shape == (101, 3)

    expected = morison_force_per_unit_length(
        velocity=velocity[:, 0],
        acceleration=acceleration[:, 0],
        diameter=D,
    )

    np.testing.assert_allclose(result[:, 0], expected)

    np.testing.assert_allclose(result[:, 1:], 0, atol=1e-10)


def test_multiple_member_broadcasting():
    angles = np.array([0, 30, 45, 60, 90])

    directions = unit_vector_from_angles(angles)
    directions = directions[:, None, :]

    time = np.linspace(0, 8, 101)

    velocity = np.stack(
        (
            np.cos(time),
            np.zeros_like(time),
            np.sin(time),
        ),
        axis=-1,
    )

    result = vector_morison_force_per_unit_length(
        velocity=velocity,
        acceleration=[1, 0, 0],
        direction=directions,
        diameter=D,
    )

    assert result.shape == (5, 101, 3)

    for i in range(5):
        expected = vector_morison_force_per_unit_length(
            velocity,
            [1, 0, 0],
            directions[i, 0],
            D,
        )

        np.testing.assert_allclose(result[i], expected)


def test_diameter_broadcasting():
    diameters = np.array([1.0, 2.0, 4.0])

    result = vector_drag_force_per_unit_length(
        [2, 0, 0],
        [0, 0, 1],
        diameters,
    )

    assert result.shape == (3, 3)

    np.testing.assert_allclose(
        result[:, 0],
        0.5 * RHO * diameters * 4,
    )


def test_batched_member_geometry():
    starts = np.zeros((3, 3))
    ends = np.diag([1.0, 2.0, 3.0])

    np.testing.assert_allclose(
        member_length(starts, ends),
        [1, 2, 3],
    )

    np.testing.assert_allclose(
        member_unit_vector(starts, ends),
        np.eye(3),
    )


def test_batched_projection_matrix():
    matrices = normal_projection_matrix(np.eye(3))

    assert matrices.shape == (3, 3, 3)

    for i in range(3):
        expected = np.eye(3)
        expected[i, i] = 0

        np.testing.assert_allclose(matrices[i], expected)


def test_angle_broadcasting():
    result = unit_vector_from_angles(
        np.array([0, 30, 90])[:, None],
        np.array([0, 90]),
    )

    assert result.shape == (3, 2, 3)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_direction_normalisation_stability(scale):
    expected = normal_projection([2, 3, 4], [1, 2, 3])

    actual = normal_projection(
        [2, 3, 4],
        np.array([1, 2, 3]) * scale,
    )

    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize("period", [4.0, 8.0, 12.0])
@pytest.mark.parametrize("depth", [10.0, 20.0, 40.0])
@pytest.mark.parametrize("current", [-1.0, 0.0, 1.0])
def test_airy_wave_integration(period, depth, current):
    k = solve_wave_number(period, depth)
    time = np.linspace(0, period, 101)

    u, w = particle_velocity(
        amplitude=1.0,
        x=0.0,
        z=-depth / 2,
        time=time,
        wave_number=k,
        depth=depth,
    )

    ax, az = particle_acceleration(
        amplitude=1.0,
        x=0.0,
        z=-depth / 2,
        time=time,
        wave_number=k,
        depth=depth,
    )

    velocity = np.stack(
        (u + current, np.zeros_like(u), w),
        axis=-1,
    )

    acceleration = np.stack(
        (ax, np.zeros_like(ax), az),
        axis=-1,
    )

    result = vector_morison_force_per_unit_length(
        velocity,
        acceleration,
        [0, 0, 1],
        D,
    )

    expected = morison_force_per_unit_length(
        velocity=u + current,
        acceleration=ax,
        diameter=D,
    )

    np.testing.assert_allclose(result[:, 0], expected, atol=1e-9)

    np.testing.assert_allclose(result[:, 1:], 0, atol=1e-9)


@pytest.mark.parametrize(
    "invalid",
    [
        1.0,
        [],
        [1, 2],
        [1, 2, 3, 4],
        [np.nan, 0, 1],
        [np.inf, 0, 1],
    ],
)
def test_invalid_vector(invalid):
    with pytest.raises(ValueError):
        normal_projection(invalid, [0, 0, 1])


@pytest.mark.parametrize(
    "invalid",
    [
        [0, 0, 0],
        [1, 2],
        [np.nan, 0, 1],
        [np.inf, 0, 1],
    ],
)
def test_invalid_direction(invalid):
    with pytest.raises(ValueError):
        normal_projection([1, 2, 3], invalid)


def test_zero_length_member():
    with pytest.raises(ValueError):
        member_length([0, 0, 0], [0, 0, 0])

    with pytest.raises(ValueError):
        member_unit_vector([0, 0, 0], [0, 0, 0])


def test_zero_velocity_incidence():
    with pytest.raises(ValueError):
        flow_incidence_angle([0, 0, 0], [0, 0, 1])


@pytest.mark.parametrize("angle", [-100, 91, 180, np.nan, np.inf])
def test_invalid_inclination(angle):
    with pytest.raises(ValueError):
        unit_vector_from_angles(angle)


@pytest.mark.parametrize("diameter", [0, -1, np.nan, np.inf])
def test_invalid_diameter(diameter):
    with pytest.raises(ValueError):
        vector_drag_force_per_unit_length([2, 0, 0], [0, 0, 1], diameter)

    with pytest.raises(ValueError):
        vector_inertia_force_per_unit_length([1, 0, 0], [0, 0, 1], diameter)


@pytest.mark.parametrize("density", [0, -1, np.nan, np.inf])
def test_invalid_density(density):
    with pytest.raises(ValueError):
        vector_morison_force_per_unit_length(
            [2, 0, 0],
            [1, 0, 0],
            [0, 0, 1],
            D,
            density=density,
        )


@pytest.mark.parametrize("coefficient", [-1, np.nan, np.inf])
def test_invalid_coefficients(coefficient):
    with pytest.raises(ValueError):
        vector_drag_force_per_unit_length(
            [2, 0, 0],
            [0, 0, 1],
            D,
            drag_coefficient=coefficient,
        )

    with pytest.raises(ValueError):
        vector_inertia_force_per_unit_length(
            [1, 0, 0],
            [0, 0, 1],
            D,
            inertia_coefficient=coefficient,
        )


def test_zero_coefficients():
    result = vector_morison_force_per_unit_length(
        [2, 0, 0],
        [1, 0, 0],
        [0, 0, 1],
        D,
        drag_coefficient=0,
        inertia_coefficient=0,
    )

    np.testing.assert_array_equal(result, np.zeros(3))
