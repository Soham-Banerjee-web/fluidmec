"""Analytical verification of phase-dependent loading."""

import numpy as np
import pytest

from fluidmec.hydrodynamics import (
    directional_load_envelope,
    directional_wave_phase,
    harmonic_load_resultant,
    periodic_time_grid,
    projected_wave_distance,
    refine_periodic_peak,
    sampled_peak,
    simultaneous_load_sum,
    spatial_phase_difference,
    structure_load_history,
    wave_current_member_force_moment,
    wave_direction_vector,
    wave_phase_time_delay,
)
from fluidmec.waves import solve_wave_number

DIRECTIONS = [
    0,
    30,
    45,
    60,
    90,
    120,
    180,
    270,
    360,
    -45,
]

POSITIONS = [
    [0, 0, 0],
    [30, 0, -40],
    [0, 30, -20],
    [30, 30, 0],
    [-15, 15, -10],
]

MEMBERS = [
    {
        "name": "A",
        "group": "Columns",
        "start": [0, 0, -40],
        "end": [0, 0, 0],
        "diameter": 4,
    },
    {
        "name": "B",
        "group": "Columns",
        "start": [30, 0, -40],
        "end": [30, 0, 0],
        "diameter": 4,
    },
]

REFERENCE = [0, 0, -40]


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_direction_vector(direction):
    angle = np.deg2rad(direction)

    expected = [
        np.cos(angle),
        np.sin(angle),
        0,
    ]

    actual = wave_direction_vector(direction)

    np.testing.assert_allclose(actual, expected)

    assert np.linalg.norm(actual) == pytest.approx(1)


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_projected_distance(position, direction):
    angle = np.deg2rad(direction)

    expected = position[0] * np.cos(angle) + position[1] * np.sin(angle)

    assert projected_wave_distance(position, direction) == pytest.approx(
        expected, abs=1e-12
    )


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("time", [0, 1, 4, 8])
def test_directional_phase(position, direction, time):
    k = 0.04256
    omega = 2 * np.pi / 8
    angle = np.deg2rad(direction)

    expected = (
        k * (position[0] * np.cos(angle) + position[1] * np.sin(angle))
        - omega * time
        + 0.3
    )

    actual = directional_wave_phase(
        position,
        time,
        k,
        omega,
        direction=direction,
        phase_offset=0.3,
    )

    assert actual == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("first", POSITIONS)
@pytest.mark.parametrize("second", POSITIONS)
@pytest.mark.parametrize("direction", [0, 45, 90, 180])
def test_phase_difference(first, second, direction):
    k = 0.05
    omega = 0.8

    a = directional_wave_phase(
        first,
        3,
        k,
        omega,
        direction=direction,
    )

    b = directional_wave_phase(
        second,
        3,
        k,
        omega,
        direction=direction,
    )

    actual = spatial_phase_difference(
        first,
        second,
        k,
        direction=direction,
    )

    assert actual == pytest.approx(b - a, abs=1e-12)


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("period", [4, 8, 12])
def test_travel_delay(direction, period):
    first = [0, 0, 0]
    second = [30, 15, 0]

    k = 0.05
    omega = 2 * np.pi / period

    delta = spatial_phase_difference(
        first,
        second,
        k,
        direction=direction,
    )

    delay = wave_phase_time_delay(delta, omega)

    a = directional_wave_phase(
        first,
        2,
        k,
        omega,
        direction=direction,
    )

    b = directional_wave_phase(
        second,
        2 + delay,
        k,
        omega,
        direction=direction,
    )

    assert a == pytest.approx(b, abs=1e-12)


@pytest.mark.parametrize("amplitude", [1, 100, 1e6])
@pytest.mark.parametrize("degrees", [0, 30, 60, 90, 120, 180, 270, 360])
def test_two_harmonic_loads(amplitude, degrees):
    phase = np.deg2rad(degrees)

    result, _ = harmonic_load_resultant(
        [amplitude, amplitude],
        [0, phase],
    )

    expected = 2 * amplitude * abs(np.cos(phase / 2))

    assert result == pytest.approx(
        expected,
        rel=1e-12,
        abs=1e-8,
    )


@pytest.mark.parametrize("seed", range(20))
def test_general_harmonic_reconstruction(seed):
    rng = np.random.default_rng(seed)

    amplitudes = rng.uniform(1, 100, 10)
    phases = rng.uniform(-np.pi, np.pi, 10)

    amplitude, phase = harmonic_load_resultant(amplitudes, phases)

    theta = np.linspace(0, 2 * np.pi, 101)

    direct = np.sum(
        amplitudes[:, None] * np.cos(theta[None, :] - phases[:, None]),
        axis=0,
    )

    reconstructed = amplitude * np.cos(theta - phase)

    np.testing.assert_allclose(
        reconstructed,
        direct,
        atol=1e-10,
    )


def test_complete_cancellation():
    amplitude, phase = harmonic_load_resultant(
        [100, 100],
        [0, np.pi],
    )

    assert amplitude == 0
    assert phase == 0


def test_batched_harmonic_combination():
    amplitudes = [[1, 2], [1, 2]]
    phases = [[0, 0], [np.pi, np.pi / 2]]

    result, _ = harmonic_load_resultant(amplitudes, phases)

    np.testing.assert_allclose(result, [0, 2 * np.sqrt(2)])


@pytest.mark.parametrize("period", [1, 4, 8, 12])
@pytest.mark.parametrize("samples", [3, 8, 32, 256])
@pytest.mark.parametrize("start", [-2, 0, 3])
def test_periodic_grid(period, samples, start):
    time = periodic_time_grid(period, samples, start=start)

    assert len(time) == samples
    assert time[0] == pytest.approx(start)
    assert time[-1] < start + period

    np.testing.assert_allclose(np.diff(time), period / samples)


@pytest.mark.parametrize("seed", range(10))
def test_simultaneous_sum(seed):
    rng = np.random.default_rng(seed)
    histories = rng.normal(size=(5, 101, 3))

    expected = sum(histories[index] for index in range(5))

    np.testing.assert_allclose(
        simultaneous_load_sum(histories),
        expected,
    )


def test_opposing_member_loads():
    first = np.array([[10, 0, 0], [0, 20, 0]])

    histories = np.stack([first, -first])

    np.testing.assert_allclose(simultaneous_load_sum(histories), 0)


@pytest.mark.parametrize("samples", [8, 16, 32, 64])
@pytest.mark.parametrize("phase", [0.01, 0.3, 0.71, 2.2, 6.25])
def test_periodic_peak_refinement(samples, phase):
    period = 8.0

    time = periodic_time_grid(period, samples)

    values = np.cos(2 * np.pi * time / period - phase)

    sampled = sampled_peak(time, values)

    refined = refine_periodic_peak(values, period)

    assert refined["objective"] >= (sampled["objective"] - 1e-14)

    exact_time = (phase * period / (2 * np.pi)) % period

    sampled_error = abs(
        (sampled["time"] - exact_time + period / 2) % period - period / 2
    )

    refined_error = abs(
        (refined["time"] - exact_time + period / 2) % period - period / 2
    )

    assert refined_error <= sampled_error + 1e-12

    assert abs(1 - refined["objective"]) <= abs(1 - sampled["objective"]) + 1e-12


def test_signed_absolute_peak():
    time = [0, 1, 2]
    values = [1, -5, 3]

    result = sampled_peak(time, values, absolute=True)

    assert result["index"] == 1
    assert result["value"] == -5
    assert result["objective"] == 5


def test_constant_periodic_history():
    result = refine_periodic_peak(np.full(16, 5.0), 8)

    assert result["value"] == 5
    assert result["offset_samples"] == 0


def test_negative_absolute_refinement():
    time = periodic_time_grid(8, 32)

    values = -2 - np.cos(2 * np.pi * time / 8 - 0.3)

    result = refine_periodic_peak(values, 8, absolute=True)

    assert result["value"] < 0
    assert result["objective"] == pytest.approx(3, abs=0.001)


def test_temporal_convergence():
    errors = []
    refined_errors = []

    for samples in [16, 32, 64, 128]:
        # Keep the true peak one-quarter of a grid
        # interval from the first sample.
        phase = 2 * np.pi * 0.25 / samples

        time = periodic_time_grid(1, samples)

        values = np.cos(2 * np.pi * time - phase)

        peak = sampled_peak(time, values)

        refined = refine_periodic_peak(values, 1)

        errors.append(1 - peak["objective"])

        refined_errors.append(abs(1 - refined["objective"]))

    orders = np.log2(np.array(errors[:-1]) / errors[1:])

    np.testing.assert_allclose(orders, 2, atol=0.02)

    assert refined_errors[-1] < errors[-1]


@pytest.mark.parametrize("direction", [0, 45, 90, 180])
@pytest.mark.parametrize("current", [-1, 0, 1])
def test_structure_member_consistency(direction, current):
    time = periodic_time_grid(8, 32)

    parameters = {
        "wave_height": 2,
        "period": 8,
        "depth": 40,
        "time": time,
        "reference": REFERENCE,
        "wave_direction": direction,
        "current_velocity": current,
        "points": 16,
    }

    history = structure_load_history(MEMBERS, **parameters)

    individual = [
        wave_current_member_force_moment(
            member["start"],
            member["end"],
            diameter=member["diameter"],
            **parameters,
        )
        for member in MEMBERS
    ]

    for key in history["total"]:
        expected = sum(item[key] for item in individual)

        np.testing.assert_allclose(
            history["total"][key],
            expected,
            atol=1e-8,
        )


@pytest.mark.parametrize("direction", [0, 30, 90])
def test_moment_contributions(direction):
    result = structure_load_history(
        MEMBERS,
        time=periodic_time_grid(8, 32),
        wave_height=2,
        period=8,
        depth=40,
        reference=REFERENCE,
        wave_direction=direction,
        current_velocity=1,
        points=16,
    )["total"]

    np.testing.assert_allclose(
        result["total_moment"],
        result["drag_moment"] + result["inertia_moment"],
        rtol=1e-9,
        atol=1e-5,
    )

    np.testing.assert_allclose(
        result["total_moment"],
        result["horizontal_force_moment"] + result["vertical_force_moment"],
        rtol=1e-9,
        atol=1e-5,
    )


@pytest.mark.parametrize("phase", [0, np.pi / 3, np.pi / 2, np.pi])
def test_two_column_inertia_cancellation(phase):
    k = solve_wave_number(period=8, depth=40)

    separation = phase / k

    members = [
        MEMBERS[0],
        {
            **MEMBERS[1],
            "start": [separation, 0, -40],
            "end": [separation, 0, 0],
        },
    ]

    time = periodic_time_grid(8, 128)

    result = structure_load_history(
        members,
        time=time,
        wave_height=2,
        period=8,
        depth=40,
        reference=REFERENCE,
        drag_coefficient=0,
        current_velocity=0,
        points=24,
    )

    single = result["members"][0]["total_force"][:, 0]

    combined = result["total"]["total_force"][:, 0]

    expected = 2 * np.max(np.abs(single)) * abs(np.cos(phase / 2))

    peak = refine_periodic_peak(combined, 8, absolute=True)

    assert peak["objective"] == pytest.approx(
        expected,
        rel=2e-4,
        abs=1e-5,
    )


@pytest.mark.parametrize("refine", [False, True])
def test_steady_current_directional_envelope(refine):
    result = directional_load_envelope(
        MEMBERS,
        [0, 45, 90, 180, 270],
        wave_height=0,
        period=8,
        depth=40,
        samples=16,
        reference=REFERENCE,
        current_velocity=2,
        points=8,
        refine=refine,
    )

    np.testing.assert_allclose(
        result["peaks"]["base_shear"],
        656000,
    )

    np.testing.assert_allclose(
        result["peaks"]["overturning"],
        13120000,
    )


def test_refined_envelope_not_below_sampled():
    parameters = {
        "wave_height": 2,
        "period": 8,
        "depth": 40,
        "samples": 16,
        "reference": REFERENCE,
        "current_velocity": 1,
        "points": 12,
    }

    directions = [0, 30, 90]

    coarse = directional_load_envelope(
        MEMBERS,
        directions,
        refine=False,
        **parameters,
    )

    refined = directional_load_envelope(
        MEMBERS,
        directions,
        refine=True,
        **parameters,
    )

    for key in coarse["peaks"]:
        assert np.all(refined["peaks"][key] >= coarse["peaks"][key] - 1e-9)


def test_directional_phase_broadcasting():
    positions = np.array(POSITIONS)[:, None, :]
    time = np.linspace(0, 8, 11)

    result = directional_wave_phase(
        positions,
        time,
        0.05,
        2 * np.pi / 8,
    )

    assert result.shape == (5, 11)


@pytest.mark.parametrize("samples", [0, 1, 2, 3.5, True])
def test_invalid_samples(samples):
    with pytest.raises(ValueError):
        periodic_time_grid(8, samples)


@pytest.mark.parametrize("period", [0, -1, np.nan, np.inf])
def test_invalid_period(period):
    with pytest.raises(ValueError):
        periodic_time_grid(period)


@pytest.mark.parametrize("value", [0, -1, np.nan])
def test_invalid_wave_number(value):
    with pytest.raises(ValueError):
        directional_wave_phase([0, 0, 0], 0, value, 1)


def test_invalid_frequency():
    with pytest.raises(ValueError):
        wave_phase_time_delay(1, 0)


def test_invalid_position():
    with pytest.raises(ValueError):
        projected_wave_distance([1, 2], 0)


def test_negative_harmonic_amplitude():
    with pytest.raises(ValueError):
        harmonic_load_resultant([-1, 2], [0, 1])


def test_invalid_sum_axis():
    with pytest.raises(ValueError):
        simultaneous_load_sum(np.zeros((2, 5, 3)), axis=-1)


def test_nonmonotonic_time():
    with pytest.raises(ValueError):
        sampled_peak([0, 2, 1], [1, 2, 3])


def test_invalid_peak_shape():
    with pytest.raises(ValueError):
        sampled_peak([0, 1], [1, 2, 3])


def test_invalid_refinement():
    with pytest.raises(ValueError):
        refine_periodic_peak([1, 2], 8)


@pytest.mark.parametrize(
    "members",
    [
        [],
        [{}],
        [None],
        [
            {
                "start": [0, 0, -40],
                "end": [0, 0, 0],
                "diameter": 4,
                "unknown": 1,
            }
        ],
        [MEMBERS[0], MEMBERS[0]],
    ],
)
def test_invalid_members(members):
    with pytest.raises(ValueError):
        structure_load_history(
            members,
            time=[0, 1],
            wave_height=0,
            period=8,
            depth=40,
        )


def test_duplicate_directions():
    with pytest.raises(ValueError):
        directional_load_envelope(
            MEMBERS,
            [0, 360],
            wave_height=2,
            period=8,
            depth=40,
        )
