
"""Analytical verification of wave-current loading."""

import numpy as np
import pytest

from fluidmec.hydrodynamics import (
    combined_acceleration,
    combined_velocity,
    current_velocity_ratio,
    drag_amplification_factor,
    flow_reversal_regime,
    morison_force_components,
    peak_absolute_velocity,
    peak_wave_current_drag,
    power_law_current_profile,
    velocity_extrema,
    wave_current_drag,
    wave_current_force_components,
    wave_current_force_from_period,
)
from fluidmec.waves import (
    horizontal_particle_acceleration,
    horizontal_particle_velocity,
    solve_wave_number,
)


@pytest.mark.parametrize(
    "uw", [-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0]
)
@pytest.mark.parametrize(
    "uc", [-3.0, -1.0, 0.0, 1.0, 3.0]
)
def test_combined_velocity(uw, uc):
    assert combined_velocity(uw, uc) == pytest.approx(
        uw + uc
    )


@pytest.mark.parametrize(
    "aw", [-2.0, -1.0, 0.0, 1.0, 2.0]
)
@pytest.mark.parametrize(
    "uc", [-3.0, -1.0, 0.0, 1.0, 3.0]
)
def test_combined_acceleration(aw, uc):
    assert combined_acceleration(aw, uc) == pytest.approx(
        aw
    )


@pytest.mark.parametrize("um", [0.5, 1.0, 2.0, 4.0])
@pytest.mark.parametrize(
    "uc", [-4.0, -2.0, 0.0, 2.0, 4.0]
)
def test_current_ratio(um, uc):
    assert current_velocity_ratio(
        um, uc
    ) == pytest.approx(uc / um)


@pytest.mark.parametrize("um", [0.0, 0.5, 1.0, 2.0, 4.0])
@pytest.mark.parametrize(
    "uc", [-4.0, -2.0, 0.0, 2.0, 4.0]
)
def test_velocity_extrema(um, uc):
    minimum, maximum = velocity_extrema(um, uc)

    assert minimum == pytest.approx(uc - um)
    assert maximum == pytest.approx(uc + um)


@pytest.mark.parametrize("um", [0.0, 0.5, 1.0, 2.0, 4.0])
@pytest.mark.parametrize(
    "uc", [-4.0, -2.0, 0.0, 2.0, 4.0]
)
def test_peak_absolute_velocity(um, uc):
    assert peak_absolute_velocity(
        um, uc
    ) == pytest.approx(um + abs(uc))


@pytest.mark.parametrize("um", [0.5, 1.0, 2.0, 4.0])
@pytest.mark.parametrize(
    "uc", [-4.0, -2.0, 0.0, 2.0, 4.0]
)
def test_drag_amplification(um, uc):
    expected = (1.0 + abs(uc) / um) ** 2

    assert drag_amplification_factor(
        um, uc
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "um, uc, expected",
    [
        (0.0, 0.0, "no_flow"),
        (2.0, 0.0, "reversing_flow"),
        (2.0, 1.0, "reversing_flow"),
        (2.0, -1.0, "reversing_flow"),
        (2.0, 2.0, "touches_zero"),
        (2.0, -2.0, "touches_zero"),
        (2.0, 3.0, "unidirectional_positive"),
        (2.0, -3.0, "unidirectional_negative"),
        (0.0, 1.0, "unidirectional_positive"),
        (0.0, -1.0, "unidirectional_negative"),
    ],
)
def test_flow_reversal_regime(um, uc, expected):
    assert flow_reversal_regime(um, uc) == expected


def test_regime_custom_tolerance():
    assert flow_reversal_regime(
        2.0, 2.001, tolerance=0.01
    ) == "touches_zero"


@pytest.mark.parametrize("depth", [5.0, 20.0, 40.0])
@pytest.mark.parametrize(
    "surface_velocity", [-2.0, 0.0, 1.0, 2.0]
)
@pytest.mark.parametrize(
    "exponent", [1.0 / 7.0, 1.0 / 3.0, 1.0]
)
def test_current_profile(
    depth, surface_velocity, exponent
):
    z = np.linspace(-depth, 0.0, 101)

    result = power_law_current_profile(
        surface_velocity,
        z,
        depth,
        exponent=exponent,
    )

    expected = surface_velocity * (
        (z + depth) / depth
    ) ** exponent

    np.testing.assert_allclose(result, expected)

    assert result[0] == pytest.approx(0.0)
    assert result[-1] == pytest.approx(surface_velocity)


@pytest.mark.parametrize(
    "uw", [-2.0, -1.0, 0.0, 1.0, 2.0]
)
@pytest.mark.parametrize(
    "uc", [-2.0, -1.0, 0.0, 1.0, 2.0]
)
@pytest.mark.parametrize("diameter", [0.5, 1.0, 4.0])
@pytest.mark.parametrize("cd", [0.5, 1.0, 1.5])
def test_wave_current_drag(uw, uc, diameter, cd):
    rho = 1025.0
    velocity = uw + uc

    expected = (
        0.5 * rho * cd * diameter
        * velocity * abs(velocity)
    )

    result = wave_current_drag(
        uw, uc, diameter, cd, rho
    )

    assert result == pytest.approx(expected)


@pytest.mark.parametrize("um", [0.0, 0.5, 2.0, 4.0])
@pytest.mark.parametrize(
    "uc", [-3.0, -1.0, 0.0, 1.0, 3.0]
)
@pytest.mark.parametrize("diameter", [0.5, 2.0, 4.0])
def test_peak_drag_against_time_series(
    um, uc, diameter
):
    theta = np.linspace(0.0, 2.0 * np.pi, 4001)
    uw = um * np.cos(theta)

    drag = wave_current_drag(uw, uc, diameter)

    analytical_peak = peak_wave_current_drag(
        um, uc, diameter
    )

    assert np.max(np.abs(drag)) == pytest.approx(
        analytical_peak, rel=1e-10
    )


@pytest.mark.parametrize("uw", [-2.0, 0.0, 2.0])
@pytest.mark.parametrize("aw", [-1.0, 0.0, 1.0])
@pytest.mark.parametrize("uc", [-1.0, 0.0, 1.0])
def test_force_components(uw, aw, uc):
    rho = 1025.0
    diameter = 4.0
    cd = 1.0
    cm = 2.0

    velocity = uw + uc

    expected_drag = (
        0.5 * rho * cd * diameter
        * velocity * abs(velocity)
    )

    expected_inertia = (
        rho * cm * np.pi * diameter**2 / 4.0 * aw
    )

    drag, inertia, total = wave_current_force_components(
        uw, aw, uc, diameter, cd, cm, rho
    )

    assert drag == pytest.approx(expected_drag)
    assert inertia == pytest.approx(expected_inertia)
    assert total == pytest.approx(
        expected_drag + expected_inertia
    )


def test_zero_current_reproduces_morison():
    velocity = np.linspace(-3.0, 3.0, 100)
    acceleration = np.linspace(2.0, -2.0, 100)

    expected = morison_force_components(
        velocity, acceleration, 4.0
    )

    result = wave_current_force_components(
        velocity, acceleration, 0.0, 4.0
    )

    for actual, reference in zip(result, expected):
        np.testing.assert_allclose(actual, reference)


@pytest.mark.parametrize("uc", [-3.0, -1.0, 0.0, 1.0, 3.0])
def test_steady_current_only(uc):
    drag, inertia, total = wave_current_force_components(
        0.0, 0.0, uc, 4.0
    )

    assert drag == pytest.approx(
        0.5 * 1025.0 * 4.0 * uc * abs(uc)
    )
    assert inertia == 0.0
    assert total == pytest.approx(drag)


def test_zero_flow():
    result = wave_current_force_components(
        0.0, 0.0, 0.0, 4.0
    )

    assert result == (0.0, 0.0, 0.0)


def test_drag_sign_symmetry():
    velocity = np.linspace(-3.0, 3.0, 100)

    positive = wave_current_drag(velocity, 1.0, 4.0)
    negative = wave_current_drag(-velocity, -1.0, 4.0)

    np.testing.assert_allclose(positive, -negative)


def test_inertia_independent_of_current():
    acceleration = np.linspace(-2.0, 2.0, 100)

    _, inertia1, _ = wave_current_force_components(
        2.0, acceleration, 0.0, 4.0
    )

    _, inertia2, _ = wave_current_force_components(
        2.0, acceleration, 3.0, 4.0
    )

    np.testing.assert_allclose(inertia1, inertia2)


def test_nonlinear_drag_interaction():
    combined = wave_current_drag(2.0, 1.0, 4.0)

    wave_only = wave_current_drag(2.0, 0.0, 4.0)
    current_only = wave_current_drag(0.0, 1.0, 4.0)

    assert combined == pytest.approx(18450.0)
    assert wave_only == pytest.approx(8200.0)
    assert current_only == pytest.approx(2050.0)

    assert combined - wave_only - current_only == (
        pytest.approx(8200.0)
    )


def test_velocity_broadcasting():
    wave = np.array([-2.0, 0.0, 2.0])[:, None]
    current = np.array([-1.0, 0.0, 1.0])[None, :]

    result = combined_velocity(wave, current)

    assert result.shape == (3, 3)

    np.testing.assert_allclose(result, wave + current)


def test_acceleration_broadcasting():
    acceleration = np.array([1.0, 2.0, 3.0])[:, None]
    current = np.array([-1.0, 1.0])[None, :]

    result = combined_acceleration(
        acceleration, current
    )

    assert result.shape == (3, 2)

    np.testing.assert_allclose(
        result,
        np.broadcast_to(acceleration, (3, 2)),
    )


def test_force_broadcasting():
    velocity = np.array([-2.0, 0.0, 2.0])[:, None]
    acceleration = np.array([1.0, 0.0, -1.0])[:, None]
    current = np.array([-1.0, 0.0, 1.0])[None, :]

    drag, inertia, total = wave_current_force_components(
        velocity, acceleration, current, 4.0
    )

    assert drag.shape == (3, 3)
    assert inertia.shape == (3, 3)
    assert total.shape == (3, 3)

    np.testing.assert_allclose(total, drag + inertia)


def test_regime_array():
    result = flow_reversal_regime(
        2.0, [-3.0, -2.0, 0.0, 2.0, 3.0]
    )

    np.testing.assert_array_equal(
        result,
        [
            "unidirectional_negative",
            "touches_zero",
            "reversing_flow",
            "touches_zero",
            "unidirectional_positive",
        ],
    )


def test_profile_broadcasting():
    z = np.linspace(-40.0, 0.0, 5)[:, None]
    current = np.array([-2.0, 1.0, 2.0])[None, :]

    result = power_law_current_profile(
        current, z, 40.0
    )

    assert result.shape == (5, 3)

    np.testing.assert_allclose(
        result[-1], current[0]
    )


def test_scalar_output_types():
    assert isinstance(combined_velocity(2, 1), float)
    assert isinstance(combined_acceleration(2, 1), float)
    assert isinstance(current_velocity_ratio(2, 1), float)
    assert isinstance(peak_absolute_velocity(2, 1), float)
    assert isinstance(drag_amplification_factor(2, 1), float)
    assert isinstance(flow_reversal_regime(2, 1), str)

    assert all(
        isinstance(value, float)
        for value in velocity_extrema(2, 1)
    )


@pytest.mark.parametrize("height", [0.0, 1.0, 2.0])
@pytest.mark.parametrize("period", [4.0, 8.0, 12.0])
@pytest.mark.parametrize("depth", [10.0, 20.0, 40.0])
@pytest.mark.parametrize("uc", [-1.0, 0.0, 1.0])
def test_force_from_period(
    height, period, depth, uc
):
    z = -depth / 2.0
    time = np.linspace(0.0, period, 101)

    k = solve_wave_number(period, depth)
    omega = 2.0 * np.pi / period
    theta = -omega * time

    # Independent analytical Airy wave calculation.
    amplitude = height / 2.0

    um = (
        amplitude * omega
        * np.cosh(k * (z + depth))
        / np.sinh(k * depth)
    )

    uw = um * np.cos(theta)
    aw = omega * um * np.sin(theta)

    velocity = uw + uc

    expected_drag = (
        0.5 * 1025.0 * 4.0
        * velocity * np.abs(velocity)
    )

    expected_inertia = (
        1025.0 * 2.0 * np.pi * 4.0**2
        / 4.0 * aw
    )

    drag, inertia, total = wave_current_force_from_period(
        wave_height=height,
        period=period,
        depth=depth,
        x=0.0,
        z=z,
        time=time,
        current_velocity=uc,
        diameter=4.0,
    )

    np.testing.assert_allclose(
        drag, expected_drag, rtol=1e-8, atol=1e-8
    )
    np.testing.assert_allclose(
        inertia, expected_inertia, rtol=1e-8, atol=1e-5
    )
    np.testing.assert_allclose(
        total,
        expected_drag + expected_inertia,
        rtol=1e-8,
        atol=1e-5,
    )


def test_force_from_period_cross_module():
    period = 8.0
    depth = 40.0
    time = np.linspace(0.0, period, 101)
    k = solve_wave_number(period, depth)

    uw = horizontal_particle_velocity(
        amplitude=1.0,
        x=5.0,
        z=-10.0,
        time=time,
        wave_number=k,
        depth=depth,
        phase_offset=0.4,
    )

    aw = horizontal_particle_acceleration(
        amplitude=1.0,
        x=5.0,
        z=-10.0,
        time=time,
        wave_number=k,
        depth=depth,
        phase_offset=0.4,
    )

    expected = morison_force_components(
        uw + 1.0, aw, 4.0
    )

    result = wave_current_force_from_period(
        wave_height=2.0,
        period=period,
        depth=depth,
        x=5.0,
        z=-10.0,
        time=time,
        current_velocity=1.0,
        diameter=4.0,
        phase_offset=0.4,
    )

    for actual, reference in zip(result, expected):
        np.testing.assert_allclose(actual, reference)


def test_force_from_period_depth_time_grid():
    depth = 40.0
    z = np.linspace(-depth, 0.0, 21)[:, None]
    time = np.linspace(0.0, 8.0, 101)[None, :]

    current = power_law_current_profile(
        1.0, z, depth
    )

    drag, inertia, total = wave_current_force_from_period(
        wave_height=2.0,
        period=8.0,
        depth=depth,
        x=0.0,
        z=z,
        time=time,
        current_velocity=current,
        diameter=4.0,
    )

    assert drag.shape == (21, 101)
    assert inertia.shape == (21, 101)
    assert total.shape == (21, 101)

    np.testing.assert_allclose(total, drag + inertia)


@pytest.mark.parametrize(
    "function, args",
    [
        (current_velocity_ratio, (0.0, 1.0)),
        (current_velocity_ratio, (-1.0, 1.0)),
        (velocity_extrema, (-1.0, 0.0)),
        (peak_absolute_velocity, (-1.0, 0.0)),
        (flow_reversal_regime, (-1.0, 0.0)),
        (drag_amplification_factor, (0.0, 1.0)),
        (drag_amplification_factor, (-1.0, 1.0)),
        (power_law_current_profile, (1.0, -41.0, 40.0)),
        (power_law_current_profile, (1.0, 1.0, 40.0)),
        (power_law_current_profile, (1.0, 0.0, 0.0)),
        (power_law_current_profile, (1.0, 0.0, -40.0)),
        (wave_current_drag, (2.0, 1.0, 0.0)),
        (wave_current_drag, (2.0, 1.0, -1.0)),
        (wave_current_drag, (2.0, 1.0, 4.0, -1.0)),
        (peak_wave_current_drag, (-2.0, 1.0, 4.0)),
        (wave_current_force_components, (2, 1, 1, 0)),
        (
            wave_current_force_from_period,
            (-1, 8, 40, 0, -5, 0, 1, 4),
        ),
        (
            wave_current_force_from_period,
            (2, 0, 40, 0, -5, 0, 1, 4),
        ),
        (
            wave_current_force_from_period,
            (2, 8, 40, 0, 1, 0, 1, 4),
        ),
    ],
)
def test_invalid_parameters(function, args):
    with pytest.raises(ValueError):
        function(*args)


@pytest.mark.parametrize(
    "exponent", [0.0, -1.0, np.nan, np.inf]
)
def test_invalid_profile_exponent(exponent):
    with pytest.raises(ValueError):
        power_law_current_profile(
            1.0, -10.0, 40.0, exponent=exponent
        )


@pytest.mark.parametrize(
    "tolerance", [-1.0, np.nan, np.inf, [0.1, 0.2]]
)
def test_invalid_regime_tolerance(tolerance):
    with pytest.raises(ValueError):
        flow_reversal_regime(
            2.0, 1.0, tolerance=tolerance
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "function, remaining_args",
    [
        (combined_velocity, (1.0,)),
        (combined_acceleration, (1.0,)),
        (current_velocity_ratio, (1.0,)),
        (velocity_extrema, (1.0,)),
        (peak_absolute_velocity, (1.0,)),
        (flow_reversal_regime, (1.0,)),
        (drag_amplification_factor, (1.0,)),
        (power_law_current_profile, (-5.0, 40.0)),
        (wave_current_drag, (1.0, 4.0)),
        (peak_wave_current_drag, (1.0, 4.0)),
        (wave_current_force_components, (1.0, 1.0, 4.0)),
        (
            wave_current_force_from_period,
            (8.0, 40.0, 0.0, -5.0, 0.0, 1.0, 4.0),
        ),
    ],
)
def test_nonfinite_inputs(function, remaining_args, value):
    with pytest.raises(ValueError):
        function(value, *remaining_args)


def test_nonfinite_current():
    with pytest.raises(ValueError):
        combined_acceleration(1.0, np.nan)
