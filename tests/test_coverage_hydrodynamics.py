
"""Additional hydrodynamic edge-case coverage."""

import numpy as np
import pytest

from fluidmec.hydrodynamics import (
    directional_load_envelope,
    harmonic_load_resultant,
    periodic_time_grid,
    refine_periodic_peak,
    sampled_peak,
    simultaneous_load_sum,
    structure_load_history,
)

MEMBERS = [
    {
        "name": "A",
        "group": "Columns",
        "start": [0, 0, -40],
        "end": [0, 0, 0],
        "diameter": 4,
    }
]

PARAMETERS = {
    "wave_height": 2.0,
    "period": 8.0,
    "depth": 40.0,
    "reference": [0, 0, -40],
}


# Scalar validation


@pytest.mark.parametrize(
    "period",
    [[8], [4, 8], [[8]]],
)
def test_period_requires_scalar(period):
    with pytest.raises(ValueError):
        periodic_time_grid(period)


@pytest.mark.parametrize(
    "start",
    [[0], [0, 1], [[0]]],
)
def test_start_requires_scalar(start):
    with pytest.raises(ValueError):
        periodic_time_grid(8, start=start)


# Scalar harmonic loads


@pytest.mark.parametrize(
    "amplitude, phase",
    [
        (1.0, 0.0),
        (100.0, 0.5),
        (1000.0, -0.5),
        (1e6, np.pi / 2),
    ],
)
def test_scalar_harmonic_load(amplitude, phase):
    result_amplitude, result_phase = (
        harmonic_load_resultant(amplitude, phase)
    )

    assert result_amplitude == pytest.approx(amplitude)
    assert result_phase == pytest.approx(phase)


def test_zero_scalar_harmonic_load():
    amplitude, phase = harmonic_load_resultant(
        0.0, 1.5
    )

    assert amplitude == 0.0
    assert phase == 0.0


# Invalid summation dimensions


def test_simultaneous_sum_without_member_axis():
    with pytest.raises(ValueError):
        simultaneous_load_sum([1, 2, 3])


@pytest.mark.parametrize("axis", [-4, 3, 10])
def test_simultaneous_sum_out_of_bounds_axis(axis):
    histories = np.zeros((2, 5, 3))

    with pytest.raises(ValueError):
        simultaneous_load_sum(histories, axis=axis)


def test_simultaneous_sum_negative_member_axis():
    histories = np.ones((4, 5, 3))

    result = simultaneous_load_sum(
        histories, axis=-3
    )

    np.testing.assert_allclose(
        result, np.full((5, 3), 4.0)
    )


# Invalid structural time histories


@pytest.mark.parametrize(
    "time",
    [
        [],
        1.0,
        [[0, 1], [2, 3]],
    ],
)
def test_invalid_structural_time_shape(time):
    with pytest.raises(ValueError):
        structure_load_history(
            MEMBERS,
            time=time,
            **PARAMETERS,
        )


@pytest.mark.parametrize(
    "time",
    [
        [0, 0, 1],
        [0, 2, 1],
        [3, 2, 1],
    ],
)
def test_invalid_structural_time_order(time):
    with pytest.raises(ValueError):
        structure_load_history(
            MEMBERS,
            time=time,
            **PARAMETERS,
        )


# Invalid moment reference geometry


@pytest.mark.parametrize(
    "reference",
    [
        [[0, 0, -40]],
        [[0, 0, -40], [1, 1, -40]],
    ],
)
def test_invalid_structural_reference(reference):
    parameters = {
        **PARAMETERS,
        "reference": reference,
    }

    with pytest.raises(ValueError):
        structure_load_history(
            MEMBERS,
            time=[0, 1],
            **parameters,
        )


# Invalid directional sweep


@pytest.mark.parametrize(
    "directions",
    [
        [],
        45.0,
        [[0, 45], [90, 180]],
    ],
)
def test_invalid_directional_envelope_shape(directions):
    with pytest.raises(ValueError):
        directional_load_envelope(
            MEMBERS,
            directions,
            samples=8,
            **PARAMETERS,
        )


# Peak detection edge cases


def test_single_sample_peak():
    result = sampled_peak([2.0], [-10.0])

    assert result["index"] == 0
    assert result["time"] == 2.0
    assert result["value"] == -10.0


def test_zero_periodic_history():
    result = refine_periodic_peak(
        np.zeros(16),
        period=8,
        absolute=True,
    )

    assert result["objective"] == 0.0
    assert result["offset_samples"] == 0.0


def test_periodic_peak_nonzero_start():
    period = 8.0
    start = 10.0

    time = periodic_time_grid(
        period,
        64,
        start=start,
    )

    values = np.cos(
        2 * np.pi * (time - start) / period
    )

    result = refine_periodic_peak(
        values,
        period,
        start=start,
    )

    assert result["time"] == pytest.approx(start)
    assert result["value"] == pytest.approx(1.0)


def test_refinement_improves_physical_inertia_peak():
    period = 8.0
    phase_offset = 0.3

    parameters = {
        **PARAMETERS,
        "drag_coefficient": 0.0,
        "current_velocity": 0.0,
        "phase_offset": phase_offset,
    }

    sampled = directional_load_envelope(
        MEMBERS,
        [0.0],
        samples=16,
        refine=False,
        **parameters,
    )

    refined = directional_load_envelope(
        MEMBERS,
        [0.0],
        samples=16,
        refine=True,
        **parameters,
    )

    assert (
        refined["peaks"]["base_shear"][0]
        > sampled["peaks"]["base_shear"][0]
    )

    assert (
        refined["peaks"]["overturning"][0]
        > sampled["peaks"]["overturning"][0]
    )

from fluidmec.hydrodynamics import (
    integrate_distributed_load,
    moment_of_force,
)
from fluidmec.hydrodynamics import distributed


def test_distributed_scalar_validation():
    """Reject nonscalar member parameters."""
    with pytest.raises(
        ValueError,
        match="must be a scalar",
    ):
        distributed._scalar(
            [1.0, 2.0],
            "diameter",
        )


def test_nonfinite_member_length(monkeypatch):
    """Reject a nonfinite structural member length."""
    monkeypatch.setattr(
        distributed,
        "member_length",
        lambda *args, **kwargs: np.inf,
    )

    with pytest.raises(
        ValueError,
        match="Member length must be finite",
    ):
        structure_load_history(
            MEMBERS,
            time=[0.0, 1.0],
            **PARAMETERS,
        )

@pytest.mark.parametrize(
    "weights",
    [
        [],
        1.0,
        [[0.5, 0.5]],
        [[[0.5, 0.5]]],
    ],
)
def test_invalid_quadrature_weights(weights):
    """Quadrature weights must form a nonempty vector."""
    with pytest.raises(
        ValueError,
        match="weights must be a nonempty 1D array",
    ):
        integrate_distributed_load(
            load=[100.0, 200.0],
            weights=weights,
        )


@pytest.mark.parametrize(
    "reference",
    [
        [[0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
    ],
)
def test_moment_invalid_reference(reference):
    """A global moment reference must be one point."""
    with pytest.raises(
        ValueError,
        match="reference must have shape",
    ):
        moment_of_force(
            position=[0.0, 0.0, 10.0],
            force=[100.0, 0.0, 0.0],
            reference=reference,
        )


@pytest.mark.parametrize(
    "coefficient",
    [0.0, 0.5, 1.0, 2.0],
)
def test_member_drag_coefficient_override(coefficient):
    """Member-specific drag overrides global drag."""
    members = [
        {
            "name": "Column",
            "start": [0.0, 0.0, -40.0],
            "end": [0.0, 0.0, 0.0],
            "diameter": 4.0,
            "drag_coefficient": coefficient,
        }
    ]

    result = structure_load_history(
        members,
        time=[0.0, 1.0],
        wave_height=0.0,
        period=8.0,
        depth=40.0,
        reference=[0.0, 0.0, -40.0],
        current_velocity=2.0,
        current_direction=0.0,
        density=1025.0,
        drag_coefficient=3.0,
        points=16,
    )

    expected = (
        0.5 * 1025.0
        * coefficient
        * 4.0 * 2.0**2 * 40.0
    )

    np.testing.assert_allclose(
        result["total"]["total_force"][:, 0],
        expected,
        atol=1e-8,
    )


@pytest.mark.parametrize(
    "coefficient",
    [0.0, 1.0, 2.0, 3.0],
)
def test_member_inertia_coefficient_override(coefficient):
    """Member-specific inertia overrides global inertia."""
    member = {
        "name": "Column",
        "start": [0.0, 0.0, -40.0],
        "end": [0.0, 0.0, 0.0],
        "diameter": 4.0,
    }

    parameters = {
        "time": periodic_time_grid(8.0, 32),
        "wave_height": 2.0,
        "period": 8.0,
        "depth": 40.0,
        "reference": [0.0, 0.0, -40.0],
        "current_velocity": 0.0,
        "drag_coefficient": 0.0,
        "points": 16,
    }

    baseline = structure_load_history(
        [member],
        inertia_coefficient=1.0,
        **parameters,
    )

    overridden = structure_load_history(
        [
            {
                **member,
                "inertia_coefficient": coefficient,
            }
        ],
        inertia_coefficient=5.0,
        **parameters,
    )

    np.testing.assert_allclose(
        overridden["total"]["total_force"],
        coefficient * baseline["total"]["total_force"],
        rtol=1e-10,
        atol=1e-7,
    )
