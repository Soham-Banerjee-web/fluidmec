"""Tests for advanced hydrodynamic visualisation."""

import numpy as np
import pytest

from fluidmec.visualization.hydrodynamic_data import (
    member_force_magnitudes,
    member_moment_magnitudes,
)


@pytest.mark.parametrize("scale", [0.1, 1, 10, 100, 1e6])
@pytest.mark.parametrize("sign", [-1, 1])
def test_force_magnitude(scale, sign):
    forces = (
        np.array(
            [
                [3, 4, 0],
                [0, 0, 5],
                [2, 3, 6],
            ]
        )
        * scale
        * sign
    )

    expected = np.array([5, 5, 7]) * scale

    np.testing.assert_allclose(
        member_force_magnitudes(forces),
        expected,
    )


@pytest.mark.parametrize("torsion", [0, 10, 1000, -1000])
@pytest.mark.parametrize("scale", [1, 10, 100])
def test_overturning_magnitude(torsion, scale):
    moments = [
        [3 * scale, 4 * scale, torsion],
        [0, 0, torsion],
    ]

    np.testing.assert_allclose(
        member_moment_magnitudes(moments),
        [5 * scale, 0],
    )


@pytest.mark.parametrize("members", [1, 4, 36])
@pytest.mark.parametrize("samples", [1, 16, 128])
def test_vectorised_member_histories(members, samples):
    forces = np.ones((members, samples, 3))

    result = member_force_magnitudes(forces)

    assert result.shape == (members, samples)

    np.testing.assert_allclose(result, np.sqrt(3))


@pytest.mark.parametrize(
    "values",
    [
        [],
        [1, 2, 3],
        [[1, 2]],
        [[1, 2, 3, 4]],
        [[np.nan, 0, 0]],
        [[np.inf, 0, 0]],
    ],
)
@pytest.mark.parametrize(
    "function",
    [
        member_force_magnitudes,
        member_moment_magnitudes,
    ],
)
def test_invalid_vector_histories(function, values):
    with pytest.raises(ValueError):
        function(values)


@pytest.mark.parametrize(
    "function",
    [
        member_force_magnitudes,
        member_moment_magnitudes,
    ],
)
def test_zero_load(function):
    result = function(np.zeros((36, 128, 3)))

    assert result.shape == (36, 128)

    np.testing.assert_array_equal(result, 0)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_numerically_stable_magnitude(scale):
    forces = [[3 * scale, 4 * scale, 0]]

    np.testing.assert_allclose(
        member_force_magnitudes(forces),
        [5 * scale],
        rtol=1e-12,
        atol=0,
    )
