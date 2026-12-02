"""Tests for fundamental wave mechanics parameters."""

import numpy as np
import pytest

from fluidmec.waves import (
    angular_frequency,
    dimensionless_amplitude,
    dimensionless_depth,
    phase_velocity,
    relative_water_depth,
    wave_amplitude,
    wave_frequency,
    wave_height,
    wave_number,
    wave_period,
    wave_regime,
    wave_steepness,
    wavelength,
)


@pytest.mark.parametrize(
    "height, expected",
    [(0.0, 0.0), (2.0, 1.0), (5.0, 2.5)],
)
def test_wave_amplitude(height, expected):
    assert wave_amplitude(height) == pytest.approx(expected)


@pytest.mark.parametrize(
    "amplitude, expected",
    [(0.0, 0.0), (1.0, 2.0), (2.5, 5.0)],
)
def test_wave_height(amplitude, expected):
    assert wave_height(amplitude) == pytest.approx(expected)


@pytest.mark.parametrize("height", [0.0, 0.1, 2.0, 10.0])
def test_height_amplitude_round_trip(height):
    assert wave_height(wave_amplitude(height)) == pytest.approx(
        height
    )


@pytest.mark.parametrize(
    "period, expected",
    [(2.0, 0.5), (5.0, 0.2), (8.0, 0.125), (10.0, 0.1)],
)
def test_wave_frequency(period, expected):
    assert wave_frequency(period) == pytest.approx(expected)


@pytest.mark.parametrize(
    "frequency, expected",
    [(0.5, 2.0), (0.2, 5.0), (0.125, 8.0)],
)
def test_wave_period(frequency, expected):
    assert wave_period(frequency) == pytest.approx(expected)


@pytest.mark.parametrize("period", [0.1, 1.0, 8.0, 20.0])
def test_frequency_period_round_trip(period):
    assert wave_period(wave_frequency(period)) == pytest.approx(
        period
    )


@pytest.mark.parametrize("period", [1.0, 5.0, 8.0, 20.0])
def test_angular_frequency(period):
    assert angular_frequency(period) == pytest.approx(
        2.0 * np.pi / period
    )


def test_angular_frequency_identity():
    period = np.linspace(1.0, 30.0, 100)

    np.testing.assert_allclose(
        angular_frequency(period),
        2.0 * np.pi * wave_frequency(period),
    )


@pytest.mark.parametrize("length", [1.0, 10.0, 80.0, 500.0])
def test_wave_number(length):
    assert wave_number(length) == pytest.approx(
        2.0 * np.pi / length
    )


def test_wavelength():
    assert wavelength(2.0 * np.pi / 80.0) == pytest.approx(
        80.0
    )


@pytest.mark.parametrize("length", [1.0, 10.0, 80.0, 500.0])
def test_wavelength_round_trip(length):
    assert wavelength(wave_number(length)) == pytest.approx(
        length
    )


@pytest.mark.parametrize(
    "height, length, expected",
    [(0.0, 80.0, 0.0), (2.0, 80.0, 0.025)],
)
def test_wave_steepness(height, length, expected):
    assert wave_steepness(height, length) == pytest.approx(
        expected
    )


def test_dimensionless_amplitude():
    assert dimensionless_amplitude(
        1.0, 2.0 * np.pi / 80.0
    ) == pytest.approx(np.pi / 40.0)


def test_dimensionless_amplitude_identity():
    height = np.linspace(0.0, 5.0, 100)
    length = 80.0

    np.testing.assert_allclose(
        dimensionless_amplitude(
            wave_amplitude(height),
            wave_number(length),
        ),
        np.pi * wave_steepness(height, length),
    )


def test_relative_water_depth():
    assert relative_water_depth(20.0, 80.0) == pytest.approx(
        0.25
    )


def test_dimensionless_depth():
    assert dimensionless_depth(
        20.0, wave_number(80.0)
    ) == pytest.approx(np.pi / 2.0)


def test_dimensionless_depth_identity():
    depth = np.linspace(1.0, 100.0, 100)
    length = 80.0

    np.testing.assert_allclose(
        dimensionless_depth(depth, wave_number(length)),
        2.0 * np.pi * relative_water_depth(depth, length),
    )


def test_phase_velocity():
    assert phase_velocity(80.0, 8.0) == pytest.approx(10.0)


def test_phase_velocity_identity():
    length = np.linspace(10.0, 500.0, 100)
    period = 8.0

    np.testing.assert_allclose(
        phase_velocity(length, period),
        angular_frequency(period) / wave_number(length),
    )


@pytest.mark.parametrize(
    "depth, length, expected",
    [
        (1.0, 100.0, "shallow"),
        (4.999, 100.0, "shallow"),
        (5.0, 100.0, "shallow"),
        (5.001, 100.0, "intermediate"),
        (20.0, 100.0, "intermediate"),
        (49.999, 100.0, "intermediate"),
        (50.0, 100.0, "deep"),
        (100.0, 100.0, "deep"),
    ],
)
def test_wave_regime(depth, length, expected):
    assert wave_regime(depth, length) == expected


def test_vectorised_wave_regime():
    result = wave_regime([2.0, 20.0, 100.0], 100.0)

    np.testing.assert_array_equal(
        result,
        ["shallow", "intermediate", "deep"],
    )


def test_vectorised_frequency():
    np.testing.assert_allclose(
        wave_frequency([2.0, 4.0, 8.0]),
        [0.5, 0.25, 0.125],
    )


def test_vectorised_wave_amplitude():
    np.testing.assert_allclose(
        wave_amplitude([0.0, 2.0, 4.0]),
        [0.0, 1.0, 2.0],
    )


def test_broadcasting_wave_steepness():
    height = np.array([[1.0], [2.0], [3.0]])
    length = np.array([10.0, 20.0])

    result = wave_steepness(height, length)

    np.testing.assert_allclose(
        result,
        [
            [0.1, 0.05],
            [0.2, 0.1],
            [0.3, 0.15],
        ],
    )


def test_broadcasting_wave_regime():
    depth = np.array([[2.0], [20.0]])
    length = np.array([10.0, 100.0])

    np.testing.assert_array_equal(
        wave_regime(depth, length),
        [
            ["intermediate", "shallow"],
            ["deep", "intermediate"],
        ],
    )


@pytest.mark.parametrize(
    "function, arguments",
    [
        (wave_amplitude, (-1.0,)),
        (wave_height, (-1.0,)),
        (wave_frequency, (0.0,)),
        (wave_frequency, (-1.0,)),
        (wave_period, (0.0,)),
        (wave_period, (-1.0,)),
        (angular_frequency, (0.0,)),
        (angular_frequency, (-1.0,)),
        (wave_number, (0.0,)),
        (wave_number, (-1.0,)),
        (wavelength, (0.0,)),
        (wavelength, (-1.0,)),
        (wave_steepness, (-1.0, 80.0)),
        (wave_steepness, (1.0, 0.0)),
        (wave_steepness, (1.0, -80.0)),
        (dimensionless_amplitude, (-1.0, 0.1)),
        (dimensionless_amplitude, (1.0, 0.0)),
        (dimensionless_amplitude, (1.0, -0.1)),
        (relative_water_depth, (0.0, 80.0)),
        (relative_water_depth, (-1.0, 80.0)),
        (relative_water_depth, (20.0, 0.0)),
        (dimensionless_depth, (0.0, 0.1)),
        (dimensionless_depth, (-1.0, 0.1)),
        (dimensionless_depth, (20.0, 0.0)),
        (phase_velocity, (0.0, 8.0)),
        (phase_velocity, (-1.0, 8.0)),
        (phase_velocity, (80.0, 0.0)),
        (phase_velocity, (80.0, -1.0)),
        (wave_regime, (0.0, 80.0)),
        (wave_regime, (20.0, 0.0)),
    ],
)
def test_invalid_physical_inputs(function, arguments):
    with pytest.raises(ValueError):
        function(*arguments)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "function",
    [
        wave_amplitude,
        wave_height,
        wave_frequency,
        wave_period,
        angular_frequency,
        wave_number,
        wavelength,
    ],
)
def test_non_finite_inputs(function, value):
    with pytest.raises(ValueError):
        function(value)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "function",
    [
        wave_steepness,
        dimensionless_amplitude,
        relative_water_depth,
        dimensionless_depth,
        phase_velocity,
        wave_regime,
    ],
)
def test_non_finite_binary_inputs(function, value):
    with pytest.raises(ValueError):
        function(value, 1.0)

    with pytest.raises(ValueError):
        function(1.0, value)


def test_scalar_output_types():
    assert isinstance(wave_number(80.0), float)
    assert isinstance(wave_frequency(8.0), float)
    assert isinstance(wave_regime(20.0, 80.0), str)


def test_array_output_types():
    assert isinstance(wave_number([80.0]), np.ndarray)
    assert isinstance(wave_regime([20.0], 80.0), np.ndarray)


def test_incompatible_shapes():
    with pytest.raises(ValueError):
        wave_steepness([1.0, 2.0], [10.0, 20.0, 30.0])
