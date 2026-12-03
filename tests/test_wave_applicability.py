"""Scientific tests for wave applicability screening."""

import numpy as np
import pytest

from fluidmec.waves import (
    assess_wave_applicability,
    breaking_status,
    breaking_utilisation,
    combined_breaking_height,
    depth_breaking_utilisation,
    depth_limited_breaking_height,
    miche_breaking_height,
    miche_breaking_steepness,
    miche_breaking_utilisation,
    recommend_wave_theory,
    relative_wave_height,
    solve_wave_number,
    ursell_number,
)


@pytest.mark.parametrize("height", [0.0, 0.1, 0.5, 1.0, 2.0, 5.0])
@pytest.mark.parametrize("depth", [1.0, 5.0, 20.0, 100.0])
def test_relative_wave_height(height, depth):
    assert relative_wave_height(height, depth) == pytest.approx(height / depth)


@pytest.mark.parametrize("height", [0.0, 0.1, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("length", [10.0, 50.0, 100.0])
@pytest.mark.parametrize("depth", [2.0, 10.0, 50.0])
def test_ursell_formula(height, length, depth):
    expected = height * length**2 / depth**3

    assert ursell_number(height, length, depth) == pytest.approx(expected)


@pytest.mark.parametrize("height", [0.1, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("length", [20.0, 50.0, 100.0])
@pytest.mark.parametrize("depth", [2.0, 10.0, 50.0])
def test_ursell_equivalent_definition(height, length, depth):
    ka = np.pi * height / length
    kh = 2.0 * np.pi * depth / length

    expected = 8.0 * np.pi**2 * ka / kh**3

    assert ursell_number(height, length, depth) == pytest.approx(expected)


@pytest.mark.parametrize("length", [10.0, 50.0, 100.0, 200.0])
@pytest.mark.parametrize("depth", [1.0, 5.0, 20.0, 100.0])
@pytest.mark.parametrize("coefficient", [0.12, 0.142, 0.15])
def test_miche_steepness(length, depth, coefficient):
    expected = coefficient * np.tanh(2.0 * np.pi * depth / length)

    assert miche_breaking_steepness(length, depth, coefficient) == pytest.approx(
        expected
    )


@pytest.mark.parametrize("length", [10.0, 50.0, 100.0, 200.0])
@pytest.mark.parametrize("depth", [1.0, 5.0, 20.0, 100.0])
def test_miche_height(length, depth):
    expected = 0.142 * length * np.tanh(2.0 * np.pi * depth / length)

    assert miche_breaking_height(length, depth) == pytest.approx(expected)


@pytest.mark.parametrize("length", [1.0, 10.0, 100.0])
def test_miche_deep_water_limit(length):
    actual = miche_breaking_height(length, 1000.0 * length)

    assert actual == pytest.approx(0.142 * length, rel=1e-12)


@pytest.mark.parametrize("depth", [0.1, 1.0, 10.0, 100.0])
def test_miche_shallow_water_limit(depth):
    actual = miche_breaking_height(1e9 * depth, depth)

    expected = 2.0 * np.pi * 0.142 * depth

    assert actual == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("depth", [1.0, 2.0, 5.0, 20.0, 100.0])
@pytest.mark.parametrize("gamma", [0.5, 0.6, 0.78, 0.9, 1.0])
def test_depth_limit(depth, gamma):
    assert depth_limited_breaking_height(depth, gamma) == pytest.approx(gamma * depth)


@pytest.mark.parametrize("length", [10.0, 50.0, 100.0])
@pytest.mark.parametrize("depth", [1.0, 5.0, 20.0, 100.0])
def test_combined_limit(length, depth):
    expected = min(
        miche_breaking_height(length, depth),
        depth_limited_breaking_height(depth),
    )

    assert combined_breaking_height(length, depth) == pytest.approx(expected)


@pytest.mark.parametrize("height", [0.0, 0.1, 1.0, 5.0])
@pytest.mark.parametrize("depth", [2.0, 10.0, 50.0])
def test_miche_utilisation(height, depth):
    limit = miche_breaking_height(100.0, depth)

    assert miche_breaking_utilisation(height, 100.0, depth) == pytest.approx(
        height / limit
    )


@pytest.mark.parametrize("height", [0.0, 0.1, 1.0, 5.0])
@pytest.mark.parametrize("depth", [2.0, 10.0, 50.0])
def test_depth_utilisation(height, depth):
    expected = height / (0.78 * depth)

    assert depth_breaking_utilisation(height, depth) == pytest.approx(expected)


@pytest.mark.parametrize("height", [0.0, 0.1, 1.0, 5.0])
@pytest.mark.parametrize("depth", [2.0, 10.0, 50.0])
def test_combined_utilisation(height, depth):
    expected = max(
        miche_breaking_utilisation(height, 100.0, depth),
        depth_breaking_utilisation(height, depth),
    )

    assert breaking_utilisation(height, 100.0, depth) == pytest.approx(expected)


@pytest.mark.parametrize(
    "ratio,expected",
    [
        (0.0, "below_limit"),
        (0.5, "below_limit"),
        (0.799, "below_limit"),
        (0.8, "approaching_limit"),
        (0.95, "approaching_limit"),
        (1.0, "at_or_above_limit"),
        (1.2, "at_or_above_limit"),
    ],
)
def test_breaking_status_boundaries(ratio, expected):
    # Construct an exactly representable depth limit.
    depth = 8.0
    length = 1000.0
    gamma = 0.5

    limit = combined_breaking_height(length, depth, breaker_index=gamma)

    assert limit == 4.0

    actual = breaking_status(
        ratio * limit,
        length,
        depth,
        breaker_index=gamma,
    )

    assert actual == expected


@pytest.mark.parametrize(
    "height,length,depth,expected",
    [
        (0.0, 100.0, 20.0, "linear_airy_candidate"),
        (0.1, 100.0, 100.0, "linear_airy_candidate"),
        (0.01, 100.0, 20.0, "linear_airy_candidate"),
        (2.0, 100.0, 20.0, "stokes_candidate"),
        (
            0.1,
            100.0,
            2.0,
            "cnoidal_long_wave_candidate",
        ),
        (
            0.1,
            30.0,
            1.5,
            "cnoidal_long_wave_candidate",
        ),
        (
            0.01,
            30.0,
            1.5,
            "nonlinear_shallow_water_candidate",
        ),
        (
            10.0,
            100.0,
            100.0,
            "higher_order_numerical_candidate",
        ),
        (
            20.0,
            100.0,
            100.0,
            "breaking_wave_assessment",
        ),
        (
            1.0,
            100.0,
            1.0,
            "breaking_wave_assessment",
        ),
    ],
)
def test_theory_recommendation(height, length, depth, expected):
    assert recommend_wave_theory(height, length, depth) == expected


def test_custom_linear_thresholds():
    result = recommend_wave_theory(
        2.0,
        100.0,
        20.0,
        linear_ka_limit=0.1,
        linear_height_ratio_limit=0.2,
        linear_ursell_limit=3.0,
    )

    assert result == "linear_airy_candidate"


def test_custom_warning_threshold():
    result = breaking_status(
        0.6 * 4.0,
        1000.0,
        8.0,
        breaker_index=0.5,
        warning_ratio=0.5,
    )

    assert result == "approaching_limit"


@pytest.mark.parametrize("scale", [0.001, 0.1, 1.0, 10.0, 1000.0])
def test_dimensionless_scale_invariance(scale):
    height = 2.0
    length = 100.0
    depth = 20.0

    assert ursell_number(
        height * scale,
        length * scale,
        depth * scale,
    ) == pytest.approx(ursell_number(height, length, depth))

    assert breaking_utilisation(
        height * scale,
        length * scale,
        depth * scale,
    ) == pytest.approx(breaking_utilisation(height, length, depth))

    assert recommend_wave_theory(
        height * scale,
        length * scale,
        depth * scale,
    ) == recommend_wave_theory(height, length, depth)


@pytest.mark.parametrize("scale", [0.01, 0.1, 10.0, 100.0])
def test_breaking_height_scale_invariance(scale):
    original = combined_breaking_height(100.0, 20.0)

    scaled = combined_breaking_height(100.0 * scale, 20.0 * scale)

    assert scaled == pytest.approx(original * scale)


@pytest.mark.parametrize("period", [4.0, 8.0, 12.0])
@pytest.mark.parametrize("depth", [2.0, 20.0, 100.0])
@pytest.mark.parametrize("method", ["newton", "bisection"])
def test_assessment_consistency(period, depth, method):
    height = 0.1

    report = assess_wave_applicability(height, period, depth, method=method)

    k = solve_wave_number(period, depth, method=method)

    length = 2.0 * np.pi / k

    assert report["wave_number_rad_m"] == pytest.approx(k)

    assert report["wavelength_m"] == pytest.approx(length)

    assert report["wave_steepness"] == pytest.approx(height / length)

    assert report["dimensionless_amplitude"] == pytest.approx(k * height / 2.0)

    assert report["relative_depth"] == pytest.approx(depth / length)

    assert report["dimensionless_depth"] == pytest.approx(k * depth)

    assert report["ursell_number"] == pytest.approx(
        ursell_number(height, length, depth)
    )

    assert report["recommended_theory"] == recommend_wave_theory(height, length, depth)

    assert report["breaking_status"] == breaking_status(height, length, depth)


@pytest.mark.parametrize(
    "period,depth,expected",
    [
        (2.0, 100.0, "deep"),
        (8.0, 20.0, "intermediate"),
        (20.0, 1.0, "shallow"),
    ],
)
def test_report_depth_regime(period, depth, expected):
    report = assess_wave_applicability(0.01, period, depth)

    assert report["depth_regime"] == expected


def test_report_custom_gravity():
    report = assess_wave_applicability(0.1, 8.0, 20.0, gravity=3.71)

    assert report["gravity_m_s2"] == 3.71

    assert report["wave_number_rad_m"] == pytest.approx(
        solve_wave_number(8.0, 20.0, 3.71)
    )


def test_report_custom_breaking_parameters():
    report = assess_wave_applicability(
        0.5,
        8.0,
        20.0,
        coefficient=0.12,
        breaker_index=0.6,
        warning_ratio=0.7,
    )

    assert report["miche_coefficient"] == 0.12
    assert report["breaker_index"] == 0.6
    assert report["warning_ratio"] == 0.7

    assert report["depth_breaking_height_m"] == pytest.approx(12.0)


def test_vectorised_ursell_number():
    heights = np.array([0.0, 1.0, 2.0])[:, None]
    depths = np.array([5.0, 10.0, 20.0])[None, :]

    actual = ursell_number(heights, 100.0, depths)

    expected = heights * 100.0**2 / depths**3

    np.testing.assert_allclose(actual, expected)


def test_vectorised_miche_height():
    lengths = np.array([10.0, 100.0])[:, None]
    depths = np.array([1.0, 20.0, 100.0])[None, :]

    actual = miche_breaking_height(lengths, depths)

    expected = 0.142 * lengths * np.tanh(2.0 * np.pi * depths / lengths)

    np.testing.assert_allclose(actual, expected)


def test_vectorised_status():
    actual = breaking_status(
        np.array([0.0, 3.5, 5.0]),
        1000.0,
        8.0,
        breaker_index=0.5,
    )

    expected = [
        "below_limit",
        "approaching_limit",
        "at_or_above_limit",
    ]

    np.testing.assert_array_equal(actual, expected)


def test_vectorised_recommendation():
    heights = np.array([0.01, 2.0, 20.0])

    actual = recommend_wave_theory(heights, 100.0, 20.0)

    expected = [
        "linear_airy_candidate",
        "stokes_candidate",
        "breaking_wave_assessment",
    ]

    np.testing.assert_array_equal(actual, expected)


def test_vectorised_assessment():
    heights = np.array([0.1, 1.0])[:, None, None]
    periods = np.array([4.0, 8.0, 12.0])[None, :, None]
    depths = np.array([5.0, 20.0])[None, None, :]

    report = assess_wave_applicability(heights, periods, depths)

    assert report["wavelength_m"].shape == (2, 3, 2)

    assert report["recommended_theory"].shape == (2, 3, 2)

    assert np.all(np.isfinite(report["ursell_number"]))


def test_scalar_outputs():
    assert isinstance(
        ursell_number(1.0, 100.0, 20.0),
        float,
    )

    assert isinstance(
        breaking_status(1.0, 100.0, 20.0),
        str,
    )

    assert isinstance(
        recommend_wave_theory(1.0, 100.0, 20.0),
        str,
    )


@pytest.mark.parametrize("height", [-1.0, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "function",
    [
        ursell_number,
        miche_breaking_utilisation,
        breaking_utilisation,
        breaking_status,
        recommend_wave_theory,
    ],
)
def test_invalid_height(function, height):
    with pytest.raises(ValueError):
        function(height, 100.0, 20.0)


@pytest.mark.parametrize("length", [0.0, -1.0, np.nan, np.inf])
@pytest.mark.parametrize(
    "function",
    [
        miche_breaking_steepness,
        miche_breaking_height,
        combined_breaking_height,
    ],
)
def test_invalid_wavelength(function, length):
    with pytest.raises(ValueError):
        function(length, 20.0)


@pytest.mark.parametrize("depth", [0.0, -1.0, np.nan, np.inf])
def test_invalid_depth(depth):
    with pytest.raises(ValueError):
        ursell_number(1.0, 100.0, depth)

    with pytest.raises(ValueError):
        depth_limited_breaking_height(depth)

    with pytest.raises(ValueError):
        relative_wave_height(1.0, depth)


@pytest.mark.parametrize("coefficient", [0.0, -1.0, np.nan, np.inf])
def test_invalid_miche_coefficient(coefficient):
    with pytest.raises(ValueError):
        miche_breaking_height(100.0, 20.0, coefficient)


@pytest.mark.parametrize("gamma", [0.0, -1.0, np.nan, np.inf])
def test_invalid_breaker_index(gamma):
    with pytest.raises(ValueError):
        depth_limited_breaking_height(20.0, gamma)


@pytest.mark.parametrize("warning", [0.0, -1.0, 1.0, 1.1, np.nan, np.inf])
def test_invalid_warning_ratio(warning):
    with pytest.raises(ValueError):
        breaking_status(
            1.0,
            100.0,
            20.0,
            warning_ratio=warning,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"linear_ka_limit": 0.4},
        {"linear_ursell_limit": 30.0},
        {"cnoidal_depth_limit": 0.5},
        {"steep_ka_limit": -1.0},
        {"linear_height_ratio_limit": 0.0},
    ],
)
def test_invalid_theory_thresholds(kwargs):
    with pytest.raises(ValueError):
        recommend_wave_theory(1.0, 100.0, 20.0, **kwargs)


def test_non_scalar_configuration():
    with pytest.raises(ValueError):
        depth_limited_breaking_height(20.0, [0.7, 0.8])


@pytest.mark.parametrize("period", [0.0, -1.0, np.nan, np.inf])
def test_invalid_report_period(period):
    with pytest.raises(ValueError):
        assess_wave_applicability(1.0, period, 20.0)


def test_invalid_broadcasting():
    with pytest.raises(ValueError):
        ursell_number(np.ones(3), np.ones(4), 20.0)


def test_ursell_extreme_but_finite():
    # Direct powers would overflow.
    actual = ursell_number(1e150, 1e200, 1e180)

    assert actual == pytest.approx(1e10, rel=1e-10)


def test_ursell_overflow_rejected():
    with pytest.raises(ValueError):
        ursell_number(1e300, 1e300, 1e-100)


def test_zero_height_extreme_geometry():
    assert ursell_number(0.0, 1e300, 1e-300) == 0.0


def test_miche_extreme_shallow_water():
    actual = miche_breaking_height(1e300, 1e-100)

    expected = 0.142 * 2.0 * np.pi * 1e-100

    assert actual == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_miche_extreme_deep_water():
    actual = miche_breaking_height(1e-100, 1e300)

    assert actual == pytest.approx(0.142e-100, rel=1e-12, abs=0.0)


def test_relative_height_overflow():
    with pytest.raises(ValueError):
        relative_wave_height(1e300, 1e-100)


def test_depth_limit_overflow():
    with pytest.raises(ValueError):
        depth_limited_breaking_height(1e308, breaker_index=10.0)


def test_underflowed_breaking_limit():
    with pytest.raises(ValueError):
        breaking_utilisation(
            1.0,
            1e-300,
            1e-300,
            coefficient=1e-300,
        )


def test_assessment_zero_wave_height():
    report = assess_wave_applicability(0.0, 8.0, 20.0)

    assert report["ursell_number"] == 0.0
    assert report["breaking_utilisation"] == 0.0

    assert report["recommended_theory"] == "linear_airy_candidate"


def test_miche_monotonic_with_depth():
    depths = np.geomspace(0.01, 1000.0, 500)

    limits = miche_breaking_height(100.0, depths)

    assert np.all(np.diff(limits) >= -1e-12)


def test_breaking_limit_upper_bounds():
    depths = np.geomspace(0.01, 1000.0, 500)

    miche = miche_breaking_height(100.0, depths)

    combined = combined_breaking_height(100.0, depths)

    assert np.all(miche <= 14.2 + 1e-12)
    assert np.all(combined <= miche)
    assert np.all(combined <= 0.78 * depths)
