"""Scientific verification of incipient sediment motion."""

import numpy as np
import pytest

from fluidmec import sediment
from fluidmec.sediment import (
    bed_shear_stress,
    critical_bed_shear_stress,
    critical_shear_velocity,
    critical_shields_parameter,
    excess_bed_shear_stress,
    excess_shields_parameter,
    incipient_motion_analysis,
    sediment_mobility_ratio,
    sediment_motion_status,
    shear_reynolds_number,
    shear_velocity,
    shields_parameter,
)

ARGS = (0.0005, 2650, 1000, 1e-6)


def test_bed_shear_stress():
    assert bed_shear_stress(0.02, 1000) == pytest.approx(0.4)


def test_shear_velocity():
    assert shear_velocity(0.4, 1000) == pytest.approx(0.02)


@pytest.mark.parametrize("velocity", [0, 0.01, 0.1, 1])
def test_stress_velocity_inverse(velocity):
    stress = bed_shear_stress(velocity, 1000)

    assert shear_velocity(stress, 1000) == pytest.approx(velocity)


def test_shields_reference():
    expected = 0.4 / (1650 * 9.81 * 0.0005)

    assert shields_parameter(0.4, 0.0005, 2650, 1000) == pytest.approx(expected)


@pytest.mark.parametrize("ds", [0.1, 1, 10, 100, 1000])
def test_critical_shields(ds):
    expected = 0.30 / (1 + 1.2 * ds) + 0.055 * (1 - np.exp(-0.02 * ds))

    assert critical_shields_parameter(ds) == pytest.approx(expected)


def test_small_particle_limit():
    assert critical_shields_parameter(1e-8) == pytest.approx(0.30, rel=1e-6)


def test_large_particle_limit():
    assert critical_shields_parameter(1e6) == pytest.approx(0.055, rel=1e-5)


def test_critical_stress_positive():
    assert critical_bed_shear_stress(*ARGS) > 0


def test_critical_stress_consistency():
    tau = critical_bed_shear_stress(*ARGS)

    theta = shields_parameter(tau, ARGS[0], ARGS[1], ARGS[2])

    ds = sediment.dimensionless_particle_diameter(*ARGS)

    assert theta == pytest.approx(critical_shields_parameter(ds))


def test_critical_velocity():
    tau = critical_bed_shear_stress(*ARGS)
    velocity = critical_shear_velocity(*ARGS)

    assert bed_shear_stress(velocity, 1000) == pytest.approx(tau)


def test_shear_reynolds():
    assert shear_reynolds_number(0.02, 0.0005, 1e-6) == pytest.approx(10)


@pytest.mark.parametrize(
    ("theta", "expected"),
    [(0, 0), (0.025, 0.5), (0.05, 1), (0.1, 2)],
)
def test_mobility_ratio(theta, expected):
    assert sediment_mobility_ratio(theta, 0.05) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("theta", "expected"),
    [(0.02, 0), (0.05, 0), (0.08, 0.03)],
)
def test_excess_shields(theta, expected):
    assert excess_shields_parameter(theta, 0.05) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("stress", "expected"),
    [(0.1, 0), (0.3, 0), (0.5, 0.2)],
)
def test_excess_stress(stress, expected):
    assert excess_bed_shear_stress(stress, 0.3) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("theta", "status"),
    [(0.02, "stable"), (0.05, "threshold"), (0.1, "mobile")],
)
def test_motion_status(theta, status):
    assert sediment_motion_status(theta, 0.05) == status


def test_vector_motion_status():
    result = sediment_motion_status([0.01, 0.05, 0.1], 0.05)

    np.testing.assert_array_equal(
        result,
        ["stable", "threshold", "mobile"],
    )


@pytest.mark.parametrize("factor", [0, 0.5, 1, 2])
def test_integrated_analysis(factor):
    tau = critical_bed_shear_stress(*ARGS)

    result = incipient_motion_analysis(factor * tau, *ARGS)

    assert result["mobility_ratio"] == pytest.approx(factor)

    assert result["critical_bed_shear_stress"] == pytest.approx(tau)


def test_integrated_threshold():
    tau = critical_bed_shear_stress(*ARGS)

    result = incipient_motion_analysis(tau, *ARGS)

    assert result["motion_status"] == "threshold"


def test_vectorised_analysis():
    diameters = np.array([0.0001, 0.0005, 0.001])

    result = incipient_motion_analysis(0.4, diameters, 2650, 1000, 1e-6)

    assert result["mobility_ratio"].shape == (3,)


def test_broadcasting():
    diameters = np.array([0.0001, 0.0005, 0.001])
    densities = np.array([[2000], [2650]])

    result = shields_parameter(0.4, diameters, densities, 1000)

    assert result.shape == (2, 3)


def test_scalar_output():
    assert isinstance(critical_shields_parameter(10), float)


@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
def test_invalid_bed_stress(value):
    with pytest.raises(ValueError):
        shear_velocity(value, 1000)


@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
def test_invalid_shear_velocity(value):
    with pytest.raises(ValueError):
        bed_shear_stress(value, 1000)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_dimensionless_diameter(value):
    with pytest.raises(ValueError):
        critical_shields_parameter(value)


@pytest.mark.parametrize("density", [900, 1000])
def test_invalid_density_difference(density):
    with pytest.raises(ValueError):
        shields_parameter(0.4, 0.001, density, 1000)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_critical_shields(value):
    with pytest.raises(ValueError):
        sediment_mobility_ratio(0.1, value)


@pytest.mark.parametrize("value", [-1, 1, np.nan, [0.1]])
def test_invalid_motion_tolerance(value):
    with pytest.raises(ValueError):
        sediment_motion_status(0.1, 0.05, tolerance=value)


def test_public_api():
    assert len(sediment.__all__) == 34

    assert len(set(sediment.__all__)) == 34

    assert all(hasattr(sediment, name) for name in sediment.__all__)
