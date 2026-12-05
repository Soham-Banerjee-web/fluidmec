"""Scientific verification of bedload transport models."""

import numpy as np
import pytest

from fluidmec import sediment
from fluidmec.sediment import (
    bedload_mass_rate,
    bedload_transport_analysis,
    bedload_transport_parameter,
    bulk_sediment_volume,
    cumulative_bedload_mass,
    cumulative_bedload_volume,
    dimensionless_bedload_rate,
    meyer_peter_muller_transport,
    total_bedload_discharge,
    total_bedload_mass_discharge,
    volumetric_bedload_rate,
    wong_parker_transport,
)

ARGS = (0.002, 2650, 1000)


@pytest.mark.parametrize("theta", [0, 0.01, 0.047])
def test_mpm_below_threshold(theta):
    assert meyer_peter_muller_transport(theta) == 0


@pytest.mark.parametrize("theta", [0, 0.02, 0.0495])
def test_wong_parker_below_threshold(theta):
    assert wong_parker_transport(theta) == 0


@pytest.mark.parametrize("theta", [0.05, 0.1, 0.2, 0.5])
def test_mpm_reference(theta):
    expected = 8 * max(theta - 0.047, 0) ** 1.5

    assert meyer_peter_muller_transport(theta) == pytest.approx(expected)


@pytest.mark.parametrize("theta", [0.05, 0.1, 0.2, 0.5])
def test_wong_parker_reference(theta):
    expected = 3.97 * max(theta - 0.0495, 0) ** 1.5

    assert wong_parker_transport(theta) == pytest.approx(expected)


def test_generalised_transport():
    result = bedload_transport_parameter(
        0.2,
        critical_shields=0.1,
        coefficient=5,
        exponent=2,
    )

    assert result == pytest.approx(0.05)


def test_custom_mpm_threshold():
    assert meyer_peter_muller_transport(0.06, critical_shields=0.07) == 0


def test_dimensional_transport():
    expected = 0.1 * np.sqrt(1.65 * 9.81 * 0.002**3)

    assert volumetric_bedload_rate(0.1, *ARGS) == pytest.approx(expected)


@pytest.mark.parametrize("phi", [0, 0.01, 0.1, 1, 10])
def test_dimensional_round_trip(phi):
    qb = volumetric_bedload_rate(phi, *ARGS)

    assert dimensionless_bedload_rate(qb, *ARGS) == pytest.approx(phi)


def test_diameter_scaling():
    q1 = volumetric_bedload_rate(0.1, 0.001, 2650, 1000)

    q2 = volumetric_bedload_rate(0.1, 0.004, 2650, 1000)

    assert q2 / q1 == pytest.approx(8)


def test_mass_rate():
    assert bedload_mass_rate(0.001, 2650) == pytest.approx(2.65)


def test_volumetric_discharge():
    assert total_bedload_discharge(0.001, 10) == pytest.approx(0.01)


def test_mass_discharge():
    assert total_bedload_mass_discharge(0.001, 10, 2650) == pytest.approx(26.5)


def test_cumulative_volume():
    assert cumulative_bedload_volume(0.01, 3600) == pytest.approx(36)


def test_cumulative_mass():
    assert cumulative_bedload_mass(26.5, 3600) == pytest.approx(95400)


@pytest.mark.parametrize("porosity", [0, 0.2, 0.4, 0.6])
def test_bulk_volume(porosity):
    assert bulk_sediment_volume(10, porosity) == pytest.approx(10 / (1 - porosity))


def test_zero_duration():
    assert cumulative_bedload_volume(1, 0) == 0
    assert cumulative_bedload_mass(1, 0) == 0


@pytest.mark.parametrize("model", ["mpm", "wong_parker"])
def test_integrated_analysis(model):
    result = bedload_transport_analysis(
        3,
        *ARGS,
        channel_width=10,
        duration=3600,
        model=model,
    )

    assert result["transport_parameter"] > 0

    assert result["mass_discharge"] == pytest.approx(
        2650 * result["volumetric_discharge"]
    )

    assert result["cumulative_mass"] == pytest.approx(result["mass_discharge"] * 3600)

    assert result["equivalent_bulk_volume"] == pytest.approx(
        result["cumulative_solid_volume"] / 0.6
    )


def test_zero_stress():
    result = bedload_transport_analysis(0, *ARGS, channel_width=10)

    assert result["transport_parameter"] == 0
    assert result["mass_discharge"] == 0


def test_vectorised_transport():
    theta = np.linspace(0, 1, 100)

    result = meyer_peter_muller_transport(theta)

    assert result.shape == (100,)
    assert np.all(np.diff(result) >= 0)


def test_broadcasting():
    phi = np.array([[0.1], [0.2]])
    diameters = np.array([0.001, 0.002, 0.003])

    result = volumetric_bedload_rate(phi, diameters, 2650, 1000)

    assert result.shape == (2, 3)


def test_vectorised_analysis():
    result = bedload_transport_analysis(
        np.array([0, 1, 3, 5]),
        *ARGS,
        channel_width=10,
    )

    assert result["mass_discharge"].shape == (4,)


def test_scalar_output():
    assert isinstance(
        meyer_peter_muller_transport(0.1),
        float,
    )


@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
def test_invalid_shields(value):
    with pytest.raises(ValueError):
        meyer_peter_muller_transport(value)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_coefficient(value):
    with pytest.raises(ValueError):
        bedload_transport_parameter(0.1, coefficient=value)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_exponent(value):
    with pytest.raises(ValueError):
        bedload_transport_parameter(0.1, exponent=value)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_diameter(value):
    with pytest.raises(ValueError):
        volumetric_bedload_rate(0.1, value, 2650, 1000)


@pytest.mark.parametrize("density", [900, 1000])
def test_invalid_density(density):
    with pytest.raises(ValueError):
        volumetric_bedload_rate(0.1, 0.002, density, 1000)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_width(value):
    with pytest.raises(ValueError):
        total_bedload_discharge(0.1, value)


@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
def test_invalid_duration(value):
    with pytest.raises(ValueError):
        cumulative_bedload_volume(0.1, value)


@pytest.mark.parametrize("value", [-1, 1, 1.1, np.nan, np.inf])
def test_invalid_porosity(value):
    with pytest.raises(ValueError):
        bulk_sediment_volume(10, value)


def test_invalid_model():
    with pytest.raises(ValueError):
        bedload_transport_analysis(
            3,
            *ARGS,
            channel_width=10,
            model="unknown",
        )


def test_public_api():
    assert len(sediment.__all__) == 94
    assert len(set(sediment.__all__)) == 94

    assert all(hasattr(sediment, name) for name in sediment.__all__)
