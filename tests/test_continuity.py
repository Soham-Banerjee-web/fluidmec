import numpy as np
import pytest

from fluidpy.core import (
    volumetric_flow_rate,
    mass_flow_rate,
    circular_area,
    rectangular_area,
    annular_area,
    hydraulic_diameter,
    flow_velocity,
    continuity_velocity,
    compressible_continuity_velocity,
    mass_conservation_residual,
    venturi_flow_rate,
    bernoulli_pressure,
    bernoulli_residual,
)


# Volumetric flow rate


def test_volumetric_flow_rate():
    assert volumetric_flow_rate(2, 0.5) == pytest.approx(1)


def test_zero_velocity():
    assert volumetric_flow_rate(0, 1) == 0


def test_zero_flow_area():
    assert volumetric_flow_rate(5, 0) == 0


def test_signed_discharge():
    assert volumetric_flow_rate(-2, 1) == -2


def test_volumetric_flow_array():
    np.testing.assert_allclose(
        volumetric_flow_rate([1, 2, 3], 2),
        [2, 4, 6],
    )


def test_discharge_broadcasting():
    velocity = np.array([[1], [2]])
    area = np.array([1, 2, 3])

    result = volumetric_flow_rate(velocity, area)

    assert result.shape == (2, 3)

    np.testing.assert_allclose(
        result,
        [[1, 2, 3], [2, 4, 6]],
    )


# Mass flow rate


def test_mass_flow_rate():
    assert mass_flow_rate(2, 0.5, 1000) == pytest.approx(1000)


def test_zero_mass_flow():
    assert mass_flow_rate(0, 1) == 0


def test_negative_mass_flow():
    assert mass_flow_rate(-2, 0.5, 1000) == pytest.approx(-1000)


def test_mass_flow_array():
    np.testing.assert_allclose(
        mass_flow_rate([1, 2], 1, 1000),
        [1000, 2000],
    )


def test_mass_flow_density_scaling():
    assert mass_flow_rate(2, 1, 2000) == pytest.approx(2 * mass_flow_rate(2, 1, 1000))


# Circular geometry


def test_circular_area():
    assert circular_area(2) == pytest.approx(np.pi)


def test_circular_area_scaling():
    assert circular_area(2) == pytest.approx(4 * circular_area(1))


def test_circular_area_array():
    np.testing.assert_allclose(
        circular_area([1, 2, 3]),
        np.pi * np.array([1, 4, 9]) / 4,
    )


# Rectangular geometry


def test_rectangular_area():
    assert rectangular_area(2, 3) == 6


def test_dry_channel():
    assert rectangular_area(2, 0) == 0


def test_rectangular_area_array():
    np.testing.assert_allclose(
        rectangular_area(2, [1, 2, 3]),
        [2, 4, 6],
    )


# Annular geometry


def test_annular_area():
    assert annular_area(2, 1) == pytest.approx(3 * np.pi / 4)


def test_solid_circular_limit():
    assert annular_area(2, 0) == pytest.approx(circular_area(2))


def test_equal_annular_diameters():
    with pytest.raises(ValueError):
        annular_area(2, 2)


def test_invalid_annular_geometry():
    with pytest.raises(ValueError):
        annular_area(1, 2)


def test_annular_area_array():
    np.testing.assert_allclose(
        annular_area([2, 3], 1),
        np.pi * np.array([3, 8]) / 4,
    )


# Hydraulic diameter


def test_circular_hydraulic_diameter():
    diameter = 0.4

    assert hydraulic_diameter(
        circular_area(diameter),
        np.pi * diameter,
    ) == pytest.approx(diameter)


def test_rectangular_hydraulic_diameter():
    assert hydraulic_diameter(6, 10) == pytest.approx(2.4)


def test_open_channel_hydraulic_diameter():
    assert hydraulic_diameter(6, 8) == pytest.approx(3)


def test_zero_hydraulic_area():
    assert hydraulic_diameter(0, 2) == 0


def test_annular_hydraulic_diameter():
    outer = 2
    inner = 1

    perimeter = np.pi * (outer + inner)

    assert hydraulic_diameter(
        annular_area(outer, inner),
        perimeter,
    ) == pytest.approx(outer - inner)


# Flow velocity


def test_flow_velocity():
    assert flow_velocity(2, 0.5) == 4


def test_zero_flow_velocity():
    assert flow_velocity(0, 1) == 0


def test_reverse_flow_velocity():
    assert flow_velocity(-2, 0.5) == -4


def test_flow_velocity_array():
    np.testing.assert_allclose(
        flow_velocity([1, 2, 3], 0.5),
        [2, 4, 6],
    )


# Incompressible continuity


def test_continuity_velocity():
    assert continuity_velocity(2, 4, 1) == 8


def test_constant_area():
    assert continuity_velocity(5, 2, 2) == 5


def test_pipe_expansion():
    assert continuity_velocity(4, 1, 2) == 2


def test_reverse_continuity_flow():
    assert continuity_velocity(-2, 4, 1) == -8


def test_continuity_array():
    np.testing.assert_allclose(
        continuity_velocity(2, 4, [1, 2, 4]),
        [8, 4, 2],
    )


# Variable-density continuity


def test_compressible_continuity():
    assert compressible_continuity_velocity(10, 0.5, 0.5, 1.2, 0.6) == pytest.approx(20)


def test_constant_density_limit():
    assert compressible_continuity_velocity(2, 4, 1, 1000, 1000) == pytest.approx(
        continuity_velocity(2, 4, 1)
    )


def test_compressible_mass_conservation():
    u2 = compressible_continuity_velocity(5, 2, 1, 1.2, 0.8)

    m1 = mass_flow_rate(5, 2, 1.2)
    m2 = mass_flow_rate(u2, 1, 0.8)

    assert m1 == pytest.approx(m2)


def test_compressible_density_array():
    np.testing.assert_allclose(
        compressible_continuity_velocity(10, 1, 1, 1.2, [1.2, 0.6]),
        [10, 20],
    )


# Mass conservation residual


def test_zero_mass_residual():
    assert mass_conservation_residual(10, 10) == 0


def test_positive_mass_residual():
    assert mass_conservation_residual(15, 10) == 5


def test_negative_mass_residual():
    assert mass_conservation_residual(10, 15) == -5


def test_multiple_boundaries():
    assert mass_conservation_residual([10, 15], [12, 13]) == 0


def test_mass_accumulation():
    assert (
        mass_conservation_residual(
            [10, 15],
            [12, 8],
            accumulation=5,
        )
        == 0
    )


def test_mass_depletion():
    assert mass_conservation_residual(10, 15, accumulation=-5) == 0


def test_batched_mass_residual():
    incoming = [[10, 20], [15, 5]]
    outgoing = [[15, 15], [10, 8]]

    np.testing.assert_allclose(
        mass_conservation_residual(incoming, outgoing, axis=1),
        [0, 2],
    )


# Venturi flow solver


def test_venturi_flow_rate():
    a1 = circular_area(0.4)
    a2 = circular_area(0.2)

    result = venturi_flow_rate(
        150000,
        120000,
        a1,
        a2,
        density=1000,
    )

    assert result == pytest.approx(2 * a1)


def test_zero_venturi_pressure_drop():
    assert venturi_flow_rate(100000, 100000, 4, 1) == 0


def test_venturi_discharge_coefficient():
    ideal = venturi_flow_rate(150000, 120000, 4, 1)

    actual = venturi_flow_rate(
        150000,
        120000,
        4,
        1,
        discharge_coefficient=0.98,
    )

    assert actual == pytest.approx(0.98 * ideal)


def test_venturi_pressure_scaling():
    q1 = venturi_flow_rate(10000, 0, 4, 1)

    q2 = venturi_flow_rate(40000, 0, 4, 1)

    assert q2 == pytest.approx(2 * q1)


def test_venturi_equal_areas():
    with pytest.raises(ValueError):
        venturi_flow_rate(150000, 120000, 1, 1)


def test_venturi_expansion_rejected():
    with pytest.raises(ValueError):
        venturi_flow_rate(150000, 120000, 1, 2)


def test_venturi_negative_pressure_drop():
    with pytest.raises(ValueError):
        venturi_flow_rate(100000, 120000, 4, 1)


def test_venturi_elevation():
    q1 = venturi_flow_rate(
        150000,
        120000,
        4,
        1,
        density=1000,
        elevation_1=2,
    )

    q2 = venturi_flow_rate(
        169620,
        120000,
        4,
        1,
        density=1000,
    )

    assert q1 == pytest.approx(q2)


def test_venturi_pressure_reference():
    q1 = venturi_flow_rate(150000, 120000, 4, 1)

    q2 = venturi_flow_rate(251325, 221325, 4, 1)

    assert q1 == pytest.approx(q2)


def test_venturi_array():
    q = venturi_flow_rate(
        [10000, 40000],
        0,
        4,
        1,
    )

    assert q[1] == pytest.approx(2 * q[0])


def test_venturi_roundoff_cancellation():
    result = venturi_flow_rate(
        pressure_1=0,
        pressure_2=0.5000000000000001,
        area_1=2,
        area_2=1,
        density=1,
        gravity=1,
        elevation_1=0.5,
    )

    assert result == 0


# Input validation


@pytest.mark.parametrize("diameter", [0, -1, np.nan, np.inf])
def test_invalid_diameter(diameter):
    with pytest.raises(ValueError):
        circular_area(diameter)


@pytest.mark.parametrize("area", [-1, np.nan, np.inf])
def test_invalid_flow_area(area):
    with pytest.raises(ValueError):
        volumetric_flow_rate(2, area)


@pytest.mark.parametrize("area", [0, -1, np.nan, np.inf])
def test_invalid_velocity_area(area):
    with pytest.raises(ValueError):
        flow_velocity(2, area)


@pytest.mark.parametrize("density", [0, -1, np.nan, np.inf])
def test_invalid_density(density):
    with pytest.raises(ValueError):
        mass_flow_rate(2, 1, density)


@pytest.mark.parametrize("perimeter", [0, -1, np.nan, np.inf])
def test_invalid_perimeter(perimeter):
    with pytest.raises(ValueError):
        hydraulic_diameter(1, perimeter)


@pytest.mark.parametrize("coefficient", [0, -1, 1.1, np.nan, np.inf])
def test_invalid_discharge_coefficient(coefficient):
    with pytest.raises(ValueError):
        venturi_flow_rate(
            150000,
            120000,
            4,
            1,
            discharge_coefficient=coefficient,
        )


@pytest.mark.parametrize("rate", [-1, np.nan, np.inf])
def test_invalid_incoming_mass(rate):
    with pytest.raises(ValueError):
        mass_conservation_residual(rate, 1)


@pytest.mark.parametrize("rate", [-1, np.nan, np.inf])
def test_invalid_outgoing_mass(rate):
    with pytest.raises(ValueError):
        mass_conservation_residual(1, rate)


@pytest.mark.parametrize("velocity", [np.nan, np.inf, -np.inf])
def test_invalid_velocity(velocity):
    with pytest.raises(ValueError):
        volumetric_flow_rate(velocity, 1)


# Coupled governing equations


def test_coupled_mass_energy_conservation():
    rho = 1000
    a1 = circular_area(0.4)
    a2 = circular_area(0.2)

    u1 = 2
    p1 = 150000

    u2 = continuity_velocity(u1, a1, a2)

    p2 = bernoulli_pressure(p1, u1, u2, density=rho)

    m1 = mass_flow_rate(u1, a1, rho)
    m2 = mass_flow_rate(u2, a2, rho)

    assert mass_conservation_residual(m1, m2) == pytest.approx(0, abs=1e-10)

    assert bernoulli_residual(p1, u1, p2, u2, density=rho) == pytest.approx(
        0, abs=1e-12
    )


def test_venturi_inverse_solution():
    a1 = circular_area(0.4)
    a2 = circular_area(0.2)

    u1 = np.linspace(0, 5, 101)

    u2 = continuity_velocity(u1, a1, a2)

    p2 = bernoulli_pressure(
        200000,
        u1,
        u2,
        density=1000,
    )

    recovered_q = venturi_flow_rate(
        200000,
        p2,
        a1,
        a2,
        density=1000,
    )

    expected_q = volumetric_flow_rate(u1, a1)

    np.testing.assert_allclose(
        recovered_q,
        expected_q,
        atol=1e-10,
        rtol=1e-10,
    )


def test_vectorized_mass_conservation():
    a1 = 4
    a2 = np.linspace(0.5, 4, 100)

    u1 = 2
    u2 = continuity_velocity(u1, a1, a2)

    m1 = mass_flow_rate(u1, a1, 1000)
    m2 = mass_flow_rate(u2, a2, 1000)

    np.testing.assert_allclose(
        m1 - m2,
        0,
        atol=1e-10,
    )
