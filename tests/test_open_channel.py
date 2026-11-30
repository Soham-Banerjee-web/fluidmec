import numpy as np
import pytest

from fluidmec.core import (
    chezy_velocity,
    critical_depth,
    flow_regime,
    froude_number,
    hydraulic_depth,
    hydraulic_jump_energy_loss,
    hydraulic_radius,
    manning_discharge,
    manning_velocity,
    normal_depth,
    sequent_depth,
    specific_energy,
    specific_force,
    trapezoidal_area,
    trapezoidal_top_width,
    trapezoidal_wetted_perimeter,
)

# Channel geometry


def test_rectangular_area():
    assert trapezoidal_area(4, 2) == 8


def test_trapezoidal_area():
    assert trapezoidal_area(4, 2, 1) == 12


def test_triangular_area():
    assert trapezoidal_area(0, 2, 1) == 4


def test_rectangular_perimeter():
    assert trapezoidal_wetted_perimeter(4, 2) == 8


def test_trapezoidal_perimeter():
    assert trapezoidal_wetted_perimeter(4, 2, 1) == pytest.approx(4 + 4 * np.sqrt(2))


def test_triangular_perimeter():
    assert trapezoidal_wetted_perimeter(0, 2, 1) == pytest.approx(4 * np.sqrt(2))


def test_rectangular_top_width():
    assert trapezoidal_top_width(4, 2) == 4


def test_trapezoidal_top_width():
    assert trapezoidal_top_width(4, 2, 1) == 8


def test_triangular_top_width():
    assert trapezoidal_top_width(0, 2, 1) == 4


def test_dry_area():
    assert trapezoidal_area(4, 0, 1) == 0


def test_dry_wetted_perimeter():
    assert trapezoidal_wetted_perimeter(4, 0) == 0


def test_geometry_vectorization():
    np.testing.assert_allclose(
        trapezoidal_area(4, [1, 2, 3], 1),
        [5, 12, 21],
    )


def test_geometry_broadcasting():
    result = trapezoidal_area(
        [[2], [4]],
        [1, 2, 3],
        1,
    )

    assert result.shape == (2, 3)


@pytest.mark.parametrize(
    "geometry",
    [
        (-1, 2, 1),
        (4, -1, 1),
        (4, 2, -1),
        (0, 2, 0),
        (np.nan, 2, 1),
        (4, np.inf, 1),
    ],
)
@pytest.mark.parametrize(
    "function",
    [
        trapezoidal_area,
        trapezoidal_wetted_perimeter,
        trapezoidal_top_width,
    ],
)
def test_invalid_geometry(function, geometry):
    with pytest.raises(ValueError):
        function(*geometry)


# Hydraulic properties


def test_hydraulic_radius():
    assert hydraulic_radius(12, 8) == 1.5


def test_hydraulic_depth():
    assert hydraulic_depth(12, 6) == 2


def test_rectangular_hydraulic_depth():
    A = trapezoidal_area(5, 2)
    T = trapezoidal_top_width(5, 2)

    assert hydraulic_depth(A, T) == 2


def test_radius_array():
    np.testing.assert_allclose(
        hydraulic_radius([2, 4, 6], 2),
        [1, 2, 3],
    )


@pytest.mark.parametrize("denominator", [0, -1, np.nan, np.inf])
@pytest.mark.parametrize(
    "function",
    [hydraulic_radius, hydraulic_depth],
)
def test_invalid_hydraulic_denominator(function, denominator):
    with pytest.raises(ValueError):
        function(10, denominator)


# Manning equation


def test_manning_velocity():
    expected = 2 ** (2 / 3) * np.sqrt(0.001) / 0.025

    assert manning_velocity(2, 0.001, 0.025) == pytest.approx(expected)


def test_manning_discharge():
    expected = 12 * 2 ** (2 / 3) * np.sqrt(0.001) / 0.025

    assert manning_discharge(12, 2, 0.001, 0.025) == pytest.approx(expected)


def test_zero_slope():
    assert manning_velocity(2, 0, 0.025) == 0


def test_zero_radius():
    assert manning_velocity(0, 0.001, 0.025) == 0


def test_zero_area():
    assert manning_discharge(0, 1, 0.001, 0.025) == 0


def test_manning_roughness_scaling():
    u1 = manning_velocity(2, 0.001, 0.02)
    u2 = manning_velocity(2, 0.001, 0.04)

    assert u1 == pytest.approx(2 * u2)


def test_manning_slope_scaling():
    u1 = manning_velocity(2, 0.001, 0.025)
    u2 = manning_velocity(2, 0.004, 0.025)

    assert u2 == pytest.approx(2 * u1)


def test_manning_array():
    R = np.array([1, 2, 3])

    expected = R ** (2 / 3) * np.sqrt(0.001) / 0.025

    np.testing.assert_allclose(
        manning_velocity(R, 0.001, 0.025),
        expected,
    )


@pytest.mark.parametrize("roughness", [0, -1, np.nan, np.inf])
def test_invalid_manning_roughness(roughness):
    with pytest.raises(ValueError):
        manning_velocity(1, 0.001, roughness)


@pytest.mark.parametrize("slope", [-1, np.nan, np.inf])
def test_invalid_slope(slope):
    with pytest.raises(ValueError):
        manning_velocity(1, slope, 0.025)


# Chezy equation


def test_chezy_velocity():
    assert chezy_velocity(2, 0.001, 50) == pytest.approx(50 * np.sqrt(0.002))


def test_manning_chezy_consistency():
    R = 2
    S = 0.001
    n = 0.025

    C = R ** (1 / 6) / n

    assert chezy_velocity(R, S, C) == pytest.approx(manning_velocity(R, S, n))


def test_invalid_chezy_coefficient():
    with pytest.raises(ValueError):
        chezy_velocity(2, 0.001, 0)


# Specific energy


def test_specific_energy():
    assert specific_energy(2, 3) == pytest.approx(2 + 9 / 19.62)


def test_static_specific_energy():
    assert specific_energy(2, 0) == 2


def test_reverse_velocity_energy():
    assert specific_energy(2, -3) == specific_energy(2, 3)


def test_energy_correction():
    assert specific_energy(2, 3, alpha=1.2) == pytest.approx(2 + 1.2 * 9 / 19.62)


def test_invalid_energy_correction():
    with pytest.raises(ValueError):
        specific_energy(2, 3, alpha=0.9)


# Critical depth


def test_critical_depth():
    assert critical_depth(4) == pytest.approx((16 / 9.81) ** (1 / 3))


def test_zero_critical_depth():
    assert critical_depth(0) == 0


def test_reverse_discharge_critical_depth():
    assert critical_depth(-4) == critical_depth(4)


def test_critical_depth_array():
    q = np.array([1, 2, 4, 8])

    np.testing.assert_allclose(
        critical_depth(q),
        np.cbrt(q**2 / 9.81),
    )


@pytest.mark.parametrize("q", [0.1, 1, 5, 10, 100])
def test_critical_froude(q):
    yc = critical_depth(q)

    velocity = q / yc

    assert froude_number(velocity, yc) == pytest.approx(1)


@pytest.mark.parametrize("q", [1, 4, 10])
def test_minimum_specific_energy(q):
    yc = critical_depth(q)

    Ec = specific_energy(yc, q / yc)

    assert Ec == pytest.approx(1.5 * yc)

    for ratio in [0.5, 0.8, 1.2, 2]:
        y = ratio * yc

        assert specific_energy(y, q / y) > Ec


# Normal depth solver


@pytest.mark.parametrize(
    "b,m",
    [(4, 0), (4, 1), (0, 2), (2, 3)],
)
@pytest.mark.parametrize("expected_depth", [0.1, 0.5, 2, 5])
def test_normal_depth_round_trip(b, m, expected_depth):
    S = 0.001
    n = 0.025

    A = trapezoidal_area(b, expected_depth, m)

    P = trapezoidal_wetted_perimeter(b, expected_depth, m)

    R = hydraulic_radius(A, P)

    Q = manning_discharge(A, R, S, n)

    calculated = normal_depth(Q, b, S, n, m)

    assert calculated == pytest.approx(expected_depth, abs=1e-8)


def test_normal_depth_zero_discharge():
    assert normal_depth(0, 4, 0.001, 0.025) == 0


def test_normal_depth_discharge_residual():
    Q = 20
    b = 4
    m = 1
    S = 0.001
    n = 0.025

    y = normal_depth(Q, b, S, n, m)

    A = trapezoidal_area(b, y, m)
    P = trapezoidal_wetted_perimeter(b, y, m)

    R = hydraulic_radius(A, P)

    calculated = manning_discharge(A, R, S, n)

    assert calculated == pytest.approx(Q, rel=1e-7)


def test_normal_depth_increases_with_discharge():
    y1 = normal_depth(10, 4, 0.001, 0.025)
    y2 = normal_depth(20, 4, 0.001, 0.025)

    assert y2 > y1


def test_normal_depth_increases_with_roughness():
    y1 = normal_depth(10, 4, 0.001, 0.02)
    y2 = normal_depth(10, 4, 0.001, 0.04)

    assert y2 > y1


def test_normal_depth_decreases_with_slope():
    y1 = normal_depth(10, 4, 0.001, 0.025)
    y2 = normal_depth(10, 4, 0.004, 0.025)

    assert y2 < y1


def test_normal_depth_nonconvergence():
    with pytest.raises(RuntimeError):
        normal_depth(
            20,
            4,
            0.001,
            0.025,
            tolerance=1e-14,
            max_iterations=1,
        )


def test_normal_depth_scalar_validation():
    with pytest.raises(ValueError):
        normal_depth([10, 20], 4, 0.001, 0.025)


@pytest.mark.parametrize("iterations", [0, -1, 1.5, True])
def test_normal_depth_invalid_iterations(iterations):
    with pytest.raises(ValueError):
        normal_depth(
            20,
            4,
            0.001,
            0.025,
            max_iterations=iterations,
        )


@pytest.mark.parametrize("slope", [0, -1, np.nan, np.inf])
def test_normal_depth_invalid_slope(slope):
    with pytest.raises(ValueError):
        normal_depth(20, 4, slope, 0.025)


def test_normal_depth_invalid_geometry():
    with pytest.raises(ValueError):
        normal_depth(20, 0, 0.001, 0.025)


# Hydraulic jumps


def test_sequent_depth():
    expected = 0.5 * (np.sqrt(1 + 8 * 4**2) - 1) / 2

    assert sequent_depth(0.5, 4) == pytest.approx(expected)


def test_critical_jump_limit():
    assert sequent_depth(2, 1) == 2


def test_subcritical_jump_rejection():
    with pytest.raises(ValueError):
        sequent_depth(2, 0.5)


def test_sequent_depth_vectorization():
    fr = np.array([1, 2, 4, 6])

    expected = (np.sqrt(1 + 8 * fr**2) - 1) / 2

    np.testing.assert_allclose(
        sequent_depth(1, fr),
        expected,
    )


def test_hydraulic_jump_energy_loss():
    assert hydraulic_jump_energy_loss(1, 3) == pytest.approx(8 / 12)


def test_zero_jump_energy_loss():
    assert hydraulic_jump_energy_loss(2, 2) == 0


def test_reverse_jump_rejection():
    with pytest.raises(ValueError):
        hydraulic_jump_energy_loss(3, 1)


def test_specific_force():
    assert specific_force(2, 4) == pytest.approx(2 + 16 / (9.81 * 2))


@pytest.mark.parametrize("fr1", [1.1, 2, 3, 5, 8, 10])
@pytest.mark.parametrize("y1", [0.1, 0.5, 2])
def test_jump_physical_conservation(fr1, y1):
    U1 = fr1 * np.sqrt(9.81 * y1)

    q = U1 * y1

    y2 = sequent_depth(y1, fr1)

    U2 = q / y2

    Fr2 = froude_number(U2, y2)

    M1 = specific_force(y1, q)
    M2 = specific_force(y2, q)

    E1 = specific_energy(y1, U1)
    E2 = specific_energy(y2, U2)

    loss = hydraulic_jump_energy_loss(y1, y2)

    assert Fr2 < 1

    assert y2 > y1

    assert M1 == pytest.approx(M2)

    assert E1 - E2 == pytest.approx(loss, abs=1e-10)

    assert loss > 0


# Flow classification


def test_subcritical_flow():
    assert flow_regime(1, 2) == "subcritical"


def test_critical_flow():
    assert flow_regime(np.sqrt(9.81), 1) == "critical"


def test_supercritical_flow():
    assert flow_regime(10, 1) == "supercritical"


def test_reverse_flow_classification():
    assert flow_regime(-10, 1) == "supercritical"


def test_flow_regime_array():
    velocities = [1, np.sqrt(9.81), 10]

    expected = [
        "subcritical",
        "critical",
        "supercritical",
    ]

    np.testing.assert_array_equal(
        flow_regime(velocities, 1),
        expected,
    )


def test_flow_regime_invalid_tolerance():
    with pytest.raises(ValueError):
        flow_regime(1, 2, tolerance=1)


def test_flow_regime_zero_depth():
    with pytest.raises(ValueError):
        flow_regime(1, 0)
