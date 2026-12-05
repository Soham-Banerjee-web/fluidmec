"""Scientific verification of sediment morphodynamics."""

import numpy as np
import pytest

from fluidmec import sediment
from fluidmec.sediment import (
    bed_sediment_inventory,
    bed_solid_fraction,
    bed_thickness_from_inventory,
    bedload_flux_divergence,
    dry_bed_density,
    exner_bed_change_rate,
    exner_euler_step,
    morphodynamic_cfl,
    morphodynamic_time_step,
    morphodynamic_wave_speed,
    solve_exner_1d,
    upwind_bedload_flux,
)


@pytest.mark.parametrize(
    "porosity,expected",
    [(0, 1), (0.4, 0.6), (0.8, 0.2)],
)
def test_solid_fraction(porosity, expected):
    assert bed_solid_fraction(porosity) == pytest.approx(expected)


def test_vector_porosity():
    np.testing.assert_allclose(
        bed_solid_fraction([0, 0.4, 0.8]),
        [1, 0.6, 0.2],
    )


def test_dry_density():
    assert dry_bed_density(2650, 0.4) == pytest.approx(1590)


def test_inventory():
    assert bed_sediment_inventory(0.5, 2650, 0.4) == pytest.approx(795)


def test_inventory_roundtrip():
    thickness = np.array([0, 0.1, 0.5, 2])

    mass = bed_sediment_inventory(thickness, 2650, 0.4)

    np.testing.assert_allclose(
        bed_thickness_from_inventory(mass, 2650, 0.4),
        thickness,
    )


def test_uniform_flux_divergence():
    np.testing.assert_allclose(
        bedload_flux_divergence([0.1, 0.1, 0.1], 2),
        [0, 0],
    )


def test_nonuniform_grid():
    np.testing.assert_allclose(
        bedload_flux_divergence([0, 2, 8], [2, 3]),
        [1, 2],
    )


def test_signed_flux():
    np.testing.assert_allclose(
        bedload_flux_divergence([-1, 0, 1], 2),
        [0.5, 0.5],
    )


def test_transport_divergence_erosion():
    rate = exner_bed_change_rate(
        [0.0001, 0.0002],
        10,
        0.4,
    )

    np.testing.assert_allclose(
        rate,
        [-1e-5 / 0.6],
    )


def test_transport_convergence_deposition():
    rate = exner_bed_change_rate(
        [0.0002, 0.0001],
        10,
        0.4,
    )

    np.testing.assert_allclose(
        rate,
        [1e-5 / 0.6],
    )


def test_pure_erosion():
    rate = exner_bed_change_rate(
        [0, 0, 0],
        1,
        0.4,
        erosion=0.001,
    )

    np.testing.assert_allclose(
        rate,
        [-0.001 / 1590] * 2,
    )


def test_pure_deposition():
    rate = exner_bed_change_rate(
        [0, 0, 0],
        1,
        0.4,
        deposition=0.001,
    )

    np.testing.assert_allclose(
        rate,
        [0.001 / 1590] * 2,
    )


def test_cellwise_sources_and_porosity():
    rate = exner_bed_change_rate(
        [0, 0, 0],
        [1, 2],
        [0.2, 0.4],
        erosion=[0.001, 0],
        deposition=[0, 0.002],
    )

    np.testing.assert_allclose(
        rate,
        [
            -0.001 / (2650 * 0.8),
            0.002 / (2650 * 0.6),
        ],
    )


def test_balanced_exchange():
    np.testing.assert_allclose(
        exner_bed_change_rate(
            [0, 0, 0],
            1,
            0.4,
            erosion=0.001,
            deposition=0.001,
        ),
        [0, 0],
    )


def test_euler_step():
    updated = exner_euler_step(
        [0, 0],
        [0, 0.0001, 0],
        1,
        0.4,
        60,
    )

    np.testing.assert_allclose(
        updated,
        [-0.01, 0.01],
    )


def test_nonuniform_conservation():
    bed = np.array([0.1, 0.2, 0.3])

    dx = np.array([1, 2, 3])

    updated = exner_euler_step(
        bed,
        [0, 0.001, -0.002, 0],
        dx,
        0.4,
        10,
    )

    assert np.sum((updated - bed) * dx * 0.6) == pytest.approx(0, abs=1e-14)


def test_wave_speed():
    assert morphodynamic_wave_speed(0.012, 0.4) == pytest.approx(0.02)


def test_negative_wave_speed():
    assert morphodynamic_wave_speed(-0.012, 0.4) == pytest.approx(-0.02)


def test_cfl():
    assert morphodynamic_cfl(0.02, 25, 1) == pytest.approx(0.5)


def test_negative_speed_cfl():
    assert morphodynamic_cfl(-0.02, 25, 1) == pytest.approx(0.5)


def test_time_step():
    assert morphodynamic_time_step(0.02, 1) == pytest.approx(40)


def test_nonuniform_time_step():
    assert morphodynamic_time_step(0.02, [1, 2, 0.5]) == pytest.approx(20)


def test_zero_speed_time_step():
    assert np.isinf(morphodynamic_time_step(0, 1))


@pytest.mark.parametrize(
    "k,expected",
    [
        (2, [6, 2, 4, 6]),
        (-2, [-2, -4, -6, -2]),
    ],
)
def test_periodic_upwind(k, expected):
    np.testing.assert_allclose(
        upwind_bedload_flux([1, 2, 3], k),
        expected,
    )


@pytest.mark.parametrize(
    "k,expected",
    [
        (2, [8, 2, 4, 6]),
        (-2, [-2, -4, -6, -10]),
    ],
)
def test_open_upwind(k, expected):
    np.testing.assert_allclose(
        upwind_bedload_flux(
            [1, 2, 3],
            k,
            boundary="open",
            left_boundary=4,
            right_boundary=5,
        ),
        expected,
    )


def test_closed_boundary():
    np.testing.assert_allclose(
        upwind_bedload_flux(
            [1, 2, 3],
            2,
            boundary="closed",
        ),
        [0, 2, 4, 0],
    )


def test_reference_elevation():
    np.testing.assert_allclose(
        upwind_bedload_flux(
            [10, 10, 10],
            2,
            reference_elevation=10,
        ),
        np.zeros(4),
    )


def test_constant_bed():
    result = solve_exner_1d(
        np.full(20, 0.5),
        1,
        0.4,
        0.012,
        100,
        10,
    )

    np.testing.assert_allclose(
        result["bed_elevation"],
        0.5,
    )


@pytest.mark.parametrize("k", [0.012, -0.012])
def test_periodic_conservation(k):
    x = np.linspace(0, 2 * np.pi, 100, endpoint=False)

    result = solve_exner_1d(
        np.sin(x),
        1,
        0.4,
        k,
        1000,
        100,
    )

    assert np.max(np.abs(result["mass_residual"])) < 1e-8


def test_closed_conservation():
    result = solve_exner_1d(
        [0.1, 0.2, 0.3],
        [1, 2, 3],
        0.4,
        0.012,
        100,
        10,
        boundary="closed",
    )

    np.testing.assert_allclose(
        result["solid_volume_change"],
        0,
        atol=1e-12,
    )


def test_open_boundary_budget():
    result = solve_exner_1d(
        np.zeros(20),
        1,
        0.4,
        0.012,
        100,
        10,
        boundary="open",
        left_boundary=0.2,
    )

    assert result["boundary_volume"][-1] > 0

    np.testing.assert_allclose(
        result["solid_volume_change"],
        result["boundary_volume"],
        atol=1e-12,
    )


def test_source_budget():
    result = solve_exner_1d(
        np.zeros(10),
        2,
        0.4,
        0,
        1000,
        10,
        erosion=0.001,
    )

    np.testing.assert_allclose(
        result["bed_elevation"][-1],
        -1 / 1590,
    )

    assert result["source_volume"][-1] == (pytest.approx(-20 / 2650))


@pytest.mark.parametrize("k,shift", [(0.6, 1), (-0.6, -1)])
def test_cfl_one_exact_translation(k, shift):
    bed = np.array([0, 1, 2, 3, 4], dtype=float)

    result = solve_exner_1d(
        bed,
        1,
        0.4,
        k,
        1,
        1,
    )

    np.testing.assert_allclose(
        result["bed_elevation"][-1],
        np.roll(bed, shift),
    )


def test_first_order_convergence():
    errors = []

    for n in [50, 100, 200, 400]:
        length = 100.0
        dx = length / n

        x = (np.arange(n) + 0.5) * dx

        initial = np.sin(2 * np.pi * x / length)

        result = solve_exner_1d(
            initial,
            dx,
            0.4,
            0.012,
            1000,
            n,
        )

        exact = np.sin(2 * np.pi * (x - 20) / length)

        errors.append(np.mean(np.abs(result["bed_elevation"][-1] - exact)))

    order = np.log2(errors[-2] / errors[-1])

    assert 0.9 < order < 1.1


@pytest.mark.parametrize("porosity", [-0.1, 1, 1.1, np.nan, np.inf])
def test_invalid_porosity(porosity):
    with pytest.raises(ValueError):
        bed_solid_fraction(porosity)


@pytest.mark.parametrize(
    "function,args",
    [
        (dry_bed_density, (0, 0.4)),
        (bed_sediment_inventory, (-1, 2650, 0.4)),
        (bed_thickness_from_inventory, (-1, 2650, 0.4)),
        (bedload_flux_divergence, ([0], 1)),
        (bedload_flux_divergence, ([[0, 1]], 1)),
        (bedload_flux_divergence, ([0, np.nan], 1)),
        (bedload_flux_divergence, ([0, 1], 0)),
        (bedload_flux_divergence, ([0, 1], [1, 2])),
        (exner_bed_change_rate, ([0, 1], 1, [0.4, 0.5])),
        (exner_bed_change_rate, ([0, 1], 1, 0.4, 0)),
        (exner_bed_change_rate, ([0, 1], 1, 0.4, [2650])),
        (exner_bed_change_rate, ([0, 1], 1, 0.4, 2650, -1)),
        (exner_euler_step, ([0], [0, 1], 1, 0.4, 1)),
        (exner_euler_step, ([0, 0], [0, 1], 1, 0.4, 1)),
        (exner_euler_step, ([0, 0], [0, 0, 0], 1, 0.4, 0)),
        (morphodynamic_wave_speed, (np.nan, 0.4)),
        (morphodynamic_cfl, (1, -1, 1)),
        (morphodynamic_cfl, (1, 1, 0)),
        (morphodynamic_time_step, (1, 1, 0)),
        (morphodynamic_time_step, (1, 1, 1.1)),
        (upwind_bedload_flux, ([0, 1], [1, 2])),
    ],
)
def test_invalid_inputs(function, args):
    with pytest.raises(ValueError):
        function(*args)


def test_invalid_boundary():
    with pytest.raises(ValueError):
        upwind_bedload_flux([0, 1], 1, boundary="invalid")


@pytest.mark.parametrize("n_steps", [0, -1, 1.5, True])
def test_invalid_step_count(n_steps):
    with pytest.raises(ValueError):
        solve_exner_1d(
            [0, 1],
            1,
            0.4,
            0.01,
            10,
            n_steps,
        )


def test_unstable_cfl():
    with pytest.raises(ValueError, match="CFL"):
        solve_exner_1d(
            [0, 1],
            1,
            0.4,
            0.6,
            2,
            1,
        )


def test_public_api():
    assert len(sediment.__all__) == 94

    assert len(set(sediment.__all__)) == 94

    assert all(hasattr(sediment, name) for name in sediment.__all__)
