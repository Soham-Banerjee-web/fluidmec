"""Scientific verification of analytical Rouse profiles."""

import numpy as np
import pytest

from fluidmec import sediment
from fluidmec.sediment import (
    multiclass_rouse_concentration,
    rouse_concentration,
    rouse_concentration_gradient,
    rouse_concentration_ratio,
    rouse_depth_averaged_concentration,
    rouse_elevation_grid,
    rouse_mass_concentration,
    rouse_mass_inventory,
    rouse_reference_concentration,
    rouse_sediment_inventory,
    rouse_suspended_discharge,
    rouse_transport_velocity,
    sediment_diffusive_flux,
    sediment_settling_flux,
    turbulent_sediment_diffusivity,
)

H = 5.0
A = 0.25
CA = 0.001
P = 1.0


def exact_inventory():
    """Independent analytical integral for P = 1."""
    return CA * A / (H - A) * (H * np.log(H / A) - (H - A))


@pytest.mark.parametrize("p", [0, 0.1, 0.5, 1, 2.5, 10])
def test_reference_boundary(p):
    assert rouse_concentration(A, H, A, CA, p) == pytest.approx(CA)


@pytest.mark.parametrize("p", [0.1, 0.5, 1, 2.5, 10])
def test_surface_boundary(p):
    assert rouse_concentration(H, H, A, CA, p) == 0


def test_zero_rouse_limit():
    z = np.linspace(A, H, 101)

    np.testing.assert_allclose(
        rouse_concentration(z, H, A, CA, 0),
        CA,
    )


def test_mid_depth_ratio():
    assert rouse_concentration_ratio(H / 2, H, A, P) == pytest.approx(1 / 19)


def test_mid_depth_concentration():
    assert rouse_concentration(H / 2, H, A, CA, P) == pytest.approx(CA / 19)


def test_zero_reference_concentration():
    z = np.linspace(A, H, 101)

    assert np.all(rouse_concentration(z, H, A, 0, P) == 0)


def test_mass_concentration():
    assert rouse_mass_concentration(A, H, A, CA, P, 2650) == pytest.approx(2.65)


def test_reference_concentration_inverse():
    z = 1.5

    cv = rouse_concentration(z, H, A, CA, P)

    recovered = rouse_reference_concentration(z, H, A, cv, P)

    assert recovered == pytest.approx(CA)


def test_reference_inverse_at_surface_zero_rouse():
    assert rouse_reference_concentration(H, H, A, CA, 0) == pytest.approx(CA)


def test_unidentifiable_reference():
    with pytest.raises(ValueError):
        rouse_reference_concentration(H, H, A, 0, P)


def test_impossible_reference_concentration():
    with pytest.raises(ValueError):
        rouse_reference_concentration(H / 2, H, A, 0.5, P)


@pytest.mark.parametrize("p", [0.1, 0.5, 1, 2.5, 10])
def test_monotonic_profile(p):
    z = np.linspace(A, H, 501)

    cv = rouse_concentration(z, H, A, CA, p)

    assert np.all(np.diff(cv) <= 0)
    assert np.all(cv >= 0)
    assert np.all(cv <= CA)


def test_larger_rouse_reduces_concentration():
    z = 1.5

    cv1 = rouse_concentration(z, H, A, CA, 0.5)
    cv2 = rouse_concentration(z, H, A, CA, 2.5)

    assert cv2 < cv1


def test_vectorised_rouse_numbers():
    z = np.linspace(A, H, 101)

    p = np.array([[0.5], [1], [2.5]])

    cv = rouse_concentration(z, H, A, CA, p)

    assert cv.shape == (3, 101)

    np.testing.assert_allclose(cv[:, 0], CA)


def test_analytical_gradient():
    z = H / 2

    expected = -P * (CA / 19) * (1 / z + 1 / (H - z))

    assert rouse_concentration_gradient(z, H, A, CA, P) == pytest.approx(expected)


def test_gradient_finite_difference():
    z = np.linspace(0.5, 4.5, 101)
    dz = 1e-5

    upper = rouse_concentration(z + dz, H, A, CA, P)

    lower = rouse_concentration(z - dz, H, A, CA, P)

    numerical = (upper - lower) / (2 * dz)

    analytical = rouse_concentration_gradient(z, H, A, CA, P)

    np.testing.assert_allclose(
        numerical,
        analytical,
        rtol=1e-7,
        atol=1e-12,
    )


def test_zero_rouse_gradient():
    assert rouse_concentration_gradient(2, H, A, CA, 0) == 0


def test_equilibrium_vertical_flux():
    z = np.linspace(A, H - 0.01, 501)

    cv = rouse_concentration(z, H, A, CA, P)

    gradient = rouse_concentration_gradient(z, H, A, CA, P)

    epsilon = turbulent_sediment_diffusivity(z, H, 0.05)

    settling = sediment_settling_flux(cv, 0.02)

    diffusion = sediment_diffusive_flux(gradient, epsilon)

    np.testing.assert_allclose(
        settling + diffusion,
        0,
        atol=1e-14,
    )


@pytest.mark.parametrize("spacing", ["linear", "geometric"])
def test_elevation_grid(spacing):
    z = rouse_elevation_grid(H, A, 501, spacing)

    assert z.size == 501
    assert z[0] == A
    assert z[-1] == H
    assert np.all(np.diff(z) > 0)


def test_geometric_grid_refines_near_bed():
    z = rouse_elevation_grid(H, A, 101, "geometric")

    assert z[1] - z[0] < z[-1] - z[-2]


def test_analytical_inventory():
    result = rouse_sediment_inventory(H, A, CA, P, 10001)

    assert result == pytest.approx(exact_inventory(), rel=1e-6)


def test_geometric_inventory():
    result = rouse_sediment_inventory(H, A, CA, P, 1001, "geometric")

    assert result == pytest.approx(exact_inventory(), rel=1e-5)


def test_uniform_inventory():
    assert rouse_sediment_inventory(H, A, CA, 0) == pytest.approx(CA * (H - A))


def test_mass_inventory():
    result = rouse_mass_inventory(H, A, CA, P, 2650, 10001)

    assert result == pytest.approx(2650 * exact_inventory(), rel=1e-6)


def test_depth_averaged_concentration():
    result = rouse_depth_averaged_concentration(H, A, CA, P, 10001)

    assert result == pytest.approx(
        exact_inventory() / (H - A),
        rel=1e-6,
    )


def test_uniform_velocity_discharge():
    z = rouse_elevation_grid(H, A, 10001)

    result = rouse_suspended_discharge(z, 1.2, H, A, CA, P)

    assert result == pytest.approx(1.2 * exact_inventory(), rel=1e-6)


def test_linear_velocity_discharge():
    z = rouse_elevation_grid(H, A, 1001)

    # For P=1 and u=0.4*z, the integrand is linear.
    expected = 0.4 * CA * A * (H - A) / 2

    result = rouse_suspended_discharge(z, 0.4 * z, H, A, CA, P)

    assert result == pytest.approx(expected)


def test_reverse_current():
    z = rouse_elevation_grid(H, A, 1001)

    forward = rouse_suspended_discharge(z, 1.2, H, A, CA, P)

    reverse = rouse_suspended_discharge(z, -1.2, H, A, CA, P)

    assert reverse == pytest.approx(-forward)


def test_transport_velocity():
    z = rouse_elevation_grid(H, A, 501)

    result = rouse_transport_velocity(z, 1.2, H, A, CA, P)

    assert result == pytest.approx(1.2)


def test_weighted_velocity_bounds():
    z = rouse_elevation_grid(H, A, 501)
    u = 0.4 * z

    result = rouse_transport_velocity(z, u, H, A, CA, P)

    assert np.min(u) <= result <= np.max(u)


def test_zero_inventory_velocity():
    with pytest.raises(ValueError):
        rouse_transport_velocity([A, H], 1.2, H, A, 0, P)


def test_integration_convergence():
    errors = []

    for n in [101, 201, 401, 801]:
        numerical = rouse_sediment_inventory(H, A, CA, P, n)

        errors.append(abs(numerical - exact_inventory()))

    assert np.all(np.diff(errors) < 0)

    assert errors[-2] / errors[-1] == pytest.approx(4, rel=0.01)


def test_multiclass_reference_conservation():
    result = multiclass_rouse_concentration(
        A,
        H,
        A,
        [0.001, 0.002, 0.003],
        [0.5, 1, 2.5],
    )

    assert result == pytest.approx(0.006)


def test_multiclass_superposition():
    z = np.linspace(A, H, 101)

    ca = [0.001, 0.002, 0.003]
    p = [0.5, 1, 2.5]

    expected = sum(rouse_concentration(z, H, A, c, r) for c, r in zip(ca, p))

    actual = multiclass_rouse_concentration(z, H, A, ca, p)

    np.testing.assert_allclose(actual, expected)


def test_multiclass_single_class_limit():
    z = np.linspace(A, H, 101)

    actual = multiclass_rouse_concentration(z, H, A, [CA], [P])

    expected = rouse_concentration(z, H, A, CA, P)

    np.testing.assert_allclose(actual, expected)


def test_multiclass_surface_zero_rouse():
    result = multiclass_rouse_concentration(
        H,
        H,
        A,
        [0.001, 0.002],
        [0, 1],
    )

    assert result == pytest.approx(0.001)


def test_large_rouse_number_stability():
    z = np.linspace(A, H, 101)

    cv = rouse_concentration(z, H, A, CA, 1000)

    assert np.all(np.isfinite(cv))
    assert cv[0] == pytest.approx(CA)
    assert cv[-1] == 0


def test_near_surface_stability():
    z = np.nextafter(H, A)

    cv = rouse_concentration(z, H, A, CA, P)

    assert np.isfinite(cv)
    assert cv >= 0


@pytest.mark.parametrize("z", [0, -1, 0.1, 5.01, np.nan, np.inf])
def test_invalid_elevation(z):
    with pytest.raises(ValueError):
        rouse_concentration(z, H, A, CA, P)


@pytest.mark.parametrize("h", [0, -1, np.nan, np.inf])
def test_invalid_depth(h):
    with pytest.raises(ValueError):
        rouse_concentration(A, h, A, CA, P)


@pytest.mark.parametrize("a", [0, -1, H, H + 1, np.nan])
def test_invalid_reference_elevation(a):
    with pytest.raises(ValueError):
        rouse_concentration(1, H, a, CA, P)


@pytest.mark.parametrize("p", [-1, np.nan, np.inf])
def test_invalid_rouse_number(p):
    with pytest.raises(ValueError):
        rouse_concentration(1, H, A, CA, p)


@pytest.mark.parametrize("ca", [-1, 1.01, np.nan, np.inf])
def test_invalid_reference_concentration(ca):
    with pytest.raises(ValueError):
        rouse_concentration(1, H, A, ca, P)


def test_surface_gradient_rejected():
    with pytest.raises(ValueError):
        rouse_concentration_gradient(H, H, A, CA, P)


@pytest.mark.parametrize("n", [0, 1, -1, 2.5, True])
def test_invalid_grid_resolution(n):
    with pytest.raises(ValueError):
        rouse_elevation_grid(H, A, n)


def test_invalid_grid_spacing():
    with pytest.raises(ValueError):
        rouse_elevation_grid(H, A, 101, "unknown")


def test_grid_requires_scalar_depth():
    with pytest.raises(ValueError):
        rouse_elevation_grid([H, H], A)


def test_grid_precision_limit():
    with pytest.raises(ValueError):
        rouse_elevation_grid(H, np.nextafter(H, 0), 101)


@pytest.mark.parametrize(
    "ca, p",
    [
        ([], []),
        ([0.001], [1, 2]),
        (0.001, 1),
        ([[0.001]], [[1]]),
        ([0.6, 0.6], [1, 2]),
    ],
)
def test_invalid_multiclass_inputs(ca, p):
    with pytest.raises(ValueError):
        multiclass_rouse_concentration(1, H, A, ca, p)


def test_scalar_output():
    assert isinstance(
        rouse_concentration(1, H, A, CA, P),
        float,
    )


def test_public_api():
    assert len(sediment.__all__) == 82
    assert len(set(sediment.__all__)) == 82

    assert all(hasattr(sediment, name) for name in sediment.__all__)
