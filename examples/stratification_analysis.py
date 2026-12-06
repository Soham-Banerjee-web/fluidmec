"""Scientific analysis of Boussinesq density stratification."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import fluidmec.buoyancy as b


def main():
    output = Path("outputs/lesson47")
    output.mkdir(parents=True, exist_ok=True)

    gravity = 9.81
    rho0 = 1000.0

    z = np.linspace(-10, 0, 501)

    stable = b.linear_density_profile(z, rho0, -0.5)
    neutral = b.linear_density_profile(z, rho0, 0)
    unstable = b.linear_density_profile(z, rho0, 0.5)

    gradient = b.density_gradient(z, stable)

    buoyancy_gradient = b.buoyancy_gradient(
        gradient, rho0
    )

    pressure = b.stratified_hydrostatic_pressure(
        z, stable
    )

    pressure_constant = (
        b.stratified_hydrostatic_pressure(z, neutral)
    )

    expected_pressure = -gravity * (
        rho0 * z - 0.25 * z**2
    )

    np.testing.assert_allclose(
        pressure, expected_pressure, atol=1e-8
    )

    fig, axes = plt.subplots(
        3, 2,
        figsize=(15, 16),
        constrained_layout=True,
    )

    fig.suptitle(
        "Fluidmec | Boussinesq Flow and Stratification",
        fontsize=21,
        fontweight="bold",
    )

    # Panel A: linear temperature-salinity equation of state.
    temperature, salinity = np.meshgrid(
        np.linspace(5, 30, 201),
        np.linspace(30, 40, 201),
    )

    density = b.linear_equation_of_state(
        temperature,
        salinity,
        15,
        35,
        1025,
        0.0002,
        0.00076,
    )

    ax = axes[0, 0]

    contour = ax.contourf(
        temperature,
        salinity,
        density,
        levels=30,
        cmap="viridis",
    )

    lines = ax.contour(
        temperature,
        salinity,
        density,
        levels=8,
        colors="white",
        linewidths=0.6,
    )

    ax.clabel(lines, fmt="%.1f", fontsize=8)

    fig.colorbar(
        contour, ax=ax,
        label="Density (kg/m³)",
    )

    ax.set(
        title="A. Linear temperature-salinity density",
        xlabel="Temperature (°C)",
        ylabel="Salinity (g/kg)",
    )

    # Panel B: stable, neutral and unstable density.
    ax = axes[0, 1]

    for values, label, color in [
        (stable, "Stable", "#245A92"),
        (neutral, "Neutral", "#808080"),
        (unstable, "Unstable", "#C36B43"),
    ]:
        ax.plot(
            values, z,
            label=label,
            color=color,
            linewidth=2.5,
        )

    ax.set(
        title="B. Vertical density stratification",
        xlabel="Density (kg/m³)",
        ylabel="Elevation (m)",
    )

    ax.legend()

    # Panel C: buoyancy gradient.
    ax = axes[1, 0]

    for values, label in [
        (stable, "Stable"),
        (neutral, "Neutral"),
        (unstable, "Unstable"),
    ]:
        db_dz = b.buoyancy_gradient(
            b.density_gradient(z, values),
            rho0,
        )

        ax.plot(
            db_dz, z,
            label=label,
            linewidth=2.5,
        )

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set(
        title="C. Vertical buoyancy gradient",
        xlabel="Buoyancy gradient (s⁻²)",
        ylabel="Elevation (m)",
    )

    ax.legend()

    # Panel D: integrated hydrostatic pressure.
    ax = axes[1, 1]

    ax.plot(
        pressure / 1000,
        z,
        label="Stratified fluid",
        linewidth=2.5,
    )

    ax.plot(
        pressure_constant / 1000,
        z,
        "--",
        label="Constant density",
    )

    ax.set(
        title="D. Hydrostatic pressure",
        xlabel="Gauge pressure (kPa)",
        ylabel="Elevation (m)",
    )

    ax.legend()

    inset = ax.inset_axes([0.45, 0.12, 0.5, 0.4])

    inset.plot(
        pressure - pressure_constant,
        z,
        color="#C36B43",
    )

    inset.set_title("Pressure difference", fontsize=9)
    inset.set_xlabel("Pa", fontsize=8)
    inset.tick_params(labelsize=8)
    inset.grid(alpha=0.2)

    # Panel E: Boussinesq density screening.
    ax = axes[2, 0]

    rho_values = np.linspace(850, 1150, 501)

    parameter = b.boussinesq_parameter(
        rho_values, rho0
    )

    ax.plot(
        rho_values,
        parameter,
        linewidth=2.5,
        color="#245A92",
    )

    ax.axhspan(
        0, 0.05,
        alpha=0.15,
        color="#269D94",
        label="Within illustrative tolerance",
    )

    ax.axhline(
        0.05,
        linestyle="--",
        color="#D08732",
        label="5% screening threshold",
    )

    ax.set(
        title="E. Boussinesq density-variation screening",
        xlabel="Local density (kg/m³)",
        ylabel="Absolute relative density anomaly",
    )

    ax.legend(fontsize=9)

    # Panel F: second-order quadrature convergence.
    ax = axes[2, 1]

    counts = [21, 41, 81, 161, 321]

    spacing = []
    errors = []

    for count in counts:
        grid = np.linspace(-10, 0, count)
        profile = 1000 + 0.1 * grid**2

        computed = b.stratified_hydrostatic_pressure(
            grid, profile
        )

        exact = -gravity * (
            1000 * grid + 0.1 * grid**3 / 3
        )

        error = float(
            np.max(np.abs(computed - exact))
        )

        spacing.append(float(grid[1] - grid[0]))
        errors.append(error)

    spacing = np.asarray(spacing)
    errors = np.asarray(errors)

    orders = (
        np.log(errors[:-1] / errors[1:])
        / np.log(spacing[:-1] / spacing[1:])
    )

    assert np.all(np.diff(errors) < 0)

    np.testing.assert_allclose(
        orders, 2, atol=1e-5
    )

    ax.loglog(
        spacing,
        errors,
        "o-",
        linewidth=2,
        label="Numerical error",
    )

    ax.loglog(
        spacing,
        errors[0] * (spacing / spacing[0])**2,
        "--",
        label="Second-order reference",
    )

    ax.set(
        title="F. Hydrostatic quadrature convergence",
        xlabel="Grid spacing (m)",
        ylabel="Maximum absolute error (Pa)",
    )

    ax.legend()

    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)

    for extension in ["png", "pdf", "svg"]:
        fig.savefig(
            output / f"stratification_dashboard.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)

    np.savetxt(
        output / "vertical_profiles.csv",
        np.column_stack([
            z,
            stable,
            neutral,
            unstable,
            gradient,
            buoyancy_gradient,
            pressure,
            pressure_constant,
        ]),
        delimiter=",",
        header=(
            "elevation_m,"
            "stable_density_kg_m3,"
            "neutral_density_kg_m3,"
            "unstable_density_kg_m3,"
            "density_gradient_kg_m4,"
            "buoyancy_gradient_s2,"
            "stratified_pressure_pa,"
            "constant_density_pressure_pa"
        ),
        comments="",
    )

    np.savetxt(
        output / "temperature_salinity_density.csv",
        np.column_stack([
            temperature.ravel(),
            salinity.ravel(),
            density.ravel(),
        ]),
        delimiter=",",
        header="temperature_c,salinity_g_kg,density_kg_m3",
        comments="",
    )

    np.savetxt(
        output / "pressure_convergence.csv",
        np.column_stack([
            counts,
            spacing,
            errors,
            np.concatenate([[np.nan], orders]),
        ]),
        delimiter=",",
        header="grid_points,spacing_m,error_pa,order",
        comments="",
    )

    report = {
        "bottom_density_kg_m3": float(stable[0]),
        "bottom_pressure_pa": float(pressure[0]),
        "constant_density_pressure_pa": float(
            pressure_constant[0]
        ),
        "pressure_difference_pa": float(
            pressure[0] - pressure_constant[0]
        ),
        "maximum_linear_profile_error_pa": float(
            np.max(np.abs(pressure - expected_pressure))
        ),
        "convergence_orders": orders.tolist(),
        "final_convergence_order": float(orders[-1]),
        "analytical_verification": "passed",
    }

    (output / "scientific_verification.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    for count, dx, error in zip(counts, spacing, errors):
        print(
            f"N={count:4d} | dz={dx:.6f} m "
            f"| Error={error:.8e} Pa"
        )

    print(f"Final convergence order: {orders[-1]:.8f}")
    print("PASS: Linear hydrostatic pressure")
    print("PASS: Second-order quadrature convergence")
    print("PASS: Scientific visualization")
    print(f"Outputs: {output.resolve()}")


if __name__ == "__main__":
    main()
