"""Hydrodynamic coefficient and flow regime visualisation."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from fluidmec.hydrodynamics import (
    added_mass_per_unit_length,
    cylinder_flow_parameters,
    drag_inertia_ratio,
    equal_force_kc,
    hydrodynamic_force_regime,
    morison_applicability,
)
from fluidmec.waves import solve_wavelength


def main() -> None:
    """Generate an engineering hydrodynamic dashboard."""
    plt.switch_backend("Agg")

    output = Path("outputs/lesson27")
    output.mkdir(parents=True, exist_ok=True)

    rho = 1025.0
    nu = 1.05e-6
    period = 8.0

    velocity = np.linspace(0.1, 5.0, 300)
    diameters = [0.5, 1.0, 2.0, 4.0]

    colors = [
        "#91B9D8",
        "#5299C7",
        "#2378B5",
        "#164B7A",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(21, 12))

    # 1. Reynolds number.
    for diameter, color in zip(diameters, colors):
        re, _, _ = cylinder_flow_parameters(velocity, diameter, period, nu)

        axes[0, 0].plot(
            velocity,
            re,
            color=color,
            label=f"D = {diameter} m",
        )

    axes[0, 0].set_title("Reynolds number")
    axes[0, 0].set_xlabel("Peak velocity [m/s]")
    axes[0, 0].set_ylabel("Reynolds number [-]")
    axes[0, 0].legend()

    # 2. Keulegan-Carpenter number.
    for diameter, color in zip(diameters, colors):
        _, kc, _ = cylinder_flow_parameters(velocity, diameter, period, nu)

        axes[0, 1].plot(
            velocity,
            kc,
            color=color,
            label=f"D = {diameter} m",
        )

    axes[0, 1].set_title("Keulegan-Carpenter number")
    axes[0, 1].set_xlabel("Peak velocity [m/s]")
    axes[0, 1].set_ylabel("KC number [-]")
    axes[0, 1].legend()

    # 3. Drag-to-inertia peak ratio.
    kc_values = np.linspace(0.0, 80.0, 400)

    for cd, color in zip([0.5, 1.0, 1.5], colors[1:]):
        ratio = drag_inertia_ratio(
            kc_values,
            drag_coefficient=cd,
            inertia_coefficient=2.0,
        )

        axes[0, 2].plot(
            kc_values,
            ratio,
            color=color,
            label=f"Cd = {cd}, Cm = 2",
        )

    axes[0, 2].axhline(
        1.0,
        color="#C05C38",
        linestyle="--",
        label="Equal component peaks",
    )

    axes[0, 2].set_title("Drag-to-inertia peak ratio")
    axes[0, 2].set_xlabel("KC number [-]")
    axes[0, 2].set_ylabel("Peak drag / peak inertia [-]")
    axes[0, 2].legend()

    # 4. Added mass.
    diameter_values = np.linspace(0.1, 8.0, 300)

    for ca, color in zip([0.5, 1.0, 1.5], colors[1:]):
        mass = added_mass_per_unit_length(
            diameter_values,
            added_mass_coefficient=ca,
            density=rho,
        )

        axes[1, 0].plot(
            diameter_values,
            mass / 1000.0,
            color=color,
            label=f"Ca = {ca}",
        )

    axes[1, 0].set_title("Added fluid mass")
    axes[1, 0].set_xlabel("Cylinder diameter [m]")
    axes[1, 0].set_ylabel("Added mass [tonnes/m]")
    axes[1, 0].legend()

    # 5. Diffraction applicability.
    wavelength = np.linspace(1.0, 150.0, 300)
    diameter = np.linspace(0.1, 30.0, 300)

    length_grid, diameter_grid = np.meshgrid(wavelength, diameter)

    screening = morison_applicability(diameter_grid, length_grid)

    regions = (screening == "diffraction_review_required").astype(int)

    axes[1, 1].contourf(
        length_grid,
        diameter_grid,
        regions,
        levels=[-0.5, 0.5, 1.5],
        cmap=ListedColormap(["#A6D4C5", "#E8B19B"]),
        alpha=0.8,
    )

    axes[1, 1].plot(
        wavelength,
        0.2 * wavelength,
        color="black",
        linestyle="--",
        label="D/L = 0.2",
    )

    axes[1, 1].text(105, 7, "Slender member", ha="center")

    axes[1, 1].text(40, 23, "Diffraction review", ha="center")

    axes[1, 1].set_title("Morison applicability screening")
    axes[1, 1].set_xlabel("Wavelength [m]")
    axes[1, 1].set_ylabel("Cylinder diameter [m]")
    axes[1, 1].set_ylim(0.0, 30.0)
    axes[1, 1].legend()

    # 6. Re-KC regime map.
    kc_log = np.logspace(-1, 3, 400)

    for beta in [1e3, 1e4, 1e5, 1e6, 1e7]:
        axes[1, 2].loglog(
            kc_log,
            beta * kc_log,
            label=f"Beta = {beta:.0e}",
        )

    re, kc, beta = cylinder_flow_parameters(2.0, 4.0, period, nu)

    axes[1, 2].scatter(
        kc,
        re,
        color="#C05C38",
        edgecolor="black",
        s=90,
        zorder=5,
        label="Reference cylinder",
    )

    axes[1, 2].set_title("Oscillatory flow regime map")
    axes[1, 2].set_xlabel("KC number [-]")
    axes[1, 2].set_ylabel("Reynolds number [-]")
    axes[1, 2].legend(fontsize=8)

    for ax in axes.flat:
        ax.grid(True, alpha=0.2)

    fig.suptitle(
        "FLUIDMEC | Hydrodynamic Coefficients and Flow Regimes",
        fontsize=21,
        fontweight="bold",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))

    fig.savefig(
        output / "hydrodynamic_dashboard.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        output / "hydrodynamic_dashboard.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        output / "hydrodynamic_dashboard.svg",
        bbox_inches="tight",
    )

    plt.close(fig)

    wavelength = solve_wavelength(period, 40.0)
    ratio = drag_inertia_ratio(kc)

    print("\nFLUIDMEC HYDRODYNAMIC ANALYSIS")
    print("-" * 50)
    print(f"Reynolds number: {re:.6e}")
    print(f"KC number: {kc:.6f}")
    print(f"Frequency parameter: {beta:.6e}")
    print(f"Drag/inertia peak ratio: {ratio:.6f}")
    print(f"Equal-force KC: {equal_force_kc():.6f}")
    print(f"Force regime: {hydrodynamic_force_regime(kc)}")
    print(f"Wavelength: {wavelength:.3f} m")

    print(
        "Applicability:",
        morison_applicability(4.0, wavelength),
    )

    print(
        "Added mass:",
        f"{added_mass_per_unit_length(4.0):.3f} kg/m",
    )

    print(f"Plots saved to: {output.resolve()}")


if __name__ == "__main__":
    main()
