"""Scientific visualisation of incipient sediment motion."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fluidmec.sediment import (
    critical_bed_shear_stress,
    critical_shields_parameter,
    sediment_mobility_ratio,
)

rho_p = 2650.0
rho = 1000.0
nu = 1e-6

ds = np.logspace(-1, 3, 500)

diameter = np.logspace(-5, -2, 500)

theta_cr = critical_shields_parameter(ds)

tau_cr = critical_bed_shear_stress(diameter, rho_p, rho, nu)

fig, axes = plt.subplots(
    2,
    2,
    figsize=(16, 11),
    constrained_layout=True,
)

# Panel A: Critical Shields curve

ax = axes[0, 0]

ax.loglog(
    ds,
    theta_cr,
    color="#087E8B",
    linewidth=2.5,
    label="Soulsby-Whitehouse",
)

ax.fill_between(
    ds,
    theta_cr,
    1,
    color="#087E8B",
    alpha=0.12,
    label="Above threshold",
)

ax.set_ylim(0.01, 1)

ax.set_xlabel("Dimensionless particle diameter")

ax.set_ylabel("Critical Shields parameter")

ax.set_title("A. Critical Shields curve")

ax.legend()


# Panel B: Critical bed shear stress

ax = axes[0, 1]

ax.loglog(
    diameter * 1000,
    tau_cr,
    color="#1565C0",
    linewidth=2.5,
)

ax.set_xlabel("Particle diameter (mm)")

ax.set_ylabel("Critical bed shear stress (Pa)")

ax.set_title("B. Critical bed shear stress")


# Panel C: Sediment mobility ratio

ax = axes[1, 0]

for stress in [0.1, 0.3, 0.5, 1.0, 2.0]:
    ratio = sediment_mobility_ratio(stress, tau_cr)

    ax.loglog(
        diameter * 1000,
        ratio,
        linewidth=2,
        label=f"{stress} Pa",
    )

ax.axhline(
    1,
    color="black",
    linestyle="--",
    label="Motion threshold",
)

ax.set_xlabel("Particle diameter (mm)")

ax.set_ylabel("Mobility ratio")

ax.set_title("C. Sediment mobility")

ax.legend()


# Panel D: Sediment mobility regime map

ax = axes[1, 1]

stress_values = np.logspace(-2, 1, 300)

diameter_grid, stress_grid = np.meshgrid(
    diameter,
    stress_values,
)

critical_grid = critical_bed_shear_stress(
    diameter_grid,
    rho_p,
    rho,
    nu,
)

mobility_grid = sediment_mobility_ratio(
    stress_grid,
    critical_grid,
)

contour = ax.contourf(
    diameter_grid * 1000,
    stress_grid,
    np.log10(mobility_grid),
    levels=np.linspace(-3, 3, 25),
    cmap="RdBu_r",
    extend="both",
)

ax.contour(
    diameter_grid * 1000,
    stress_grid,
    mobility_grid,
    levels=[1],
    colors="black",
    linewidths=2,
)

ax.set_xscale("log")

ax.set_yscale("log")

ax.set_xlabel("Particle diameter (mm)")

ax.set_ylabel("Applied bed shear stress (Pa)")

ax.set_title("D. Sediment mobility regime map")

colorbar = fig.colorbar(contour, ax=ax)

colorbar.set_label("log10(mobility ratio)")


# Global styling

for ax in axes.flat:
    ax.grid(
        True,
        which="both",
        alpha=0.15,
    )

fig.suptitle(
    "Fluidmec | Incipient Sediment Motion",
    fontsize=20,
    fontweight="bold",
)

output = Path("outputs/lesson38")

output.mkdir(
    parents=True,
    exist_ok=True,
)

for extension in ["png", "pdf", "svg"]:
    fig.savefig(
        output / f"shields_dashboard.{extension}",
        dpi=300,
    )

np.savetxt(
    output / "critical_stress.csv",
    np.column_stack(
        [
            diameter,
            tau_cr,
        ]
    ),
    delimiter=",",
    header="diameter_m,critical_bed_stress_pa",
    comments="",
)

np.savetxt(
    output / "shields_curve.csv",
    np.column_stack(
        [
            ds,
            theta_cr,
        ]
    ),
    delimiter=",",
    header="dimensionless_diameter,critical_shields",
    comments="",
)

plt.close(fig)

print("PASS: Scientific dashboard generated")
print("Results saved:", output.resolve())
