"""Scientific bedload transport model comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fluidmec.sediment import (
    bedload_transport_analysis,
    meyer_peter_muller_transport,
    shields_parameter,
    volumetric_bedload_rate,
    wong_parker_transport,
)

rho_p = 2650.0
rho = 1000.0
width = 10.0

theta = np.linspace(0, 0.5, 500)

mpm = meyer_peter_muller_transport(theta)
wp = wong_parker_transport(theta)

diameters = np.logspace(-3.3, -2, 300)

fig, axes = plt.subplots(
    2,
    2,
    figsize=(16, 11),
    constrained_layout=True,
)

# Panel A: Dimensionless transport

ax = axes[0, 0]

ax.plot(
    theta,
    mpm,
    linewidth=2.5,
    label="Meyer-Peter-Muller",
)

ax.plot(
    theta,
    wp,
    linewidth=2.5,
    label="Wong-Parker",
)

ax.axvline(
    0.047,
    linestyle="--",
    label="MPM threshold",
)

ax.set_xlabel("Shields parameter")
ax.set_ylabel("Dimensionless bedload transport")
ax.set_title("A. Empirical model comparison")
ax.legend()


# Panel B: Particle size sensitivity

ax = axes[0, 1]

for stress in [1, 2, 3, 5, 10]:
    shields = shields_parameter(stress, diameters, rho_p, rho)

    phi = meyer_peter_muller_transport(shields)

    qb = volumetric_bedload_rate(phi, diameters, rho_p, rho)

    ax.semilogx(
        diameters * 1000,
        qb,
        linewidth=2,
        label=f"{stress} Pa",
    )

ax.set_xlabel("Particle diameter (mm)")
ax.set_ylabel("Bedload transport (m2/s)")
ax.set_title("B. Grain-size sensitivity")
ax.legend()


# Panel C: Cumulative mass transport

ax = axes[1, 0]

time = np.linspace(0, 24 * 3600, 300)

for model in ["mpm", "wong_parker"]:
    result = bedload_transport_analysis(
        bed_stress=3,
        diameter=0.002,
        particle_density=rho_p,
        fluid_density=rho,
        channel_width=width,
        duration=time,
        model=model,
    )

    ax.plot(
        time / 3600,
        result["cumulative_mass"] / 1000,
        linewidth=2.5,
        label=model,
    )

ax.set_xlabel("Time (hours)")
ax.set_ylabel("Transported mass (tonnes)")
ax.set_title("C. Constant-flow cumulative transport")
ax.legend()


# Panel D: Transport intensity map

ax = axes[1, 1]

stress = np.linspace(0, 10, 300)

d_grid, tau_grid = np.meshgrid(
    diameters,
    stress,
)

theta_grid = shields_parameter(
    tau_grid,
    d_grid,
    rho_p,
    rho,
)

phi_grid = meyer_peter_muller_transport(theta_grid)

qb_grid = volumetric_bedload_rate(
    phi_grid,
    d_grid,
    rho_p,
    rho,
)

contour = ax.contourf(
    d_grid * 1000,
    tau_grid,
    qb_grid * 1e6,
    levels=30,
    cmap="viridis",
)

ax.contour(
    d_grid * 1000,
    tau_grid,
    theta_grid,
    levels=[0.047],
    colors="white",
    linewidths=2,
)

ax.set_xscale("log")
ax.set_xlabel("Particle diameter (mm)")
ax.set_ylabel("Bed shear stress (Pa)")
ax.set_title("D. Bedload transport intensity")

colorbar = fig.colorbar(contour, ax=ax)
colorbar.set_label("Bedload rate (mm2/s)")


for ax in axes.flat:
    ax.grid(True, alpha=0.15)

fig.suptitle(
    "Fluidmec | Bedload Sediment Transport",
    fontsize=20,
    fontweight="bold",
)

output = Path("outputs/lesson39")
output.mkdir(parents=True, exist_ok=True)

for extension in ["png", "pdf", "svg"]:
    fig.savefig(
        output / f"bedload_dashboard.{extension}",
        dpi=300,
    )

np.savetxt(
    output / "bedload_model_comparison.csv",
    np.column_stack([theta, mpm, wp]),
    delimiter=",",
    header="shields,mpm_transport,wong_parker_transport",
    comments="",
)

np.savetxt(
    output / "bedload_transport_map.csv",
    np.column_stack(
        [
            d_grid.ravel(),
            tau_grid.ravel(),
            theta_grid.ravel(),
            qb_grid.ravel(),
        ]
    ),
    delimiter=",",
    header="diameter_m,stress_pa,shields,bedload_m2_s",
    comments="",
)

plt.close(fig)

print("PASS: Bedload dashboard generated")
print("Results saved:", output.resolve())
