"""Suspended sediment transport scientific dashboard."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from fluidmec.sediment import (
    equilibrium_concentration_gradient,
    mass_sediment_concentration,
    rouse_number,
    sediment_diffusive_flux,
    sediment_settling_flux,
    suspended_sediment_discharge,
    turbulent_sediment_diffusivity,
)

h = 5.0
rho_p = 2650.0
u_star = 0.05
ws = 0.02
cv = 0.001

fig, axes = plt.subplots(
    3,
    2,
    figsize=(17, 17),
    constrained_layout=True,
)

# Panel A: Rouse regime map

ax = axes[0, 0]

shear = np.linspace(0.005, 0.15, 300)
settling = np.linspace(0.001, 0.1, 300)

u_grid, ws_grid = np.meshgrid(shear, settling)

p_grid = rouse_number(ws_grid, u_grid)

cmap = ListedColormap(
    [
        "#259B81",
        "#4685C5",
        "#D5A24F",
        "#B96A60",
    ]
)

boundaries = [0, 0.8, 1.2, 2.5, 60]

norm = BoundaryNorm(boundaries, cmap.N)

mesh = ax.pcolormesh(
    u_grid,
    ws_grid,
    p_grid,
    cmap=cmap,
    norm=norm,
    shading="auto",
)

ax.contour(
    u_grid,
    ws_grid,
    p_grid,
    levels=[0.8, 1.2, 2.5],
    colors="black",
    linewidths=0.8,
)

ax.scatter(
    u_star,
    ws,
    color="white",
    edgecolor="black",
    s=80,
    label="Reference case",
)

ax.set_xlabel("Shear velocity (m/s)")
ax.set_ylabel("Settling velocity (m/s)")
ax.set_title("A. Rouse-number transport regimes")
ax.legend()

cb = fig.colorbar(
    mesh,
    ax=ax,
    ticks=[0.4, 1.0, 1.85, 31.25],
)

cb.ax.set_yticklabels(
    [
        "Strong suspension",
        "Suspension dominated",
        "Mixed transport",
        "Bedload dominated",
    ]
)


# Panel B: Turbulent diffusivity

ax = axes[0, 1]

z = np.linspace(0, h, 300)

for beta in [0.5, 1, 1.5, 2]:
    epsilon = turbulent_sediment_diffusivity(z, h, u_star, beta=beta)

    ax.plot(
        epsilon,
        z / h,
        linewidth=2.5,
        label=f"Beta = {beta}",
    )

ax.axhline(
    0.5,
    linestyle="--",
    color="grey",
)

ax.set_xlabel("Sediment diffusivity (m2/s)")
ax.set_ylabel("Relative elevation z/h")
ax.set_title("B. Turbulent sediment diffusivity")
ax.legend()


# Panel C: Concentration conversion

ax = axes[1, 0]

concentration = np.linspace(0, 0.01, 200)

for density in [1500, 2650, 4000]:
    cm = mass_sediment_concentration(concentration, density)

    ax.plot(
        concentration * 100,
        cm,
        linewidth=2.5,
        label=f"Density = {density} kg/m3",
    )

ax.set_xlabel("Volumetric concentration (%)")
ax.set_ylabel("Mass concentration (kg/m3)")
ax.set_title("C. Sediment concentration conversion")
ax.legend()


# Panel D: Vertical equilibrium flux

ax = axes[1, 1]

epsilon_mid = turbulent_sediment_diffusivity(h / 2, h, u_star)

gradient = equilibrium_concentration_gradient(cv, ws, epsilon_mid)

j_settling = sediment_settling_flux(cv, ws)

j_diffusion = sediment_diffusive_flux(gradient, epsilon_mid)

fluxes = np.array(
    [
        j_settling,
        j_diffusion,
        j_settling + j_diffusion,
    ]
)

ax.bar(
    ["Settling", "Diffusion", "Net"],
    fluxes * 1e6,
    color=["#C39854", "#259B81", "#4685C5"],
)

ax.axhline(0, color="black", linewidth=0.8)

ax.set_ylabel("Vertical solid-volume flux (um/s)")
ax.set_title("D. Local equilibrium flux balance")


# Panel E: Suspended transport

ax = axes[2, 0]

velocity = np.linspace(0, 3, 200)

for concentration_value in [0.0005, 0.001, 0.002]:
    qs = suspended_sediment_discharge(
        z,
        velocity[:, None],
        concentration_value,
    )

    ax.plot(
        velocity,
        qs,
        linewidth=2.5,
        label=f"Cv = {concentration_value}",
    )

ax.set_xlabel("Uniform velocity (m/s)")
ax.set_ylabel("Suspended transport (m2/s)")
ax.set_title("E. Uniform-profile transport benchmark")
ax.legend()


# Panel F: Numerical convergence

ax = axes[2, 1]

intervals = np.array([5, 10, 20, 40, 80, 160, 320])

exact = cv * h**3 / 3

errors = []

for n in intervals:
    grid = np.linspace(0, h, n + 1)

    numerical = suspended_sediment_discharge(grid, grid**2, cv)

    errors.append(abs(numerical - exact))

errors = np.asarray(errors)

reference = errors[0] * (intervals[0] / intervals) ** 2

ax.loglog(
    intervals,
    errors,
    "o-",
    linewidth=2.5,
    label="Numerical error",
)

ax.loglog(
    intervals,
    reference,
    "--",
    linewidth=2,
    label="Second-order reference",
)

ax.set_xlabel("Number of integration intervals")
ax.set_ylabel("Absolute integration error")
ax.set_title("F. Trapezoidal integration convergence")
ax.legend()


for ax in axes.flat:
    ax.grid(True, alpha=0.15)

fig.suptitle(
    "Fluidmec | Suspended Sediment Transport",
    fontsize=22,
    fontweight="bold",
)

output = Path("outputs/lesson40")
output.mkdir(parents=True, exist_ok=True)

for extension in ["png", "pdf", "svg"]:
    fig.savefig(
        output / f"suspended_dashboard.{extension}",
        dpi=300,
    )

np.savetxt(
    output / "rouse_regime_map.csv",
    np.column_stack(
        [
            u_grid.ravel(),
            ws_grid.ravel(),
            p_grid.ravel(),
        ]
    ),
    delimiter=",",
    header="shear_velocity_m_s,settling_velocity_m_s,rouse",
    comments="",
)

np.savetxt(
    output / "sediment_diffusivity.csv",
    np.column_stack(
        [
            z,
            turbulent_sediment_diffusivity(z, h, u_star, beta=0.5),
            turbulent_sediment_diffusivity(z, h, u_star, beta=1),
            turbulent_sediment_diffusivity(z, h, u_star, beta=1.5),
        ]
    ),
    delimiter=",",
    header="elevation_m,beta_05_m2_s,beta_1_m2_s,beta_15_m2_s",
    comments="",
)

np.savetxt(
    output / "integration_convergence.csv",
    np.column_stack(
        [
            intervals,
            errors,
            reference,
        ]
    ),
    delimiter=",",
    header="intervals,absolute_error,second_order_reference",
    comments="",
)

plt.close(fig)

print("PASS: Suspended sediment dashboard generated")
print("Results saved:", output.resolve())
