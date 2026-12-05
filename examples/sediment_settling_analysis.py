"""Compare analytical and empirical sediment settling models."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fluidmec.sediment import (
    ferguson_church_settling_velocity,
    newton_settling_velocity,
    particle_reynolds_number,
    stokes_settling_velocity,
)

rho_p = 2650.0
rho = 1000.0
nu = 1e-6

diameter = np.logspace(-6, -2, 500)

ws_stokes = stokes_settling_velocity(diameter, rho_p, rho, nu)

ws_newton = newton_settling_velocity(diameter, rho_p, rho)

ws_fc = ferguson_church_settling_velocity(diameter, rho_p, rho, nu)

re_stokes = particle_reynolds_number(ws_stokes, diameter, nu)

re_fc = particle_reynolds_number(ws_fc, diameter, nu)

valid = re_stokes <= 0.1

fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)

ax = axes[0]

ax.loglog(
    diameter * 1000,
    ws_stokes,
    "--",
    alpha=0.4,
    label="Stokes extrapolation",
)

ax.loglog(
    diameter[valid] * 1000,
    ws_stokes[valid],
    linewidth=3,
    label="Stokes: creeping flow",
)

ax.loglog(
    diameter * 1000,
    ws_newton,
    ":",
    label="Newton: constant drag extrapolation",
)

ax.loglog(
    diameter * 1000,
    ws_fc,
    linewidth=2.5,
    label="Ferguson-Church",
)

ax.set_xlabel("Particle diameter (mm)")
ax.set_ylabel("Settling velocity (m/s)")
ax.set_title("A. Settling velocity comparison")
ax.legend()

ax = axes[1]

ax.loglog(
    diameter * 1000,
    re_fc,
    linewidth=2.5,
    label="Ferguson-Church Reynolds number",
)

ax.axhline(0.1, linestyle="--", label="Creeping flow limit")
ax.axhline(1000, linestyle=":", label="Inertial regime")

ax.set_xlabel("Particle diameter (mm)")
ax.set_ylabel("Particle Reynolds number")
ax.set_title("B. Particle flow regimes")
ax.legend()

for ax in axes:
    ax.grid(True, which="both", alpha=0.2)

fig.suptitle(
    "Fluidmec | Sediment Settling Mechanics",
    fontsize=18,
)

output = Path("outputs/lesson36")
output.mkdir(parents=True, exist_ok=True)

for extension in ["png", "pdf", "svg"]:
    fig.savefig(
        output / f"settling_velocity_analysis.{extension}",
        dpi=300,
    )

np.savetxt(
    output / "settling_velocity_results.csv",
    np.column_stack([diameter, ws_stokes, ws_newton, ws_fc, re_fc]),
    delimiter=",",
    header="diameter_m,stokes_m_s,newton_m_s,fc_m_s,reynolds",
    comments="",
)

plt.close(fig)

print("Results saved:", output.resolve())
