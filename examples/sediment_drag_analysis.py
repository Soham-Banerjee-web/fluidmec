"""Particle drag and numerical settling verification."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fluidmec.sediment import (
    ferguson_church_settling_velocity,
    iterative_settling_velocity,
    settling_force_balance,
    sphere_drag_coefficient,
    stokes_drag_coefficient,
    stokes_settling_velocity,
    terminal_velocity_residual,
)

rho_p = 2650.0
rho = 1000.0
nu = 1e-6

diameter = np.logspace(-6, -3, 300)
re = np.logspace(-3, 5, 500)

ws = iterative_settling_velocity(diameter, rho_p, rho, nu)

ws_fc = ferguson_church_settling_velocity(diameter, rho_p, rho, nu)

ws_stokes = stokes_settling_velocity(diameter, rho_p, rho, nu)

diagnostics = settling_force_balance(diameter, rho_p, rho, nu)

fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)

ax = axes[0, 0]

ax.loglog(
    re,
    sphere_drag_coefficient(re),
    linewidth=2.5,
    label="Sphere drag model",
)

ax.loglog(
    re,
    stokes_drag_coefficient(re),
    "--",
    alpha=0.5,
    label="Stokes extrapolation",
)

ax.axvline(1000, linestyle=":", label="Model transition")
ax.set_xlabel("Particle Reynolds number")
ax.set_ylabel("Drag coefficient")
ax.set_title("A. Particle drag correlations")
ax.legend()

ax = axes[0, 1]

ax.loglog(
    diameter * 1000,
    ws,
    linewidth=2.5,
    label="Numerical sphere solver",
)

ax.loglog(
    diameter * 1000,
    ws_fc,
    "--",
    label="Ferguson-Church",
)

ax.loglog(
    diameter * 1000,
    ws_stokes,
    ":",
    label="Stokes extrapolation",
)

ax.set_xlabel("Particle diameter (mm)")
ax.set_ylabel("Settling velocity (m/s)")
ax.set_title("B. Settling model comparison")
ax.legend()

ax = axes[1, 0]

sample_diameter = 0.0005

terminal = iterative_settling_velocity(sample_diameter, rho_p, rho, nu)

velocity = np.linspace(0, 2 * terminal, 300)

residual = terminal_velocity_residual(
    velocity,
    sample_diameter,
    rho_p,
    rho,
    nu,
)

ax.plot(
    velocity,
    residual * 1e6,
    linewidth=2.5,
    label="Net force",
)

ax.axhline(0, linestyle="--")

ax.axvline(
    terminal,
    linestyle=":",
    label=f"Terminal velocity: {terminal:.5f} m/s",
)

ax.set_xlabel("Particle velocity (m/s)")
ax.set_ylabel("Net force (microN)")
ax.set_title("C. Nonlinear force balance")
ax.legend()

ax = axes[1, 1]

error = np.maximum(diagnostics["relative_residual"], 1e-16)

ax.loglog(
    diameter * 1000,
    error,
    label="Relative force residual",
)

ax.axhline(
    1e-8,
    linestyle="--",
    label="Solver tolerance",
)

ax.set_xlabel("Particle diameter (mm)")
ax.set_ylabel("Relative force residual")
ax.set_title("D. Numerical verification")
ax.legend()

for ax in axes.flat:
    ax.grid(True, which="both", alpha=0.2)

fig.suptitle(
    "Fluidmec | Particle Drag and Numerical Settling",
    fontsize=18,
)

output = Path("outputs/lesson37")
output.mkdir(parents=True, exist_ok=True)

for extension in ["png", "pdf", "svg"]:
    fig.savefig(
        output / f"particle_drag_dashboard.{extension}",
        dpi=300,
    )

np.savetxt(
    output / "settling_results.csv",
    np.column_stack(
        [
            diameter,
            ws,
            ws_fc,
            ws_stokes,
            diagnostics["reynolds_number"],
            diagnostics["relative_residual"],
        ]
    ),
    delimiter=",",
    header=(
        "diameter_m,numerical_m_s,fc_m_s,stokes_m_s,reynolds_number,relative_residual"
    ),
    comments="",
)

plt.close(fig)

print(f"Terminal velocity: {terminal:.8f} m/s")
print(f"Maximum residual: {error.max():.3e}")
print("Results saved:", output.resolve())
