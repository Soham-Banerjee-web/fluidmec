import numpy as np
import matplotlib.pyplot as plt

from fluidpy.core import (
    circular_area,
    continuity_velocity,
    mass_flow_rate,
    hydraulic_diameter,
    venturi_flow_rate,
    compressible_continuity_velocity,
    bernoulli_pressure,
    bernoulli_residual,
)

rho = 1000
g = 9.81

# Pipe geometry

x = np.linspace(0, 10, 500)

D1 = 0.4
D2 = 0.2

diameter = D1 - (D1 - D2) * np.exp(-(((x - 5) / 1.2) ** 2))

area = circular_area(diameter)

A1 = area[0]
U1 = 2
p1 = 150000

# Solve mass and energy conservation

velocity = continuity_velocity(U1, A1, area)

pressure = bernoulli_pressure(
    p1,
    U1,
    velocity,
    density=rho,
)

mass = mass_flow_rate(velocity, area, rho)

mass_residual = mass[0] - mass

energy_residual = bernoulli_residual(
    p1,
    U1,
    pressure,
    velocity,
    density=rho,
)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))


# 1. Pipe geometry

ax = axes[0, 0]

ax.plot(x, diameter / 2, linewidth=2)
ax.plot(x, -diameter / 2, linewidth=2)

ax.fill_between(
    x,
    -diameter / 2,
    diameter / 2,
    alpha=0.2,
)

ax.set_title("Variable-Area Pipe")
ax.set_xlabel("Axial distance (m)")
ax.set_ylabel("Radial distance (m)")
ax.set_aspect("equal")


# 2. Velocity and area

ax = axes[0, 1]

line1 = ax.plot(
    x,
    velocity,
    linewidth=2,
    label="Velocity",
)

ax.set_xlabel("Axial distance (m)")
ax.set_ylabel("Velocity (m/s)")

ax2 = ax.twinx()

line2 = ax2.plot(
    x,
    area,
    color="tab:orange",
    linestyle="--",
    linewidth=2,
    label="Area",
)

ax2.set_ylabel("Cross-sectional area (m²)")

lines = line1 + line2

ax.legend(
    lines,
    [line.get_label() for line in lines],
)

ax.set_title("Area–Velocity Relationship")


# 3. Pressure distribution

ax = axes[0, 2]

ax.plot(
    x,
    pressure / 1000,
    linewidth=2.5,
)

ax.set_title("Bernoulli Pressure Distribution")
ax.set_xlabel("Axial distance (m)")
ax.set_ylabel("Pressure (kPa)")


# 4. Venturi discharge curves

ax = axes[1, 0]

delta_p = np.linspace(0, 50000, 300)

for beta in [0.4, 0.5, 0.6, 0.7]:
    inlet_area = circular_area(D1)

    throat_area = circular_area(beta * D1)

    Q = venturi_flow_rate(
        delta_p,
        0,
        inlet_area,
        throat_area,
        density=rho,
    )

    ax.plot(
        delta_p / 1000,
        Q * 1000,
        linewidth=2,
        label=f"Beta = {beta:.1f}",
    )

ax.set_title("Venturi Discharge Curves")
ax.set_xlabel("Pressure difference (kPa)")
ax.set_ylabel("Discharge (L/s)")
ax.legend()


# 5. Variable-density continuity

ax = axes[1, 1]

density_2 = np.linspace(0.3, 1.5, 300)

u2 = compressible_continuity_velocity(
    velocity_1=10,
    area_1=0.5,
    area_2=0.5,
    density_1=1.2,
    density_2=density_2,
)

ax.plot(
    density_2,
    u2,
    linewidth=2.5,
)

ax.set_title("Variable-Density Flow")
ax.set_xlabel("Outlet density (kg/m³)")
ax.set_ylabel("Outlet velocity (m/s)")


# 6. Conservation residuals

ax = axes[1, 2]

mass_scale = max(abs(mass[0]), 1e-15)

energy_scale = max(
    abs(p1 / (rho * g) + U1**2 / (2 * g)),
    1e-15,
)

ax.plot(
    x,
    mass_residual / mass_scale,
    label="Relative mass residual",
    linewidth=1.5,
)

ax.plot(
    x,
    energy_residual / energy_scale,
    label="Relative energy residual",
    linewidth=1.5,
    linestyle="--",
)

ax.set_title("Conservation Verification")
ax.set_xlabel("Axial distance (m)")
ax.set_ylabel("Dimensionless residual")

ax.ticklabel_format(
    axis="y",
    style="sci",
    scilimits=(0, 0),
)

ax.legend()

for ax in axes.flat:
    ax.grid(True, alpha=0.25)

fig.suptitle(
    "FluidPy | Continuity and Coupled Flow Solver",
    fontsize=19,
    fontweight="bold",
)

plt.tight_layout()

plt.savefig(
    "continuity_analysis.png",
    dpi=300,
    bbox_inches="tight",
)

print(f"Inlet mass flow: {mass[0]:.6f} kg/s")

print(f"Maximum velocity: {velocity.max():.6f} m/s")

print(f"Minimum pressure: {pressure.min() / 1000:.6f} kPa")

print(f"Maximum mass residual: {np.max(np.abs(mass_residual)):.3e} kg/s")

print(f"Maximum energy residual: {np.max(np.abs(energy_residual)):.3e} m")

plt.show()
