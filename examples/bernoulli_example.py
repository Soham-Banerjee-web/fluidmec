
import numpy as np
import matplotlib.pyplot as plt

from fluidpy.core import (
    pressure_head,
    velocity_head,
    total_energy_head,
    dynamic_pressure,
    bernoulli_pressure,
    bernoulli_residual,
    torricelli_velocity,
    ideal_discharge,
)

rho = 1000
g = 9.81

# Venturi geometry

x = np.linspace(0, 10, 500)

D_inlet = 0.4
D_throat = 0.2

diameter = (
    D_inlet
    - (D_inlet - D_throat)
    * np.exp(-((x - 5) / 1.2)**2)
)

area = np.pi * diameter**2 / 4

# Constant volumetric flow rate

Q = 0.15

velocity = Q / area

p1 = 150000
u1 = velocity[0]

pressure = bernoulli_pressure(
    p1,
    u1,
    velocity,
    density=rho,
)

hp = pressure_head(pressure, rho, g)
hv = velocity_head(velocity, g)

H = total_energy_head(
    pressure,
    velocity,
    density=rho,
)

residual = bernoulli_residual(
    p1, u1,
    pressure, velocity,
    density=rho,
)

fig, axes = plt.subplots(
    2, 3, figsize=(18, 10)
)

# 1. Venturi geometry

ax = axes[0, 0]

ax.plot(x, diameter / 2, linewidth=2)
ax.plot(x, -diameter / 2, linewidth=2)

ax.fill_between(
    x,
    -diameter / 2,
    diameter / 2,
    alpha=0.15,
)

ax.set_aspect("equal")
ax.set_title("Venturi Geometry")
ax.set_xlabel("Axial distance (m)")
ax.set_ylabel("Radial distance (m)")


# 2. Velocity distribution

ax = axes[0, 1]

ax.plot(x, velocity, linewidth=2.5)

ax.set_title("Flow Velocity")
ax.set_xlabel("Axial distance (m)")
ax.set_ylabel("Velocity (m/s)")


# 3. Static and dynamic pressure

ax = axes[0, 2]

ax.plot(
    x,
    pressure / 1000,
    linewidth=2,
    label="Static pressure",
)

ax.plot(
    x,
    dynamic_pressure(velocity, rho) / 1000,
    linewidth=2,
    label="Dynamic pressure",
)

ax.set_title("Pressure Distribution")
ax.set_xlabel("Axial distance (m)")
ax.set_ylabel("Pressure (kPa)")
ax.legend()


# 4. Hydraulic and energy grade lines

ax = axes[1, 0]

ax.plot(
    x, hp,
    linewidth=2,
    label="Hydraulic grade line",
)

ax.plot(
    x, H,
    linewidth=2,
    linestyle="--",
    label="Energy grade line",
)

ax.fill_between(
    x, hp, H,
    alpha=0.2,
    label="Velocity head",
)

ax.set_title("Mechanical Energy Conservation")
ax.set_xlabel("Axial distance (m)")
ax.set_ylabel("Head (m)")
ax.legend()


# 5. Torricelli discharge

ax = axes[1, 1]

head = np.linspace(0, 20, 300)

for d in [0.05, 0.1, 0.15, 0.2]:

    opening_area = np.pi * d**2 / 4

    discharge = ideal_discharge(
        opening_area, head
    )

    ax.plot(
        head,
        discharge * 1000,
        linewidth=2,
        label=f"D = {d:.2f} m",
    )

ax.set_title("Ideal Reservoir Discharge")
ax.set_xlabel("Water head (m)")
ax.set_ylabel("Discharge (L/s)")
ax.legend()


# 6. Energy conservation residual

ax = axes[1, 2]

ax.plot(
    x,
    residual,
    linewidth=1.5,
)

ax.axhline(
    0,
    linestyle="--",
    color="black",
    alpha=0.5,
)

ax.set_title("Bernoulli Energy Residual")
ax.set_xlabel("Axial distance (m)")
ax.set_ylabel("Residual (m)")

ax.ticklabel_format(
    axis="y",
    style="sci",
    scilimits=(0, 0),
)

for ax in axes.flat:
    ax.grid(True, alpha=0.25)

fig.suptitle(
    "FluidPy | Bernoulli Equation and Energy Conservation",
    fontsize=19,
    fontweight="bold",
)

plt.tight_layout()

plt.savefig(
    "bernoulli_analysis.png",
    dpi=300,
    bbox_inches="tight",
)

print(
    f"Maximum velocity: {velocity.max():.4f} m/s"
)

print(
    f"Minimum pressure: {pressure.min()/1000:.4f} kPa"
)

print(
    f"Maximum energy residual: "
    f"{np.max(np.abs(residual)):.3e} m"
)

plt.show()
