import matplotlib.pyplot as plt
import numpy as np

from fluidmec.core import (
    critical_depth,
    hydraulic_jump_energy_loss,
    hydraulic_radius,
    manning_discharge,
    normal_depth,
    sequent_depth,
    specific_energy,
    trapezoidal_area,
    trapezoidal_top_width,
    trapezoidal_wetted_perimeter,
)

g = 9.81
b = 4.0
m = 1.0
S = 0.001
n = 0.025

fig, axes = plt.subplots(2, 3, figsize=(20, 11))


# 1. Trapezoidal channel cross-section

ax = axes[0, 0]

y = 2.0

T = trapezoidal_top_width(b, y, m)

x = np.array(
    [
        -T / 2,
        -b / 2,
        b / 2,
        T / 2,
    ]
)

z = np.array([y, 0, 0, y])

ax.fill(
    x,
    z,
    color="deepskyblue",
    alpha=0.3,
    label="Water",
)

ax.plot(
    x,
    z,
    color="saddlebrown",
    linewidth=4,
    label="Channel boundary",
)

ax.plot(
    [-T / 2, T / 2],
    [y, y],
    color="royalblue",
    linewidth=2,
    label="Free surface",
)

ax.set_aspect("equal")
ax.set_ylim(-0.3, y + 0.5)

ax.set_title("Channel Cross-Section")
ax.set_xlabel("Horizontal distance (m)")
ax.set_ylabel("Elevation (m)")
ax.legend()


# 2. Discharge-depth relationships

ax = axes[0, 1]

depths = np.linspace(0.01, 5, 400)

A = trapezoidal_area(b, depths, m)

P = trapezoidal_wetted_perimeter(b, depths, m)

R = hydraulic_radius(A, P)

for roughness in [0.015, 0.025, 0.035, 0.05]:
    Q = manning_discharge(A, R, S, roughness)

    ax.plot(
        Q,
        depths,
        linewidth=2,
        label=f"n = {roughness}",
    )

ax.set_title("Uniform Flow Rating Curves")
ax.set_xlabel("Discharge (m³/s)")
ax.set_ylabel("Normal depth (m)")
ax.legend()


# 3. Specific energy diagram

ax = axes[0, 2]

for q in [1, 2, 4, 6]:
    yc = critical_depth(q)

    y = np.linspace(0.1, 5, 600)

    U = q / y

    E = specific_energy(y, U)

    ax.plot(
        E,
        y,
        linewidth=2,
        label=f"q = {q} m²/s",
    )

    ax.scatter(
        1.5 * yc,
        yc,
        color="black",
        s=25,
        zorder=5,
    )

ax.plot(
    [0, 5],
    [0, 5],
    linestyle="--",
    color="grey",
    label="E = y",
)

ax.set_xlim(0, 6)
ax.set_ylim(0, 5)

ax.set_title("Specific Energy Diagram")
ax.set_xlabel("Specific energy (m)")
ax.set_ylabel("Water depth (m)")
ax.legend()


# 4. Normal depth and bed slope

ax = axes[1, 0]

slopes = np.logspace(-4, -1, 150)

for discharge in [5, 10, 20, 40]:
    yn = np.array(
        [
            normal_depth(
                discharge,
                b,
                slope,
                n,
                m,
            )
            for slope in slopes
        ]
    )

    ax.semilogx(
        slopes,
        yn,
        linewidth=2,
        label=f"Q = {discharge} m³/s",
    )

ax.set_title("Normal Depth vs Bed Slope")
ax.set_xlabel("Bed slope")
ax.set_ylabel("Normal depth (m)")
ax.legend()


# 5. Hydraulic jump depth ratio

ax = axes[1, 1]

Fr1 = np.linspace(1, 12, 300)

y1 = 1.0

y2 = sequent_depth(y1, Fr1)

Fr2 = Fr1 * (y1 / y2) ** 1.5

ax.plot(
    Fr1,
    y2 / y1,
    color="royalblue",
    linewidth=2.5,
    label="Sequent depth ratio",
)

ax.set_xlabel("Upstream Froude number")
ax.set_ylabel("Depth ratio y2/y1")

ax2 = ax.twinx()

ax2.plot(
    Fr1,
    Fr2,
    color="darkorange",
    linestyle="--",
    linewidth=2,
    label="Downstream Froude number",
)

ax2.set_ylabel("Downstream Froude number")

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax.legend(
    lines1 + lines2,
    labels1 + labels2,
    loc="center right",
)

ax.set_title("Hydraulic Jump Characteristics")


# 6. Hydraulic jump energy dissipation

ax = axes[1, 2]

U1 = Fr1 * np.sqrt(g * y1)

E1 = specific_energy(y1, U1)

loss = hydraulic_jump_energy_loss(y1, y2)

efficiency = 100 * (E1 - loss) / E1

loss_percentage = 100 * loss / E1

ax.plot(
    Fr1,
    loss_percentage,
    linewidth=2.5,
    label="Energy dissipated",
)

ax.plot(
    Fr1,
    efficiency,
    linewidth=2,
    linestyle="--",
    label="Energy remaining",
)

ax.set_ylim(0, 100)

ax.set_title("Hydraulic Jump Energy Dissipation")
ax.set_xlabel("Upstream Froude number")
ax.set_ylabel("Percentage of upstream energy")
ax.legend()


# Formatting

for ax in axes.flat:
    ax.grid(
        True,
        which="both",
        alpha=0.2,
    )

fig.suptitle(
    "FluidPy | Open-Channel Hydraulic Analysis",
    fontsize=20,
    fontweight="bold",
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    "open_channel_analysis.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()
