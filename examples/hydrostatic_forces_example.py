import numpy as np
import matplotlib.pyplot as plt

from fluidpy.core import (
    hydrostatic_pressure,
    rectangular_gate_force,
    rectangular_gate_centre_of_pressure,
    hydrostatic_moment,
    integrated_centre_of_pressure,
)

rho = 1000
g = 9.81
width = 2

height = np.linspace(0.1, 5, 300)

angles = [30, 45, 60, 90]

fig, axes = plt.subplots(
    2, 3, figsize=(18, 10)
)

# 1. Pressure distribution

depth = np.linspace(0, 3, 200)

pressure = hydrostatic_pressure(
    depth, rho, g
)

axes[0, 0].plot(
    pressure / 1000,
    depth,
    linewidth=2.5,
)

axes[0, 0].fill_betweenx(
    depth,
    0,
    pressure / 1000,
    alpha=0.2,
)

axes[0, 0].axhline(
    2,
    linestyle="--",
    color="red",
    label="Centre of pressure",
)

axes[0, 0].invert_yaxis()
axes[0, 0].set_title("Pressure Distribution")
axes[0, 0].set_xlabel("Pressure (kPa)")
axes[0, 0].set_ylabel("Depth (m)")
axes[0, 0].legend()


# 2. Force versus gate length

for angle in angles:

    force = rectangular_gate_force(
        width,
        height,
        angle=angle,
        density=rho,
    )

    axes[0, 1].plot(
        height,
        force / 1000,
        label=f"{angle} degrees",
        linewidth=2,
    )

axes[0, 1].set_title("Hydrostatic Resultant Force")
axes[0, 1].set_xlabel("Gate length (m)")
axes[0, 1].set_ylabel("Force (kN)")
axes[0, 1].legend()


# 3. Centroid versus centre of pressure

cp = rectangular_gate_centre_of_pressure(
    width,
    height,
)

centroid = height / 2

axes[0, 2].plot(
    height,
    centroid,
    label="Centroid",
    linewidth=2,
)

axes[0, 2].plot(
    height,
    cp,
    label="Centre of pressure",
    linewidth=2,
)

axes[0, 2].set_title("Force Application Depth")
axes[0, 2].set_xlabel("Gate height (m)")
axes[0, 2].set_ylabel("Vertical depth (m)")
axes[0, 2].legend()


# 4. Moment about the upper hinge

for angle in angles:

    force = rectangular_gate_force(
        width,
        height,
        angle=angle,
        density=rho,
    )

    cp = rectangular_gate_centre_of_pressure(
        width,
        height,
        angle=angle,
    )

    lever_arm = cp / np.sin(
        np.deg2rad(angle)
    )

    moment = hydrostatic_moment(
        force,
        lever_arm,
    )

    axes[1, 0].plot(
        height,
        moment / 1000,
        label=f"{angle} degrees",
        linewidth=2,
    )

axes[1, 0].set_title("Upper Hinge Moment")
axes[1, 0].set_xlabel("Gate length (m)")
axes[1, 0].set_ylabel("Moment (kN.m)")
axes[1, 0].legend()


# 5. Effect of submergence

top_depth = np.linspace(0, 10, 200)

cp = rectangular_gate_centre_of_pressure(
    width=2,
    length=3,
    top_depth=top_depth,
)

hc = top_depth + 1.5

axes[1, 1].plot(
    top_depth,
    cp - hc,
    linewidth=2.5,
)

axes[1, 1].set_title(
    "Centre of Pressure Offset"
)

axes[1, 1].set_xlabel("Top edge depth (m)")
axes[1, 1].set_ylabel("CP - centroid (m)")


# 6. Numerical convergence

points = np.array([
    3, 5, 11, 21, 51, 101, 201
])

errors = []
spacing = []

for n in points:

    h = np.linspace(0, 3, n)

    p = hydrostatic_pressure(
        h, rho
    )

    numerical_cp = (
        integrated_centre_of_pressure(
            h, p, width
        )
    )

    errors.append(
        abs(numerical_cp - 2)
    )

    spacing.append(
        3 / (n - 1)
    )

spacing = np.asarray(spacing)

axes[1, 2].loglog(
    spacing,
    errors,
    "o-",
    linewidth=2,
    label="Numerical error",
)

axes[1, 2].loglog(
    spacing,
    spacing**2 / 9,
    "--",
    label="Second-order reference",
)

axes[1, 2].set_title("Numerical Convergence")
axes[1, 2].set_xlabel("Grid spacing (m)")
axes[1, 2].set_ylabel("Absolute CP error (m)")
axes[1, 2].legend()

for ax in axes.flat:
    ax.grid(
        True,
        which="both",
        alpha=0.25,
    )

fig.suptitle(
    "FluidPy | Hydrostatic Structural Loading",
    fontsize=20,
    fontweight="bold",
)

plt.tight_layout()

plt.savefig(
    "hydrostatic_forces_analysis.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()