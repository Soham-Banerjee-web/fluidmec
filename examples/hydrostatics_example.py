import numpy as np
import matplotlib.pyplot as plt

from fluidpy.core import (
    hydrostatic_pressure,
    absolute_pressure,
    stratified_pressure,
)

from fluidpy.core.constants import (
    WATER_DENSITY,
    SEAWATER_DENSITY,
)

depth = np.linspace(0, 100, 501)

# Uniform density profiles

freshwater_pressure = hydrostatic_pressure(
    depth, WATER_DENSITY
)

seawater_pressure = hydrostatic_pressure(
    depth, SEAWATER_DENSITY
)

# Illustrative stratified density profile

density_profile = 1000 + 25 * (
    1 - np.exp(-depth / 20)
)

stratified = stratified_pressure(
    depth, density_profile
)

absolute = absolute_pressure(
    depth, SEAWATER_DENSITY
)

fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 7),
)

# Plot 1: Density stratification

axes[0].plot(
    density_profile,
    depth,
    color="teal",
    linewidth=2.5,
)

axes[0].set_xlabel("Density (kg/m³)")
axes[0].set_ylabel("Depth (m)")
axes[0].set_title("Density Stratification")

# Plot 2: Gauge pressure comparison

axes[1].plot(
    freshwater_pressure / 1000,
    depth,
    label="Freshwater",
    linewidth=2,
)

axes[1].plot(
    seawater_pressure / 1000,
    depth,
    label="Seawater",
    linewidth=2,
)

axes[1].plot(
    stratified / 1000,
    depth,
    linestyle="--",
    label="Stratified water",
    linewidth=2,
)

axes[1].set_xlabel("Gauge pressure (kPa)")
axes[1].set_ylabel("Depth (m)")
axes[1].set_title("Hydrostatic Pressure")
axes[1].legend()

# Plot 3: Absolute pressure

axes[2].plot(
    absolute / 1e5,
    depth,
    color="darkorange",
    linewidth=2.5,
)

axes[2].fill_betweenx(
    depth,
    0,
    absolute / 1e5,
    color="darkorange",
    alpha=0.15,
)

axes[2].set_xlabel("Absolute pressure (bar)")
axes[2].set_ylabel("Depth (m)")
axes[2].set_title("Seawater Absolute Pressure")

for ax in axes:
    ax.invert_yaxis()
    ax.grid(alpha=0.25)

fig.suptitle(
    "FluidPy | Hydrostatic Pressure Analysis",
    fontsize=18,
    fontweight="bold",
)

plt.tight_layout()

plt.savefig(
    "hydrostatic_analysis.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()