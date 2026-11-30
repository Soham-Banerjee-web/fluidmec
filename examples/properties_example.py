import matplotlib.pyplot as plt
import numpy as np

from fluidmec.core import (
    air_density,
    reynolds_number,
    water_density,
    water_dynamic_viscosity,
    water_kinematic_viscosity,
)

temperature = np.linspace(0, 100, 500)

rho = water_density(temperature)
mu = water_dynamic_viscosity(temperature)
nu = water_kinematic_viscosity(temperature)

rho_air = air_density(temperature)

Re = reynolds_number(
    velocity=1,
    length=0.5,
    kinematic_viscosity=nu,
)

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 9),
)

datasets = [
    (
        rho,
        "Freshwater Density",
        "Density (kg/m³)",
        "royalblue",
    ),
    (
        mu * 1000,
        "Dynamic Viscosity",
        "Viscosity (mPa.s)",
        "darkorange",
    ),
    (
        nu * 1e6,
        "Kinematic Viscosity",
        "Viscosity (mm²/s)",
        "seagreen",
    ),
    (
        rho_air,
        "Dry Air Density",
        "Density (kg/m³)",
        "purple",
    ),
    (
        Re,
        "Temperature-dependent Reynolds Number",
        "Reynolds number",
        "crimson",
    ),
]

for ax, data in zip(axes.flat, datasets):
    values, title, ylabel, colour = data

    ax.plot(
        temperature,
        values,
        color=colour,
        linewidth=2.5,
    )

    ax.set_title(title)
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)

axes[0, 0].axvline(
    3.9863,
    linestyle="--",
    color="black",
    label="Maximum density",
)

axes[0, 0].legend()

axes[1, 2].axis("off")

axes[1, 2].text(
    0.05,
    0.9,
    "FluidPy\n\n"
    "Fluid Property Analysis\n\n"
    "Freshwater near atmospheric pressure\n"
    "Dry air at 101325 Pa\n"
    "Characteristic velocity: 1 m/s\n"
    "Characteristic length: 0.5 m",
    transform=axes[1, 2].transAxes,
    fontsize=12,
    verticalalignment="top",
)

fig.suptitle(
    "FluidPy | Temperature-dependent Fluid Properties",
    fontsize=19,
    fontweight="bold",
)

plt.tight_layout()

plt.savefig(
    "fluid_properties_analysis.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()
