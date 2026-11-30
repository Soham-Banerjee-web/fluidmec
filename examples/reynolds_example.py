import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from fluidmec.core import reynolds_number

velocity = np.geomspace(0.001, 5, 300)
diameter = np.geomspace(0.001, 2, 300)

U, D = np.meshgrid(velocity, diameter)

Re = reynolds_number(
    velocity=U,
    length=D,
    kinematic_viscosity=1e-6,
)

fig, ax = plt.subplots(figsize=(11, 7))

contour = ax.contourf(
    U,
    D,
    Re,
    levels=np.geomspace(Re.min(), Re.max(), 100),
    norm=LogNorm(),
    cmap="viridis",
)

boundaries = ax.contour(
    U,
    D,
    Re,
    levels=[2300, 4000],
    colors=["white", "red"],
    linewidths=2,
)

ax.clabel(boundaries, fmt="Re = %d")

fig.colorbar(contour, ax=ax, label="Reynolds number")

ax.set_xscale("log")
ax.set_yscale("log")

ax.set_xlabel("Flow velocity (m/s)")
ax.set_ylabel("Pipe diameter (m)")
ax.set_title("Reynolds Number Parameter Map")

plt.tight_layout()
plt.show()
