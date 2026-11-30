import matplotlib.pyplot as plt
import numpy as np

from fluidmec.core import weber_number

velocity = np.linspace(0, 3, 300)

density = 1000
surface_tension = 0.072

diameters = [0.0005, 0.001, 0.002, 0.005]

plt.figure(figsize=(10, 6))

for diameter in diameters:
    We = weber_number(
        density=density,
        velocity=velocity,
        length=diameter,
        surface_tension=surface_tension,
    )

    plt.plot(
        velocity,
        We,
        label=f"D = {diameter * 1000:g} mm",
    )

plt.axhline(
    1,
    linestyle="--",
    color="black",
    label="Comparable inertia and surface tension",
)

plt.xlabel("Relative velocity (m/s)")
plt.ylabel("Weber number")
plt.title("Effect of Droplet Diameter and Velocity")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
