import matplotlib.pyplot as plt
import numpy as np

from fluidmec.core import vortex_shedding_frequency

velocity = np.linspace(0, 5, 300)

strouhal = 0.2
natural_frequency = 0.5

diameters = [0.5, 1.0, 1.5, 2.0]

plt.figure(figsize=(10, 6))

for diameter in diameters:
    frequency = vortex_shedding_frequency(
        strouhal=strouhal,
        velocity=velocity,
        length=diameter,
    )

    plt.plot(
        velocity,
        frequency,
        label=f"D = {diameter} m",
    )

plt.axhline(
    natural_frequency,
    color="black",
    linestyle="--",
    label="Structural natural frequency",
)

plt.xlabel("Flow velocity (m/s)")
plt.ylabel("Vortex shedding frequency (Hz)")
plt.title("Vortex Shedding Around Circular Cylinders")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
