import numpy as np
import matplotlib.pyplot as plt

from fluidpy.core import froude_number

depth = 2.0

velocity = np.linspace(0, 10, 200)

Fr = froude_number(
    velocity=velocity,
    length=depth
)

critical_velocity = np.sqrt(9.81 * depth)

plt.figure(figsize=(10, 6))

plt.plot(velocity, Fr, label="Froude number")

plt.axhline(
    1,
    linestyle="--",
    label="Critical flow"
)

plt.axvline(
    critical_velocity,
    linestyle=":",
    label=f"Critical velocity = {critical_velocity:.2f} m/s"
)

plt.xlabel("Flow velocity (m/s)")
plt.ylabel("Froude number")
plt.title("Froude Number vs Flow Velocity")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()