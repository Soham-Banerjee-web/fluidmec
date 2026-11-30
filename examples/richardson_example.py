import numpy as np
import matplotlib.pyplot as plt

from fluidpy.core import richardson_number

velocity = np.linspace(0.1, 3, 300)

length = 1.0

gravity_values = [0.05, 0.15, 0.25, 0.45]

plt.figure(figsize=(10, 6))

for g_prime in gravity_values:

    Ri = richardson_number(
        velocity,
        length,
        g_prime
    )

    plt.plot(
        velocity,
        Ri,
        label=f"g' = {g_prime} m/s²"
    )

plt.axhline(
    1,
    linestyle="--",
    color="black",
    label="Equal buoyancy and inertia scales"
)

plt.xlabel("Flow velocity (m/s)")
plt.ylabel("Bulk Richardson number")
plt.title("Effect of Velocity and Reduced Gravity")
plt.yscale("log")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()