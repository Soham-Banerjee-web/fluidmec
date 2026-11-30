import matplotlib.pyplot as plt
import numpy as np

from fluidmec.core import keulegan_carpenter_number

velocity = np.linspace(0, 3, 300)

diameter = 1.0

periods = [4, 6, 8, 12]

plt.figure(figsize=(10, 6))

for period in periods:
    kc = keulegan_carpenter_number(
        velocity=velocity,
        period=period,
        length=diameter,
    )

    plt.plot(
        velocity,
        kc,
        label=f"T = {period} s",
    )

plt.xlabel("Maximum orbital velocity (m/s)")
plt.ylabel("Keulegan-Carpenter number")
plt.title("KC Number for Oscillatory Flow Around a Cylinder")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
