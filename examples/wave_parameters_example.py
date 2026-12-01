"""Demonstrate fundamental wave mechanics calculations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fluidmec.waves import (
    angular_frequency,
    dimensionless_amplitude,
    dimensionless_depth,
    phase_velocity,
    relative_water_depth,
    wave_amplitude,
    wave_frequency,
    wave_number,
    wave_regime,
    wave_steepness,
)

# Independently prescribed demonstration parameters.
H = 2.0
T = 8.0
L = 80.0
h = 20.0
g = 9.81

a = wave_amplitude(H)
f = wave_frequency(T)
omega = angular_frequency(T)
k = wave_number(L)
c = phase_velocity(L, T)
steepness = wave_steepness(H, L)
ka = dimensionless_amplitude(a, k)
kh = dimensionless_depth(h, k)
relative_depth = relative_water_depth(h, L)
regime = wave_regime(h, L)

# This is a consistency check, not a dispersion solver.
residual = omega**2 - g * k * np.tanh(kh)

print("\nFLUIDMEC - FUNDAMENTAL WAVE PARAMETERS")
print("=" * 50)
print(f"Wave height:             {H:.4f} m")
print(f"Amplitude:               {a:.4f} m")
print(f"Period:                  {T:.4f} s")
print(f"Frequency:               {f:.4f} Hz")
print(f"Angular frequency:       {omega:.4f} rad/s")
print(f"Wave number:             {k:.6f} rad/m")
print(f"Phase velocity:          {c:.4f} m/s")
print(f"Wave steepness:          {steepness:.6f}")
print(f"Dimensionless amplitude: {ka:.6f}")
print(f"Dimensionless depth:     {kh:.6f}")
print(f"Relative depth:          {relative_depth:.6f}")
print(f"Wave regime:             {regime}")
print(f"Dispersion residual:     {residual:.6f} s^-2")

fig, axes = plt.subplots(
    2,
    3,
    figsize=(18, 10),
    constrained_layout=True,
)

fig.suptitle(
    "Fluidmec | Fundamental Wave Mechanics",
    fontsize=20,
    fontweight="bold",
)

# Panel 1: Spatial wave profile
x = np.linspace(0.0, 3.0 * L, 1000)
eta = a * np.cos(k * x)

ax = axes[0, 0]
ax.plot(x, eta, label="Surface elevation")
ax.fill_between(x, -h, eta, alpha=0.15)
ax.axhline(0.0, linestyle="--", label="Still water level")
ax.axhline(-h, label="Seabed")
ax.set_title("1. Spatial wave profile")
ax.set_xlabel("Horizontal distance (m)")
ax.set_ylabel("Elevation (m)")
ax.legend()

# Panel 2: Temporal wave profile
time = np.linspace(0.0, 3.0 * T, 1000)
eta_time = a * np.cos(-omega * time)

ax = axes[0, 1]
ax.plot(time, eta_time)
ax.axhline(0.0, linestyle="--")
ax.set_title("2. Temporal wave profile")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Surface elevation (m)")

# Panel 3: Period-frequency relationship
periods = np.linspace(1.0, 25.0, 300)

ax = axes[0, 2]
ax.plot(periods, wave_frequency(periods))
ax.scatter(T, f, label="Example wave")
ax.set_title("3. Frequency versus period")
ax.set_xlabel("Wave period (s)")
ax.set_ylabel("Frequency (Hz)")
ax.legend()

# Panel 4: Wavelength-wave-number relationship
lengths = np.linspace(5.0, 300.0, 300)

ax = axes[1, 0]
ax.plot(lengths, wave_number(lengths))
ax.scatter(L, k, label="Example wave")
ax.set_title("4. Wave number versus wavelength")
ax.set_xlabel("Wavelength (m)")
ax.set_ylabel("Wave number (rad/m)")
ax.legend()

# Panel 5: Wave steepness
heights = np.linspace(0.0, 8.0, 300)

ax = axes[1, 1]

for length in [40.0, 80.0, 160.0]:
    ax.plot(
        heights,
        wave_steepness(heights, length),
        label=f"Wavelength = {length:.0f} m",
    )

ax.scatter(H, steepness, label="Example wave")
ax.set_title("5. Wave steepness")
ax.set_xlabel("Wave height (m)")
ax.set_ylabel("H / wavelength (-)")
ax.legend()

# Panel 6: Depth regime classification
ratios = np.linspace(0.001, 1.0, 500)

ax = axes[1, 2]
ax.axvspan(0.0, 0.05, alpha=0.15, label="Shallow")
ax.axvspan(0.05, 0.5, alpha=0.15, label="Intermediate")
ax.axvspan(0.5, 1.0, alpha=0.15, label="Deep")

ax.plot(
    ratios,
    2.0 * np.pi * ratios,
    label="kh = 2 pi h / wavelength",
)

ax.scatter(relative_depth, kh, label="Example wave")
ax.axvline(0.05, linestyle="--")
ax.axvline(0.5, linestyle="--")
ax.set_title("6. Relative depth classification")
ax.set_xlabel("Relative water depth (-)")
ax.set_ylabel("Dimensionless depth kh (-)")
ax.legend(fontsize=8)

for ax in axes.flat:
    ax.grid(True, alpha=0.25)

output = Path("outputs")
output.mkdir(exist_ok=True)

file_path = output / "wave_parameters_analysis.png"

fig.savefig(
    file_path,
    dpi=300,
    bbox_inches="tight",
)

print(f"\nFigure saved to: {file_path.resolve()}")

plt.show()

