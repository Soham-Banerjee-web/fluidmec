"""High-resolution wave energy and power analysis."""

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from fluidmec.waves import (
    deep_water_irregular_wave_power,
    deep_water_wave_power,
    dispersion_angular_frequency,
    shallow_water_wave_power,
    solve_wave_number,
    wave_converter_power,
    wave_dynamic_pressure,
    wave_energy_density,
    wave_kinetic_energy,
    wave_potential_energy,
    wave_power_from_period,
    wave_power_from_wave_number,
)

RHO = 1025.0
G = 9.81

BLUE = "#176B9B"
ORANGE = "#D97732"
GREEN = "#20866C"
NAVY = "#15324A"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def main():
    """Generate an eight-panel scientific analysis figure."""
    plt.switch_backend("Agg")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(24, 13),
        layout="constrained",
    )

    fig.suptitle(
        "FLUIDMEC | WAVE ENERGY AND POWER\n"
        "Linear wave energy transport and resource assessment",
        fontsize=22,
        fontweight="bold",
        color=NAVY,
    )

    # A. Mean kinetic and potential energy.
    ax = axes[0, 0]

    heights = np.arange(1.0, 6.0)

    ep = wave_potential_energy(heights) / 1000.0
    ek = wave_kinetic_energy(heights) / 1000.0

    ax.bar(
        heights,
        ep,
        color=ORANGE,
        label="Potential energy",
    )

    ax.bar(
        heights,
        ek,
        bottom=ep,
        color=BLUE,
        label="Kinetic energy",
    )

    ax.set(
        title="A. Mean energy equipartition",
        xlabel="Regular wave height [m]",
        ylabel="Mean energy density [kJ/m²]",
    )

    ax.legend(fontsize=9)

    # B. Quadratic wave height scaling.
    ax = axes[0, 1]

    heights = np.linspace(0.0, 6.0, 300)

    for period in [4.0, 8.0, 12.0]:
        power = deep_water_wave_power(heights, period)

        ax.plot(
            heights,
            power / 1000.0,
            linewidth=2,
            label=f"T = {period:g} s",
        )

    ax.set(
        title="B. Deep-water wave power",
        xlabel="Regular wave height [m]",
        ylabel="Wave power [kW/m]",
    )

    ax.legend(fontsize=9)

    # C. Irregular-wave resource map.
    ax = axes[0, 2]

    hs = np.linspace(0.1, 8.0, 200)
    te = np.linspace(2.0, 16.0, 200)

    HS, TE = np.meshgrid(hs, te)

    resource = deep_water_irregular_wave_power(HS, TE) / 1000.0

    contour = ax.contourf(
        HS,
        TE,
        resource,
        levels=35,
        cmap="viridis",
    )

    fig.colorbar(
        contour,
        ax=ax,
        label="Wave power [kW/m]",
    )

    ax.set(
        title="C. Deep-water irregular-wave resource",
        xlabel="Significant wave height Hm0 [m]",
        ylabel="Energy period Te [s]",
    )

    # D. Finite-depth and limiting approximations.
    ax = axes[0, 3]

    depths = np.geomspace(0.5, 500.0, 300)

    height = 0.1
    period = 8.0

    exact = wave_power_from_period(height, period, depths)

    deep = deep_water_wave_power(height, period)

    shallow = shallow_water_wave_power(height, depths)

    ax.semilogx(
        depths,
        exact,
        color=BLUE,
        linewidth=2.5,
        label="Finite-depth theory",
    )

    ax.axhline(
        deep,
        color=ORANGE,
        linestyle="--",
        label="Deep-water limit",
    )

    ax.semilogx(
        depths,
        shallow,
        color=GREEN,
        linestyle="--",
        label="Shallow-water limit",
    )

    ax.set(
        title="D. Depth approximation comparison",
        xlabel="Water depth [m]",
        ylabel="Wave power [W/m]",
    )

    ax.legend(fontsize=8)

    # E. Regular versus irregular wave power.
    ax = axes[1, 0]

    heights = np.arange(1.0, 6.0)

    regular = deep_water_wave_power(heights, 8.0) / 1000.0

    irregular = deep_water_irregular_wave_power(heights, 8.0) / 1000.0

    ax.bar(
        heights - 0.18,
        regular,
        width=0.36,
        color=BLUE,
        label="Regular: H, T",
    )

    ax.bar(
        heights + 0.18,
        irregular,
        width=0.36,
        color=ORANGE,
        label="Irregular: Hm0, Te",
    )

    ax.set(
        title="E. Wave-height convention comparison",
        xlabel="Numerical wave height [m]",
        ylabel="Deep-water power [kW/m]",
    )

    ax.legend(fontsize=9)

    # F. Simplified converter power.
    ax = axes[1, 1]

    widths = np.linspace(0.0, 30.0, 200)

    incident = deep_water_irregular_wave_power(2.0, 8.0)

    for efficiency in [0.2, 0.4, 0.6, 0.8]:
        converted = wave_converter_power(
            incident,
            widths,
            efficiency,
        )

        ax.plot(
            widths,
            converted / 1000.0,
            linewidth=2,
            label=f"Efficiency = {efficiency:.0%}",
        )

    ax.set(
        title="F. Illustrative converted power",
        xlabel="Effective capture width [m]",
        ylabel="Converted power [kW]",
    )

    ax.legend(fontsize=8)

    # G. Vertical distribution of mean pressure work.
    ax = axes[1, 2]

    depth = 20.0
    amplitude = 1.0

    z = np.linspace(-depth, 0.0, 500)

    for period in [4.0, 8.0, 12.0]:
        k = solve_wave_number(period, depth)

        omega = dispersion_angular_frequency(k, depth)

        pressure_amplitude = (
            RHO * G * amplitude * np.cosh(k * (z + depth)) / np.cosh(k * depth)
        )

        velocity_amplitude = (
            amplitude * omega * np.cosh(k * (z + depth)) / np.sinh(k * depth)
        )

        mean_work = 0.5 * pressure_amplitude * velocity_amplitude

        ax.plot(
            mean_work / 1000.0,
            z,
            linewidth=2,
            label=f"T = {period:g} s",
        )

    ax.set(
        title="G. Vertical energy flux distribution",
        xlabel="Mean pressure work [kW/m²]",
        ylabel="Vertical coordinate [m]",
    )

    ax.legend(fontsize=9)

    # H. Numerical pressure-work validation.
    ax = axes[1, 3]

    analytical_values = []
    numerical_values = []

    for depth in [5.0, 10.0, 20.0, 50.0]:
        for period in [4.0, 8.0, 12.0]:
            amplitude = 0.1

            k = solve_wave_number(period, depth)

            omega = dispersion_angular_frequency(k, depth)

            actual_period = 2.0 * np.pi / omega

            z = np.linspace(-depth, 0.0, 3001)[:, None]

            t = np.linspace(
                0.0,
                actual_period,
                64,
                endpoint=False,
            )[None, :]

            pressure = wave_dynamic_pressure(amplitude, 0.0, z, t, k, depth)

            u = (
                amplitude
                * omega
                * np.cosh(k * (z + depth))
                / np.sinh(k * depth)
                * np.cos(omega * t)
            )

            numerical = np.trapezoid(
                np.mean(pressure * u, axis=1),
                z[:, 0],
            )

            analytical = wave_power_from_wave_number(2.0 * amplitude, k, depth)

            numerical_values.append(numerical)
            analytical_values.append(analytical)

    analytical_values = np.asarray(analytical_values)

    numerical_values = np.asarray(numerical_values)

    relative_error = np.abs(numerical_values - analytical_values) / analytical_values

    maximum = max(
        analytical_values.max(),
        numerical_values.max(),
    )

    ax.plot(
        [0.0, maximum],
        [0.0, maximum],
        linestyle="--",
        color=NAVY,
        label="Perfect agreement",
    )

    ax.scatter(
        analytical_values,
        numerical_values,
        color=ORANGE,
        s=35,
        label="Numerical integration",
    )

    ax.set(
        title="H. Pressure-work validation",
        xlabel="Analytical energy flux [W/m]",
        ylabel="Numerical energy flux [W/m]",
    )

    ax.legend(fontsize=8)

    for axis in axes.flat:
        axis.grid(True, alpha=0.2)
        axis.title.set_fontweight("bold")

    path = OUTPUT_DIR / "wave_energy_analysis.png"

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Figure was not generated: {path}")

    energy = wave_energy_density(2.0)

    power = wave_power_from_period(2.0, 8.0, 20.0)

    print("Fluidmec | Wave Energy and Power")
    print(f"Mean energy density: {energy:.4f} J/m²")
    print(f"Finite-depth power: {power / 1000:.4f} kW/m")

    print(
        "Maximum relative pressure-work error:",
        f"{relative_error.max():.6e}",
    )

    print(f"Saved: {path}")
    print(f"File size: {path.stat().st_size / 1024**2:.2f} MB")


if __name__ == "__main__":
    main()
