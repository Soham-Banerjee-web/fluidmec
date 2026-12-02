"""Scientific analysis of wave pressure and sensor reconstruction.

Run from the project root:
python examples/wave_pressure_example.py

Generated figures are saved using an absolute project-relative path.
"""

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from fluidmec.waves import (
    dispersion_angular_frequency,
    extract_wave_pressure,
    pressure_response_factor,
    solve_wave_number,
    surface_elevation,
    surface_elevation_from_pressure,
    velocity_potential,
    wave_absolute_pressure,
    wave_dynamic_pressure,
    wave_gauge_pressure,
    wave_height_from_pressure_amplitude,
    wave_hydrostatic_pressure,
    wave_pressure_amplitude,
)

RHO = 1025.0
G = 9.81
PATM = 101325.0

A = 1.0
T = 8.0
H = 20.0

BLUE = "#176B9B"
ORANGE = "#D97732"
GREEN = "#20866C"
NAVY = "#15324A"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def main():
    """Generate wave pressure analysis and reconstruction figures."""
    plt.switch_backend("Agg")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    k = solve_wave_number(T, H, G)

    omega = dispersion_angular_frequency(k, H, G)

    wavelength = 2.0 * np.pi / k
    period = 2.0 * np.pi / omega

    print("Fluidmec | Wave-Induced Dynamic Pressure")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Wave number: {k:.8f} rad/m")
    print(f"Wavelength: {wavelength:.4f} m")

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(24, 13),
        layout="constrained",
    )

    fig.suptitle(
        "FLUIDMEC | WAVE PRESSURE AND SENSOR RECONSTRUCTION\n"
        f"H = {2 * A:.1f} m | T = {T:.1f} s | "
        f"h = {H:.1f} m | L = {wavelength:.2f} m",
        fontsize=22,
        fontweight="bold",
        color=NAVY,
    )

    # A. Wave-induced pressure field.
    ax = axes[0, 0]

    x = np.linspace(0.0, wavelength, 350)
    z = np.linspace(-H, 0.0, 180)

    X, Z = np.meshgrid(x, z)

    pressure = wave_dynamic_pressure(A, X, Z, 0.0, k, H, RHO, G) / 1000.0

    limit = RHO * G * A / 1000.0

    contour = ax.contourf(
        X,
        Z,
        pressure,
        levels=np.linspace(-limit, limit, 41),
        cmap="RdBu_r",
        extend="both",
    )

    ax.plot(
        x,
        surface_elevation(A, x, 0.0, k, omega),
        color=NAVY,
        linewidth=2,
    )

    ax.axhline(0.0, color="grey", linestyle="--")
    ax.axhline(-H, color="#8B7355", linewidth=3)

    fig.colorbar(
        contour,
        ax=ax,
        label="Wave pressure [kPa]",
    )

    ax.set(
        title="A. Wave-induced pressure field",
        xlabel="Horizontal coordinate [m]",
        ylabel="Vertical coordinate [m]",
    )

    # B. Hydrostatic and instantaneous gauge pressure.
    ax = axes[0, 1]

    z_profile = np.linspace(-H, 0.0, 300)

    hydrostatic = wave_hydrostatic_pressure(z_profile, RHO, G) / 1000.0

    crest = wave_gauge_pressure(A, 0.0, z_profile, 0.0, k, H, RHO, G) / 1000.0

    trough = (
        wave_gauge_pressure(
            A,
            0.0,
            z_profile,
            period / 2,
            k,
            H,
            RHO,
            G,
        )
        / 1000.0
    )

    ax.plot(
        hydrostatic,
        z_profile,
        color=NAVY,
        linestyle="--",
        linewidth=2,
        label="Hydrostatic",
    )

    ax.plot(
        crest,
        z_profile,
        color=ORANGE,
        linewidth=2,
        label="Crest phase",
    )

    ax.plot(
        trough,
        z_profile,
        color=BLUE,
        linewidth=2,
        label="Trough phase",
    )

    ax.set(
        title="B. Gauge pressure decomposition",
        xlabel="Gauge pressure [kPa]",
        ylabel="Vertical coordinate [m]",
    )

    ax.legend(fontsize=9)

    # C. Pressure attenuation in different depth regimes.
    ax = axes[0, 2]

    relative_z = np.linspace(-1.0, 0.0, 300)

    for kh in [0.3, 1.5, 3.0, 5.0, 10.0]:
        response = pressure_response_factor(kh / H, relative_z * H, H)

        ax.plot(
            response,
            relative_z,
            linewidth=2,
            label=f"kh = {kh:g}",
        )

    ax.set(
        title="C. Pressure response profiles",
        xlabel="Pressure response factor [-]",
        ylabel="Relative elevation z/h [-]",
    )

    ax.legend(fontsize=9)

    # D. Pressure signals at different sensor depths.
    ax = axes[0, 3]

    times = np.linspace(0.0, 2.0 * period, 800)

    for z_sensor in [-1.0, -5.0, -10.0, -20.0]:
        pressure = wave_dynamic_pressure(
            A,
            0.0,
            z_sensor,
            times,
            k,
            H,
            RHO,
            G,
        )

        ax.plot(
            times,
            pressure / 1000.0,
            linewidth=1.8,
            label=f"z = {z_sensor:g} m",
        )

    ax.set(
        title="D. Submerged pressure signals",
        xlabel="Time [s]",
        ylabel="Wave pressure [kPa]",
    )

    ax.legend(fontsize=9)

    # E. Surface elevation reconstructed from pressure.
    ax = axes[1, 0]

    z_sensor = -10.0

    true_eta = surface_elevation(A, 0.0, times, k, omega)

    measured = wave_absolute_pressure(
        A,
        0.0,
        z_sensor,
        times,
        k,
        H,
        RHO,
        G,
        atmospheric_pressure=PATM,
    )

    # Reproducible synthetic instrument noise.
    rng = np.random.default_rng(21)

    noise_std = 50.0

    noisy_measurement = measured + rng.normal(0.0, noise_std, size=times.shape)

    extracted = extract_wave_pressure(
        noisy_measurement,
        z_sensor,
        RHO,
        G,
        atmospheric_pressure=PATM,
    )

    reconstructed = surface_elevation_from_pressure(extracted, k, z_sensor, H, RHO, G)

    rmse = np.sqrt(np.mean((reconstructed - true_eta) ** 2))

    ax.plot(
        times,
        true_eta,
        color=BLUE,
        linewidth=2.5,
        label="True surface elevation",
    )

    ax.plot(
        times,
        reconstructed,
        color=ORANGE,
        linewidth=1,
        alpha=0.8,
        label="Pressure reconstruction",
    )

    ax.set(
        title=f"E. Reconstruction | RMSE = {rmse:.4f} m",
        xlabel="Time [s]",
        ylabel="Surface elevation [m]",
    )

    ax.legend(fontsize=9)

    # F. Correction gain and rejection threshold.
    ax = axes[1, 1]

    kh_values = np.linspace(0.1, 10.0, 400)

    for relative_depth in [0.25, 0.5, 0.75, 1.0]:
        response = pressure_response_factor(
            kh_values / H,
            -relative_depth * H,
            H,
        )

        gain = 1.0 / response

        ax.semilogy(
            kh_values,
            gain,
            linewidth=2,
            label=f"Sensor depth = {relative_depth:.0%}",
        )

    ax.axhline(
        10.0,
        color=ORANGE,
        linestyle="--",
        label="Default maximum gain",
    )

    ax.set(
        title="F. Pressure correction gain",
        xlabel="Dimensionless depth kh [-]",
        ylabel="Correction gain 1/Kp [-]",
    )

    ax.legend(fontsize=8)

    # G. Theoretical pressure-noise amplification.
    ax = axes[1, 2]

    for relative_depth in [0.25, 0.5, 0.75, 1.0]:
        response = pressure_response_factor(
            kh_values / H,
            -relative_depth * H,
            H,
        )

        elevation_error = noise_std / (RHO * G * response)

        ax.semilogy(
            kh_values,
            elevation_error,
            linewidth=2,
            label=f"Sensor depth = {relative_depth:.0%}",
        )

    ax.set(
        title="G. Amplification of 50 Pa sensor noise",
        xlabel="Dimensionless depth kh [-]",
        ylabel="Elevation noise standard deviation [m]",
    )

    ax.legend(fontsize=8)

    # H. Independent Bernoulli pressure validation.
    ax = axes[1, 3]

    dt = 1e-4

    phi_plus = velocity_potential(A, 0.0, z_sensor, times + dt, k, H, G)

    phi_minus = velocity_potential(A, 0.0, z_sensor, times - dt, k, H, G)

    numerical = -RHO * (phi_plus - phi_minus) / (2.0 * dt)

    analytical = wave_dynamic_pressure(A, 0.0, z_sensor, times, k, H, RHO, G)

    residual = numerical - analytical

    ax.plot(
        times,
        residual,
        color=GREEN,
        linewidth=1.8,
    )

    ax.axhline(
        0.0,
        color="grey",
        linestyle="--",
    )

    ax.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0),
    )

    ax.set(
        title="H. Bernoulli validation residual",
        xlabel="Time [s]",
        ylabel="Numerical - analytical [Pa]",
    )

    for axis in axes.flat:
        axis.grid(True, alpha=0.2)
        axis.title.set_fontweight("bold")

    path = OUTPUT_DIR / "wave_pressure_analysis.png"

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Figure was not generated: {path}")

    kp = pressure_response_factor(k, z_sensor, H)

    pa = wave_pressure_amplitude(A, k, z_sensor, H, RHO, G)

    recovered_height = wave_height_from_pressure_amplitude(pa, k, z_sensor, H, RHO, G)

    print(f"Sensor elevation: {z_sensor:.2f} m")
    print(f"Pressure response: {kp:.6f}")
    print(f"Pressure amplitude: {pa:.3f} Pa")
    print(f"Reconstructed wave height: {recovered_height:.6f} m")
    print(f"Noisy reconstruction RMSE: {rmse:.6f} m")

    print(
        "Maximum Bernoulli residual:",
        f"{np.max(np.abs(residual)):.6e} Pa",
    )

    print(f"Saved: {path}")
    print(f"Size: {path.stat().st_size / 1024**2:.2f} MB")


if __name__ == "__main__":
    main()
