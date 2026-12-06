"""Scientific analysis of two-layer internal gravity waves."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

import fluidmec.buoyancy as b


def main():
    output = Path("outputs/lesson49")
    output.mkdir(parents=True, exist_ok=True)

    h1, h2 = 20.0, 80.0
    r1, r2 = 1000.0, 1025.0
    g = 9.81
    amplitude = 1.0
    args = (h1, h2, r1, r2)

    gp = g * (r2 - r1) / r2

    c0 = b.two_layer_long_wave_speed(*args)

    k0 = 0.025

    omega0 = b.internal_wave_angular_frequency(
        k0, *args
    )

    cp0 = b.internal_wave_phase_velocity(
        k0, *args
    )

    cg0 = b.internal_wave_group_velocity(
        k0, *args
    )

    wavelength = 2 * np.pi / k0
    period = 2 * np.pi / omega0

    x = np.linspace(0, 2 * wavelength, 601)

    eta = b.internal_wave_elevation(
        x, 0, amplitude, k0, omega0
    )

    # Separate long-wave example for layer velocities.
    k_long = 0.0005
    x_long = np.linspace(
        0, 2 * np.pi / k_long, 601
    )

    eta_long = b.internal_wave_elevation(
        x_long, 0, amplitude, k_long, c0 * k_long
    )

    u1, u2 = b.internal_long_wave_velocities(
        eta_long, c0, h1, h2
    )

    transport = h1 * u1 + h2 * u2

    np.testing.assert_allclose(
        transport, 0, atol=1e-12
    )

    k = np.geomspace(1e-5, 1, 401)

    omega = b.internal_wave_angular_frequency(
        k, *args
    )

    cp = b.internal_wave_phase_velocity(
        k, *args
    )

    cg = b.internal_wave_group_velocity(
        k, *args
    )

    energy = b.internal_wave_energy(
        amplitude, r1, r2
    )

    flux = b.internal_wave_energy_flux(
        amplitude, cg, r1, r2
    )

    inverse_k = b.internal_wave_wavenumber(
        omega, *args
    )

    relative_error = np.abs(
        inverse_k - k
    ) / k

    assert np.max(relative_error) < 1e-8

    fig, axes = plt.subplots(
        4, 2,
        figsize=(16, 20),
        constrained_layout=True,
    )

    fig.suptitle(
        "Fluidmec | Internal Gravity Wave Analysis",
        fontsize=21,
        fontweight="bold",
    )

    # A. Internal wave geometry.
    ax = axes[0, 0]

    ax.fill_between(
        x, eta, h1,
        color="#A9D9EE",
        label="Upper layer",
    )

    ax.fill_between(
        x, -h2, eta,
        color="#286A99",
        label="Lower layer",
    )

    ax.plot(x, eta, color="#E4A83C", linewidth=2)
    ax.axhline(0, color="white", linestyle="--")

    ax.set(
        title="A. Two-layer internal wave",
        xlabel="Horizontal position (m)",
        ylabel="Elevation (m)",
        ylim=(-h2, h1),
    )

    ax.legend()

    # B. Depth-ratio dependence.
    ax = axes[0, 1]

    upper = np.linspace(1, 99, 199)

    for difference in [5, 15, 25]:
        reduced = g * difference / (r1 + difference)

        speed = b.internal_long_wave_speed(
            reduced, upper, 100 - upper
        )

        ax.plot(
            upper / 100,
            speed,
            label=f"Density difference {difference} kg/m³",
        )

    ax.axvline(0.5, color="black", linestyle=":")

    ax.set(
        title="B. Boussinesq depth-ratio dependence",
        xlabel="Upper depth / total depth",
        ylabel="Long-wave speed (m/s)",
    )

    ax.legend(fontsize=8)

    # C. Dispersion relation.
    ax = axes[1, 0]

    ax.loglog(k, omega, label="Full-density dispersion")
    ax.loglog(k, c0 * k, "--", label="Long-wave limit")

    ax.loglog(
        k,
        np.sqrt(g * (r2 - r1) * k / (r1 + r2)),
        ":",
        label="Deep-layer limit",
    )

    ax.set(
        title="C. Internal wave dispersion",
        xlabel="Wavenumber (m⁻¹)",
        ylabel="Angular frequency (rad/s)",
    )

    ax.legend()

    # D. Phase and group velocities.
    ax = axes[1, 1]

    ax.semilogx(k, cp, label="Phase velocity")
    ax.semilogx(k, cg, label="Group velocity")
    ax.axhline(c0, linestyle=":", color="black")

    ax.set(
        title="D. Wave propagation velocities",
        xlabel="Wavenumber (m⁻¹)",
        ylabel="Velocity (m/s)",
    )

    ax.legend()

    # E. Long-wave counterflow.
    ax = axes[2, 0]

    ax.plot(
        x_long / 1000,
        u1,
        label="Upper-layer velocity",
    )

    ax.plot(
        x_long / 1000,
        u2,
        label="Lower-layer velocity",
    )

    ax.axhline(0, color="black", linewidth=0.7)

    ax.set(
        title="E. Long-wave baroclinic counterflow",
        xlabel="Horizontal position (km)",
        ylabel="Layer-averaged velocity (m/s)",
    )

    ax.legend()

    # F. Energy transport.
    ax = axes[2, 1]

    amplitudes = np.linspace(0, 2, 201)

    for speed in [0.5, 1.0, cg0]:
        power = b.internal_wave_energy_flux(
            amplitudes, speed, r1, r2
        )

        ax.plot(
            amplitudes,
            power,
            label=f"Group speed {speed:.2f} m/s",
        )

    ax.set(
        title="F. Internal wave energy transport",
        xlabel="Interface amplitude (m)",
        ylabel="Mean energy flux (W/m)",
    )

    ax.legend()

    # G. Continuous stratification.
    ax = axes[3, 0]

    m = np.linspace(-0.2, 0.2, 401)
    n = 0.05

    for kh in [0.01, 0.025, 0.05]:
        frequency = b.continuous_internal_wave_frequency(
            kh, m, n
        )

        ax.plot(
            m, frequency / n,
            label=f"Horizontal k = {kh} m⁻¹",
        )

    ax.set(
        title="G. Continuous stratification dispersion",
        xlabel="Vertical wavenumber (m⁻¹)",
        ylabel="Normalized frequency (ω/N)",
    )

    ax.legend(fontsize=8)

    # H. Inverse dispersion verification.
    ax = axes[3, 1]

    ax.loglog(
        k, inverse_k,
        label="Recovered wavenumber",
    )

    ax.loglog(
        k, k,
        "--",
        label="Exact identity",
    )

    ax.set(
        title="H. Inverse dispersion verification",
        xlabel="Original wavenumber (m⁻¹)",
        ylabel="Recovered wavenumber (m⁻¹)",
    )

    ax.legend()

    for ax in axes.flat:
        ax.grid(alpha=0.2)

    for extension in ["png", "pdf", "svg"]:
        fig.savefig(
            output / f"internal_wave_dashboard.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)

    np.savetxt(
        output / "internal_wave_dispersion.csv",
        np.column_stack([
            k, omega, cp, cg, flux,
        ]),
        delimiter=",",
        header="k_m1,omega_rad_s,cp_m_s,cg_m_s,flux_w_m",
        comments="",
    )

    np.savetxt(
        output / "interface_profile.csv",
        np.column_stack([x, eta]),
        delimiter=",",
        header="position_m,elevation_m",
        comments="",
    )

    np.savetxt(
        output / "long_wave_velocities.csv",
        np.column_stack([
            x_long, eta_long, u1, u2, transport
        ]),
        delimiter=",",
        header="position_m,elevation_m,u1_m_s,u2_m_s,transport_m2_s",
        comments="",
    )

    np.savetxt(
        output / "inverse_dispersion.csv",
        np.column_stack([
            k, inverse_k, relative_error
        ]),
        delimiter=",",
        header="original_k_m1,recovered_k_m1,relative_error",
        comments="",
    )

    # Animation: full-depth geometry and enlarged interface.
    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 7),
        constrained_layout=True,
    )

    tank, detail = axes

    tank.set(
        xlim=(x[0], x[-1]),
        ylim=(-h2, h1),
        ylabel="Elevation (m)",
        title="Full-depth two-layer geometry",
    )

    detail.set(
        xlim=(x[0], x[-1]),
        ylim=(-1.5 * amplitude, 1.5 * amplitude),
        xlabel="Horizontal position (m)",
        ylabel="Interface displacement (m)",
        title="Magnified interfacial motion",
    )

    detail.axhline(0, color="black", linestyle=":")
    detail.grid(alpha=0.2)

    interface, = detail.plot(
        x, eta, linewidth=2.5, color="#D39A3C"
    )

    fills = [
        tank.fill_between(x, eta, h1, color="#A9D9EE"),
        tank.fill_between(x, -h2, eta, color="#286A99"),
    ]

    heading = fig.suptitle("Internal wave propagation")

    times = np.linspace(0, 2 * period, 120, endpoint=False)

    def update(frame):
        displacement = b.internal_wave_elevation(
            x, times[frame], amplitude, k0, omega0
        )

        for artist in fills:
            artist.remove()

        fills[:] = [
            tank.fill_between(
                x, displacement, h1, color="#A9D9EE"
            ),
            tank.fill_between(
                x, -h2, displacement, color="#286A99"
            ),
        ]

        interface.set_ydata(displacement)

        heading.set_text(
            f"Internal wave | t = {times[frame]:.1f} s"
        )

        return interface, heading, *fills

    animation = FuncAnimation(
        fig,
        update,
        frames=len(times),
        interval=80,
        blit=False,
    )

    animation.save(
        output / "internal_wave_propagation.gif",
        writer=PillowWriter(fps=12),
        dpi=100,
    )

    plt.close(fig)

    report = {
        "reduced_gravity_m_s2": float(gp),
        "effective_depth_m": float(
            b.internal_effective_depth(h1, h2)
        ),
        "boussinesq_long_wave_speed_m_s": float(
            b.internal_long_wave_speed(gp, h1, h2)
        ),
        "full_density_long_wave_speed_m_s": float(c0),
        "wavenumber_m1": k0,
        "wavelength_m": float(wavelength),
        "period_s": float(period),
        "angular_frequency_rad_s": float(omega0),
        "phase_velocity_m_s": float(cp0),
        "group_velocity_m_s": float(cg0),
        "mean_energy_j_m2": float(energy),
        "mean_energy_flux_w_m": float(energy * cg0),
        "max_inverse_relative_error": float(
            np.max(relative_error)
        ),
        "max_transport_residual_m2_s": float(
            np.max(np.abs(transport))
        ),
        "verification": "passed",
    }

    (output / "scientific_verification.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print("PASS: Inverse dispersion verification")
    print("PASS: Zero-net-transport identity")
    print("PASS: Dashboard and animation")
    print(f"Outputs: {output.resolve()}")


if __name__ == "__main__":
    main()
