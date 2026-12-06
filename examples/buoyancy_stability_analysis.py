"""Scientific visualization and verification of buoyancy dynamics."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

import fluidmec.buoyancy as b


def main():
    output = Path("outputs/lesson48")
    output.mkdir(parents=True, exist_ok=True)

    rho0 = 1000.0
    gravity = 9.81
    gradient = -0.5
    eta0 = 0.2
    w0 = 0.0

    n2 = b.brunt_vaisala_frequency_squared(
        gradient, rho0, gravity
    )

    n = b.brunt_vaisala_frequency(
        gradient, rho0, gravity
    )

    period = b.buoyancy_oscillation_period(n)

    time = np.linspace(0, 3 * period, 1501)

    eta = b.parcel_displacement(
        time, eta0, w0, n2
    )

    velocity = b.parcel_vertical_velocity(
        time, eta0, w0, n2
    )

    acceleration = b.restoring_acceleration(
        eta, n2
    )

    kinetic = 0.5 * velocity**2
    potential = 0.5 * n2 * eta**2

    energy = b.parcel_specific_energy(
        eta, velocity, n2
    )

    np.testing.assert_allclose(
        energy, energy[0], atol=1e-14
    )

    fig, axes = plt.subplots(
        4, 2,
        figsize=(16, 21),
        constrained_layout=True,
    )

    fig.suptitle(
        "Fluidmec | Buoyancy Oscillations and Flow Stability",
        fontsize=21,
        fontweight="bold",
    )

    # A. Vertical density profiles.
    ax = axes[0, 0]

    z = np.linspace(-10, 0, 201)

    for grad, label in [
        (-0.5, "Stable"),
        (0.0, "Neutral"),
        (0.5, "Unstable"),
    ]:
        rho = b.linear_density_profile(
            z, rho0, grad
        )

        ax.plot(rho, z, label=label, linewidth=2.3)

    ax.set(
        title="A. Density stratification",
        xlabel="Density (kg/m³)",
        ylabel="Elevation (m)",
    )

    ax.legend()

    # B. Frequency and convective growth rate.
    ax = axes[0, 1]

    gradients = np.linspace(-2, 2, 401)

    n2_values = b.brunt_vaisala_frequency_squared(
        gradients, rho0
    )

    stable = gradients <= 0
    unstable = gradients >= 0

    ax.plot(
        gradients[stable],
        np.sqrt(n2_values[stable]),
        label="Buoyancy frequency",
        linewidth=2.5,
    )

    ax.plot(
        gradients[unstable],
        b.convective_growth_rate(n2_values[unstable]),
        label="Convective growth rate",
        linewidth=2.5,
    )

    ax.set(
        title="B. Stratification and characteristic frequency",
        xlabel="Density gradient (kg/m⁴)",
        ylabel="Frequency or growth rate (s⁻¹)",
    )

    ax.legend()

    # C. Compare all three parcel regimes.
    ax = axes[1, 0]

    short_time = np.linspace(0, 30, 301)

    trajectories = []

    for value, label in [
        (n2, "Stable"),
        (0, "Neutral"),
        (-n2, "Unstable"),
    ]:
        trajectory = b.parcel_displacement(
            short_time, eta0, w0, value
        )

        trajectories.append(trajectory)

        ax.plot(
            short_time, trajectory,
            label=label,
            linewidth=2.3,
        )

    ax.axhline(0, color="black", linewidth=0.7)

    ax.set(
        title="C. Stable, neutral and unstable motion",
        xlabel="Time (s)",
        ylabel="Displacement (m)",
    )

    ax.legend()

    # D. Phase-space trajectories.
    ax = axes[1, 1]

    for amplitude in [0.1, 0.2, 0.3]:
        displacement = b.parcel_displacement(
            time, amplitude, 0, n2
        )

        speed = b.parcel_vertical_velocity(
            time, amplitude, 0, n2
        )

        ax.plot(
            displacement,
            speed,
            label=f"Initial displacement {amplitude} m",
        )

    ax.set(
        title="D. Stable oscillator phase space",
        xlabel="Displacement (m)",
        ylabel="Vertical velocity (m/s)",
    )

    ax.legend(fontsize=8)

    # E. Analytical energy exchange.
    ax = axes[2, 0]

    ax.plot(
        time / period, kinetic,
        label="Kinetic energy",
    )

    ax.plot(
        time / period, potential,
        label="Potential energy",
    )

    ax.plot(
        time / period, energy,
        "--",
        label="Total energy",
        linewidth=2,
    )

    ax.set(
        title="E. Analytical energy conservation",
        xlabel="Normalized time (t/T)",
        ylabel="Specific energy (J/kg)",
    )

    ax.legend()

    # F. Richardson screening.
    ax = axes[2, 1]

    shear = np.linspace(0.01, 0.4, 401)

    ri = b.gradient_richardson_number(
        n2, shear
    )

    ax.semilogy(
        shear, ri,
        linewidth=2.5,
        label="Gradient Richardson number",
    )

    ax.axhline(
        0.25,
        linestyle="--",
        color="#C36B43",
        label="Miles-Howard threshold",
    )

    ax.axvline(
        2 * n,
        linestyle=":",
        color="black",
        label="Threshold shear",
    )

    ax.set(
        title="F. Stratification versus shear",
        xlabel="Velocity shear (s⁻¹)",
        ylabel="Gradient Richardson number",
    )

    ax.legend(fontsize=8)

    # G. Numerical convergence.
    ax = axes[3, 0]

    counts = [40, 80, 160, 320, 640]
    timesteps = []
    errors = []

    for count in counts:
        result = b.solve_buoyancy_oscillator(
            eta0, w0, n2, period, count
        )

        exact = eta0 * np.cos(
            n * result["time"]
        )

        error = float(
            np.max(
                np.abs(result["displacement"] - exact)
            )
        )

        timesteps.append(result["time_step"])
        errors.append(error)

    timesteps = np.asarray(timesteps)
    errors = np.asarray(errors)

    orders = (
        np.log(errors[:-1] / errors[1:])
        / np.log(timesteps[:-1] / timesteps[1:])
    )

    np.testing.assert_allclose(
        orders, 2, atol=0.05
    )

    ax.loglog(
        timesteps,
        errors,
        "o-",
        label="Velocity Verlet error",
    )

    ax.loglog(
        timesteps,
        errors[0] * (timesteps / timesteps[0])**2,
        "--",
        label="Second-order reference",
    )

    ax.set(
        title="G. Numerical time-step convergence",
        xlabel="Time step (s)",
        ylabel="Maximum displacement error (m)",
    )

    ax.legend()

    # H. Long-duration numerical energy error.
    ax = axes[3, 1]

    numerical = b.solve_buoyancy_oscillator(
        eta0, w0, n2, 10 * period, 2000
    )

    relative_energy_error = (
        numerical["energy_error"]
        / numerical["specific_energy"][0]
    )

    max_energy_error = float(
        np.max(np.abs(relative_energy_error))
    )

    assert max_energy_error < 0.001

    ax.plot(
        numerical["time"] / period,
        100 * relative_energy_error,
        linewidth=1.2,
    )

    ax.set(
        title="H. Numerical energy error over ten periods",
        xlabel="Normalized time (t/T)",
        ylabel="Relative energy error (%)",
    )

    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)

    for extension in ["png", "pdf", "svg"]:
        fig.savefig(
            output / f"buoyancy_stability_dashboard.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)

    # Scientific data exports.
    np.savetxt(
        output / "analytical_oscillator.csv",
        np.column_stack([
            time,
            eta,
            velocity,
            acceleration,
            kinetic,
            potential,
            energy,
        ]),
        delimiter=",",
        header=(
            "time_s,displacement_m,velocity_m_s,"
            "acceleration_m_s2,kinetic_energy_j_kg,"
            "potential_energy_j_kg,total_energy_j_kg"
        ),
        comments="",
    )

    np.savetxt(
        output / "parcel_regimes.csv",
        np.column_stack([
            short_time, *trajectories
        ]),
        delimiter=",",
        header="time_s,stable_m,neutral_m,unstable_m",
        comments="",
    )

    np.savetxt(
        output / "richardson_screening.csv",
        np.column_stack([shear, ri]),
        delimiter=",",
        header="shear_s1,gradient_richardson_number",
        comments="",
    )

    np.savetxt(
        output / "numerical_convergence.csv",
        np.column_stack([
            counts,
            timesteps,
            errors,
            np.concatenate([[np.nan], orders]),
        ]),
        delimiter=",",
        header="steps,time_step_s,error_m,order",
        comments="",
    )

    np.savetxt(
        output / "numerical_oscillator.csv",
        np.column_stack([
            numerical["time"],
            numerical["displacement"],
            numerical["velocity"],
            numerical["acceleration"],
            numerical["specific_energy"],
            relative_energy_error,
        ]),
        delimiter=",",
        header=(
            "time_s,displacement_m,velocity_m_s,"
            "acceleration_m_s2,energy_j_kg,"
            "relative_energy_error"
        ),
        comments="",
    )

    # Animated fluid parcel and phase-space motion.
    animation_time = np.linspace(0, 2 * period, 160)

    animation_eta = b.parcel_displacement(
        animation_time, eta0, w0, n2
    )

    animation_w = b.parcel_vertical_velocity(
        animation_time, eta0, w0, n2
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(13, 5),
        constrained_layout=True,
    )

    tank, history, phase = axes

    tank_z = np.linspace(-0.4, 0.4, 200)

    tank_density = b.linear_density_profile(
        tank_z, rho0, gradient
    )

    tank.imshow(
        np.repeat(tank_density[:, None], 50, axis=1),
        origin="lower",
        extent=[0, 1, -0.4, 0.4],
        aspect="auto",
        cmap="Blues",
    )

    tank.axhline(
        0, color="white", linestyle="--"
    )

    parcel, = tank.plot(
        [0.5], [eta0],
        "o",
        color="#F2B84B",
        markeredgecolor="black",
        markersize=15,
    )

    tank.set(
        title="Stratified fluid parcel",
        ylabel="Displacement (m)",
        xticks=[],
    )

    history.plot(
        animation_time,
        animation_eta,
        color="#B8C8D8",
    )

    history_line, = history.plot(
        [], [], linewidth=2.5
    )

    history.set(
        title="Vertical oscillation",
        xlabel="Time (s)",
        ylabel="Displacement (m)",
        xlim=(0, 2 * period),
        ylim=(-0.25, 0.25),
    )

    phase.plot(
        animation_eta,
        animation_w,
        color="#B8C8D8",
    )

    phase_point, = phase.plot(
        [], [], "o",
        color="#D39A3C",
        markersize=8,
    )

    phase.set(
        title="Phase-space trajectory",
        xlabel="Displacement (m)",
        ylabel="Velocity (m/s)",
        xlim=(-0.25, 0.25),
        ylim=(-1.25 * n * eta0, 1.25 * n * eta0),
    )

    history.grid(alpha=0.2)
    phase.grid(alpha=0.2)

    heading = fig.suptitle("Buoyancy oscillation")

    def update(frame):
        parcel.set_data(
            [0.5], [animation_eta[frame]]
        )

        history_line.set_data(
            animation_time[:frame + 1],
            animation_eta[:frame + 1],
        )

        phase_point.set_data(
            [animation_eta[frame]],
            [animation_w[frame]],
        )

        heading.set_text(
            f"Buoyancy oscillation | "
            f"t = {animation_time[frame]:.2f} s"
        )

        return parcel, history_line, phase_point, heading

    animation = FuncAnimation(
        fig,
        update,
        frames=len(animation_time),
        interval=80,
        blit=False,
    )

    animation.save(
        output / "buoyancy_oscillation.gif",
        writer=PillowWriter(fps=12),
        dpi=110,
    )

    plt.close(fig)

    report = {
        "frequency_squared_s2": float(n2),
        "frequency_rad_s": float(n),
        "period_s": float(period),
        "initial_energy_j_kg": float(energy[0]),
        "analytical_energy_error_j_kg": float(
            np.max(np.abs(energy - energy[0]))
        ),
        "maximum_relative_numerical_energy_error": (
            max_energy_error
        ),
        "convergence_orders": orders.tolist(),
        "final_convergence_order": float(orders[-1]),
        "richardson_number_at_shear_0_2": float(
            b.gradient_richardson_number(n2, 0.2)
        ),
        "verification": "passed",
    }

    (output / "scientific_verification.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    for count, dt, error in zip(
        counts, timesteps, errors
    ):
        print(
            f"Steps={count:4d} | dt={dt:.6f} s "
            f"| Error={error:.8e} m"
        )

    print(f"Frequency: {n:.8f} rad/s")
    print(f"Period: {period:.6f} s")
    print(f"Final convergence order: {orders[-1]:.6f}")
    print(f"Maximum relative energy error: {max_energy_error:.6e}")
    print("PASS: Analytical energy conservation")
    print("PASS: Second-order numerical convergence")
    print("PASS: Numerical energy error")
    print("PASS: Dashboard and animation")
    print(f"Outputs: {output.resolve()}")


if __name__ == "__main__":
    main()
