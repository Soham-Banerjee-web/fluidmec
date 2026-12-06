"""Fluidmec buoyancy scientific visualization dashboard."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter

from fluidmec import visualization as vis
from fluidmec.buoyancy import gravity_currents as gc
from fluidmec.buoyancy import jets
from fluidmec.buoyancy import numerics as num
from fluidmec.buoyancy import plumes as p


def main():
    output = Path("outputs/lesson56")
    output.mkdir(parents=True, exist_ok=True)

    plt.style.use("dark_background")

    fig, axes = plt.subplots(
        3, 4, figsize=(24, 16),
        constrained_layout=True,
    )

    axes = axes.ravel()

    z = np.linspace(0, 20, 300)
    density = 1025 - 0.15 * z
    frequency = np.sqrt(9.81 * 0.15 / 1025)

    vis.plot_density_stratification(
        z, density, ax=axes[0]
    )

    vis.plot_buoyancy_frequency(
        z, np.full_like(z, frequency), ax=axes[1]
    )

    k = np.linspace(0.001, 1, 300)

    vis.plot_internal_wave_dispersion(
        k, 10, 20, 1000, 1025, ax=axes[2]
    )

    x = np.linspace(0, 100, 400)

    vis.plot_internal_wave_interface(
        x, 0, 0.5, 0.1, 0.2, ax=axes[3]
    )

    t = np.linspace(0, 100, 300)

    front_velocity = gc.gravity_current_front_velocity(
        0.2, 0.5
    )

    vis.plot_gravity_current_front(
        t, front_velocity, ax=axes[4]
    )

    h = np.linspace(0.01, 0.99, 300)

    vis.plot_gravity_current_froude(
        h, 1, ax=axes[5]
    )

    distance = np.linspace(1, 30, 300)
    momentum = jets.jet_momentum_flux(0.1, 5)

    vis.plot_jet_centerline_velocity(
        distance, momentum, ax=axes[6]
    )

    r = np.linspace(0, 2, 300)

    vis.plot_jet_radial_velocity(
        r, 2, 0.5, ax=axes[7]
    )

    height = np.linspace(1, 10, 501)
    f = 0.1
    alpha = 0.1

    vis.plot_pure_plume_radius(
        height, alpha, ax=axes[8]
    )

    vis.plot_pure_plume_velocity(
        height, f, alpha, ax=axes[9]
    )

    q = p.pure_plume_volume_flux(height, f, alpha)
    m = p.pure_plume_momentum_flux(height, f, alpha)

    result = num.solve_integral_plume(
        height, q[0], m[0], f, alpha
    )

    axes[10].plot(
        height, q,
        label="Analytical", linewidth=2.5,
    )

    axes[10].plot(
        height, result["volume_flux"],
        "--", label="RK4",
    )

    axes[10].set(
        title="Integral plume verification",
        xlabel="Height (m)",
        ylabel="Volume flux (m3/s)",
    )

    axes[10].legend()

    x = np.linspace(0, 10, 200, endpoint=False)
    dx = x[1] - x[0]

    initial = np.exp(-((x - 3) / 0.5)**2)

    transport = num.solve_buoyancy_advection_diffusion(
        initial,
        velocity=0.5,
        diffusivity=0.005,
        cell_width=dx,
        time_step=0.02,
        n_steps=300,
    )

    axes[11].plot(
        x, transport["buoyancy"][0],
        label="Initial",
    )

    axes[11].plot(
        x, transport["buoyancy"][-1],
        label="Final",
    )

    axes[11].set(
        title="Buoyancy advection-diffusion",
        xlabel="Position (m)",
        ylabel="Buoyancy (m/s2)",
    )

    axes[11].legend()

    for ax in axes:
        ax.grid(alpha=0.2)

    fig.suptitle(
        "FLUIDMEC v0.5.0 | BUOYANCY-DRIVEN FLOWS",
        fontsize=24,
        fontweight="bold",
    )

    for extension in ["png", "pdf", "svg"]:
        path = output / f"buoyancy_dashboard.{extension}"

        fig.savefig(
            path, dpi=300, bbox_inches="tight"
        )

        print("SAVED:", path)

    plt.close(fig)

    # Stratified plume
    stratified = num.solve_integral_plume(
        height,
        q[0],
        m[0],
        f,
        alpha,
        buoyancy_frequency_squared=0.0001,
    )

    fig, _ = vis.plot_integral_plume(stratified)

    fig.savefig(
        output / "stratified_plume.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Transport animation
    fig, animation = vis.animate_buoyancy_transport(
        x, transport, interval=80, max_frames=100
    )

    animation.save(
        output / "buoyancy_transport.gif",
        writer=PillowWriter(fps=12),
        dpi=120,
    )

    plt.close(fig)

    # Export scientific data
    keys = [
        "height",
        "volume_flux",
        "momentum_flux",
        "buoyancy_flux",
        "velocity",
        "radius",
        "buoyancy",
    ]

    for name, data in [
        ("pure_plume", result),
        ("stratified_plume", stratified),
    ]:
        np.savetxt(
            output / f"{name}.csv",
            np.column_stack([data[key] for key in keys]),
            delimiter=",",
            header=",".join(keys),
            comments="",
        )

    np.savetxt(
        output / "buoyancy_transport.csv",
        np.column_stack([
            x,
            transport["buoyancy"][0],
            transport["buoyancy"][-1],
        ]),
        delimiter=",",
        header="position,initial_buoyancy,final_buoyancy",
        comments="",
    )

    inventory = np.asarray(transport["inventory"])

    np.savetxt(
        output / "conservation_history.csv",
        np.column_stack([
            transport["time"],
            inventory,
            inventory - inventory[0],
        ]),
        delimiter=",",
        header="time,inventory,conservation_residual",
        comments="",
    )

    print("PASS: All visualization outputs generated")


if __name__ == "__main__":
    main()
