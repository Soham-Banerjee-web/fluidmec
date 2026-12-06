"""Scientific visualization of fundamental buoyancy scales."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import fluidmec.buoyancy as b


def main():
    output = Path("outputs/lesson46")
    output.mkdir(parents=True, exist_ok=True)

    ambient = 1000.0
    gravity = 9.81

    parcel = np.linspace(950.0, 1050.0, 501)

    anomaly = b.density_anomaly(parcel, ambient)

    gp = b.reduced_gravity(parcel, ambient, gravity)
    signed_b = b.buoyancy(parcel, ambient, gravity)
    atwood = b.atwood_number(parcel, ambient)

    acceleration = b.parcel_buoyancy_acceleration(
        parcel, ambient, gravity
    )

    fig, axes = plt.subplots(
        3, 2, figsize=(14, 15),
        constrained_layout=True,
    )

    fig.suptitle(
        "Fluidmec | Buoyancy-Driven Flow Fundamentals",
        fontsize=20,
        fontweight="bold",
    )

    ax = axes[0, 0]

    ax.plot(anomaly, gp, color="#245A92", linewidth=2.5)
    ax.set(
        title="A. Reduced gravity",
        xlabel="Density anomaly (kg/m³)",
        ylabel="Reduced gravity (m/s²)",
    )

    ax = axes[0, 1]

    ax.plot(
        anomaly, signed_b,
        label="Reference-density buoyancy",
        color="#148B83",
        linewidth=2.5,
    )

    ax.plot(
        anomaly, acceleration,
        "--",
        color="#D08732",
        label="Ideal force/mass acceleration",
    )

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set(
        title="B. Signed buoyancy",
        xlabel="Density anomaly (kg/m³)",
        ylabel="Acceleration scale (m/s²)",
    )

    ax.legend(fontsize=9)

    ax = axes[1, 0]

    ax.plot(
        parcel, atwood,
        color="#7553A6",
        linewidth=2.5,
    )

    ax.set(
        title="C. Atwood number",
        xlabel="Parcel density (kg/m³)",
        ylabel="Atwood number (-)",
    )

    ax = axes[1, 1]

    for volume in [0.005, 0.01, 0.02]:
        force = b.net_buoyancy_force(
            parcel, ambient, volume
        )

        ax.plot(
            anomaly, force,
            label=f"Volume = {volume:.3f} m³",
            linewidth=2,
        )

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set(
        title="D. Net hydrostatic buoyancy force",
        xlabel="Density anomaly (kg/m³)",
        ylabel="Vertical force (N)",
    )

    ax.legend(fontsize=9)

    ax = axes[2, 0]

    gravity_values = np.linspace(0, 0.5, 301)

    for length in [0.1, 0.5, 1.0, 2.0]:
        velocity = b.buoyancy_velocity_scale(
            gravity_values, length
        )

        ax.plot(
            gravity_values, velocity,
            label=f"L = {length:.1f} m",
            linewidth=2,
        )

    ax.set(
        title="E. Buoyancy velocity scaling",
        xlabel="Reduced gravity (m/s²)",
        ylabel="Velocity scale (m/s)",
    )

    ax.legend(fontsize=9)

    ax = axes[2, 1]

    g_grid, u_grid = np.meshgrid(
        np.linspace(0.005, 0.5, 301),
        np.linspace(0, 0.5, 301),
    )

    froude = b.densimetric_froude_number(
        u_grid, g_grid, 0.1
    )

    contour = ax.contourf(
        g_grid,
        u_grid,
        froude,
        levels=np.linspace(0, 5, 31),
        cmap="viridis",
        extend="max",
    )

    critical = ax.contour(
        g_grid,
        u_grid,
        froude,
        levels=[1],
        colors="white",
        linewidths=2,
    )

    ax.clabel(critical, fmt={1: "Fr = 1"})

    fig.colorbar(
        contour, ax=ax,
        label="Densimetric Froude number",
    )

    ax.set(
        title="F. Inertia-buoyancy scaling (L = 0.1 m)",
        xlabel="Reduced gravity (m/s²)",
        ylabel="Flow speed (m/s)",
    )

    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)

    for extension in ["png", "pdf", "svg"]:
        path = output / f"buoyancy_dashboard.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"Saved: {path}")

    plt.close(fig)

    data = np.column_stack([
        parcel,
        anomaly,
        gp,
        signed_b,
        acceleration,
        atwood,
    ])

    np.savetxt(
        output / "density_buoyancy_analysis.csv",
        data,
        delimiter=",",
        header=(
            "parcel_density_kg_m3,"
            "density_anomaly_kg_m3,"
            "reduced_gravity_m_s2,"
            "signed_buoyancy_m_s2,"
            "ideal_acceleration_m_s2,"
            "atwood_number"
        ),
        comments="",
    )

    salt = np.array([30, 90, 400])
    dense = np.array([1001, 1008, 1044])
    light = np.array([998, 998, 999.4])

    observed_time = np.array([16.23, 9.05, 4.63])

    # Illustrative common depth, not confirmed for every run.
    depth = 0.1

    tank_gp = b.reduced_gravity(dense, light)

    tank_velocity = b.buoyancy_velocity_scale(
        tank_gp, depth
    )

    tank_time = b.buoyancy_time_scale(
        tank_gp, depth
    )

    tank_data = np.column_stack([
        salt,
        dense,
        light,
        tank_gp,
        tank_velocity,
        tank_time,
        observed_time,
    ])

    np.savetxt(
        output / "saltwater_tank_analysis.csv",
        tank_data,
        delimiter=",",
        header=(
            "salt_mass_g,"
            "dense_fluid_kg_m3,"
            "ambient_fluid_kg_m3,"
            "reduced_gravity_m_s2,"
            "illustrative_velocity_scale_m_s,"
            "illustrative_time_scale_s,"
            "observed_second_half_time_s"
        ),
        comments="",
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5),
        constrained_layout=True,
    )

    fig.suptitle(
        "Saltwater Tank | Density-Driven Flow Scaling",
        fontsize=17,
        fontweight="bold",
    )

    labels = [f"{mass} g" for mass in salt]

    for ax, values, title, ylabel in zip(
        axes,
        [tank_gp, tank_velocity, observed_time],
        [
            "Reduced gravity",
            "Illustrative velocity scale",
            "Observed second-half travel time",
        ],
        ["m/s²", "m/s", "s"],
    ):
        bars = ax.bar(
            labels, values,
            color=["#86BBD8", "#3985B8", "#1D4E89"],
        )

        ax.bar_label(bars, fmt="%.4g", padding=3)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Added salt mass")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.margins(y=0.15)

    for extension in ["png", "pdf", "svg"]:
        fig.savefig(
            output / f"saltwater_tank_analysis.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)

    print("PASS: Buoyancy visualization completed")
    print(f"Outputs: {output.resolve()}")


if __name__ == "__main__":
    main()
