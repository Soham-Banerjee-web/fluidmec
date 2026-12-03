"""Lesson 29: Three-dimensional member hydrodynamics."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from fluidmec.hydrodynamics import (
    member_unit_vector,
    unit_vector_from_angles,
    vector_morison_force_components,
    vector_morison_force_per_unit_length,
)
from fluidmec.waves import (
    particle_acceleration,
    particle_velocity,
    solve_wave_number,
)

RHO = 1025.0
GRAVITY = 9.81
CD = 1.0
CM = 2.0
DIAMETER = 4.0
HEIGHT = 2.0
PERIOD = 8.0
DEPTH = 40.0
CURRENT = 1.0

BLUE = "#176B9C"
ORANGE = "#D97732"
GREEN = "#16836D"
PURPLE = "#7656A5"
STEEL = "#64788C"


def calculate_flow(x, z, time, k):
    """Calculate local wave-current velocity and acceleration."""
    u, w = particle_velocity(
        amplitude=HEIGHT / 2,
        x=x,
        z=z,
        time=time,
        wave_number=k,
        depth=DEPTH,
        gravity=GRAVITY,
    )

    ax, az = particle_acceleration(
        amplitude=HEIGHT / 2,
        x=x,
        z=z,
        time=time,
        wave_number=k,
        depth=DEPTH,
        gravity=GRAVITY,
    )

    velocity = np.stack(
        (
            u + CURRENT,
            np.zeros_like(u),
            w,
        ),
        axis=-1,
    )

    acceleration = np.stack(
        (
            ax,
            np.zeros_like(ax),
            az,
        ),
        axis=-1,
    )

    return velocity, acceleration


def calculate_force(velocity, acceleration, direction):
    """Evaluate Lesson 29 vector Morison loading."""
    return vector_morison_force_per_unit_length(
        velocity=velocity,
        acceleration=acceleration,
        direction=direction,
        diameter=DIAMETER,
        drag_coefficient=CD,
        inertia_coefficient=CM,
        density=RHO,
    )


def jacket_members():
    """Construct an illustrative 30 m square jacket."""
    corners = [
        (-15, -15),
        (15, -15),
        (15, 15),
        (-15, 15),
    ]

    members = []

    # Four vertical columns.
    for x, y in corners:
        members.append(
            (
                np.array([x, y, -DEPTH]),
                np.array([x, y, 0.0]),
                "column",
            )
        )

    # Horizontal perimeter members at three elevations.
    for z in [-DEPTH, -DEPTH / 2, 0.0]:
        for i in range(4):
            x1, y1 = corners[i]
            x2, y2 = corners[(i + 1) % 4]

            members.append(
                (
                    np.array([x1, y1, z]),
                    np.array([x2, y2, z]),
                    "horizontal",
                )
            )

    # Two levels of illustrative diagonal bracing.
    for lower, upper in [
        (-DEPTH, -DEPTH / 2),
        (-DEPTH / 2, 0.0),
    ]:
        for i in range(4):
            x1, y1 = corners[i]
            x2, y2 = corners[(i + 1) % 4]

            members.append(
                (
                    np.array([x1, y1, lower]),
                    np.array([x2, y2, upper]),
                    "diagonal",
                )
            )

    return members


def plot_jacket(ax, k):
    """Plot geometry and local midpoint force vectors."""
    members = jacket_members()

    colours = {
        "column": STEEL,
        "horizontal": BLUE,
        "diagonal": GREEN,
    }

    widths = {
        "column": 5,
        "horizontal": 3,
        "diagonal": 2,
    }

    positions = []
    forces = []

    snapshot_time = PERIOD / 8

    for start, end, kind in members:
        points = np.stack((start, end))

        ax.plot(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            color=colours[kind],
            linewidth=widths[kind],
        )

        midpoint = (start + end) / 2

        direction = member_unit_vector(start, end)

        velocity, acceleration = calculate_flow(
            midpoint[0],
            midpoint[2],
            snapshot_time,
            k,
        )

        force = calculate_force(velocity, acceleration, direction)

        positions.append(midpoint)
        forces.append(force)

    positions = np.asarray(positions)
    forces = np.asarray(forces)

    # Common arrow scale preserves relative magnitudes.
    peak = np.max(np.linalg.norm(forces, axis=-1))

    scale = 8.0 / max(peak, 1.0)
    arrows = forces * scale

    ax.quiver(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        arrows[:, 0],
        arrows[:, 1],
        arrows[:, 2],
        color=ORANGE,
        normalize=False,
        arrow_length_ratio=0.2,
        linewidth=1.6,
    )

    # Mean water surface.
    xx, yy = np.meshgrid(
        np.linspace(-22, 22, 2),
        np.linspace(-22, 22, 2),
    )

    ax.plot_surface(
        xx,
        yy,
        np.zeros_like(xx),
        color="#70B8DB",
        alpha=0.12,
    )

    handles = [
        Line2D(
            [0],
            [0],
            color=colours[kind],
            linewidth=widths[kind],
            label=kind.capitalize(),
        )
        for kind in colours
    ]

    handles.append(
        Line2D(
            [0],
            [0],
            color=ORANGE,
            linewidth=2,
            label="Local midpoint force",
        )
    )

    ax.legend(handles=handles, fontsize=9)

    ax.set_title("01 | Jacket geometry and local force vectors")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_box_aspect((1, 1, 1.1))
    ax.view_init(elev=22, azim=-55)


def main():
    """Generate the Lesson 29 engineering dashboard."""
    plt.switch_backend("Agg")

    output = Path("outputs/lesson29")
    output.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "figure.facecolor": "#F4F7FA",
        }
    )

    k = solve_wave_number(
        period=PERIOD,
        depth=DEPTH,
        gravity=GRAVITY,
    )

    fig = plt.figure(
        figsize=(24, 17),
        constrained_layout=True,
    )

    grid = fig.add_gridspec(3, 3)

    fig.suptitle(
        "FLUIDMEC | THREE-DIMENSIONAL MEMBER HYDRODYNAMICS\n"
        "Vector Morison Loading and Structural Orientation",
        fontsize=23,
        fontweight="bold",
    )

    # Large 3D structural view.
    ax = fig.add_subplot(
        grid[:2, :2],
        projection="3d",
    )

    plot_jacket(ax, k)

    # Orientation force map.
    ax = fig.add_subplot(grid[0, 2])

    inclination = np.linspace(0, 90, 91)
    azimuth = np.linspace(0, 360, 181)

    aa, ii = np.meshgrid(azimuth, inclination)

    directions = unit_vector_from_angles(ii, aa)

    drag, _, _ = vector_morison_force_components(
        velocity=[2, 0, 0],
        acceleration=[0, 0, 0],
        direction=directions,
        diameter=DIAMETER,
        drag_coefficient=CD,
        inertia_coefficient=CM,
        density=RHO,
    )

    magnitude = np.linalg.norm(drag, axis=-1) / 1000

    contour = ax.contourf(
        aa,
        ii,
        magnitude,
        levels=40,
        cmap="viridis",
    )

    fig.colorbar(
        contour,
        ax=ax,
        label="Drag magnitude (kN/m)",
    )

    ax.set_title("02 | Orientation-dependent drag")
    ax.set_xlabel("Azimuth (degrees)")
    ax.set_ylabel("Inclination (degrees)")

    # Inclination sensitivity.
    ax = fig.add_subplot(grid[1, 2])

    directions = unit_vector_from_angles(inclination)

    force = (
        calculate_force(
            [2, 0, 0],
            [1, 0, 0],
            directions,
        )
        / 1000
    )

    ax.plot(
        inclination,
        force[:, 0],
        color=BLUE,
        label="Horizontal Fx",
    )

    ax.plot(
        inclination,
        force[:, 2],
        color=ORANGE,
        label="Vertical Fz",
    )

    ax.plot(
        inclination,
        np.linalg.norm(force, axis=-1),
        color=GREEN,
        linestyle="--",
        label="Resultant",
    )

    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_title("03 | Inclination sensitivity")
    ax.set_xlabel("Inclination (degrees)")
    ax.set_ylabel("Force (kN/m)")
    ax.legend()

    # Full wave-current time histories.
    time = np.linspace(0, 3 * PERIOD, 1201)

    velocity, acceleration = calculate_flow(
        x=0.0,
        z=-10.0,
        time=time,
        k=k,
    )

    orientations = {
        "Vertical": [0, 0, 1],
        "Horizontal x": [1, 0, 0],
        "Horizontal y": [0, 1, 0],
        "Diagonal 45": unit_vector_from_angles(45),
    }

    palette = [
        BLUE,
        ORANGE,
        GREEN,
        PURPLE,
    ]

    histories = {}

    for name, direction in orientations.items():
        histories[name] = calculate_force(velocity, acceleration, direction) / 1000

    ax = fig.add_subplot(grid[2, 0])

    for (name, force), colour in zip(histories.items(), palette):
        ax.plot(
            time,
            force[:, 0],
            color=colour,
            label=name,
        )

    ax.set_title("04 | Horizontal force history")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Fx (kN/m)")
    ax.legend(fontsize=9)

    ax = fig.add_subplot(grid[2, 1])

    for (name, force), colour in zip(histories.items(), palette):
        ax.plot(
            time,
            force[:, 2],
            color=colour,
            label=name,
        )

    ax.set_title("05 | Vertical force history")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Fz (kN/m)")
    ax.legend(fontsize=9)

    # Compare peak local resultant forces.
    ax = fig.add_subplot(grid[2, 2])

    peaks = [np.max(np.linalg.norm(force, axis=-1)) for force in histories.values()]

    bars = ax.bar(
        list(histories),
        peaks,
        color=palette,
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
    )

    ax.tick_params(
        axis="x",
        labelrotation=15,
    )

    ax.set_title("06 | Peak local resultant force")
    ax.set_ylabel("Force (kN/m)")

    for extension in ("png", "pdf", "svg"):
        filename = output / (f"member_orientation_dashboard.{extension}")

        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"Saved: {filename}")

    plt.close(fig)

    # Export an independent high-resolution 3D view.
    fig = plt.figure(figsize=(13, 12))
    ax = fig.add_subplot(111, projection="3d")

    plot_jacket(ax, k)

    fig.savefig(
        output / "jacket_force_vectors.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nLESSON 29 ENGINEERING SUMMARY")
    print("=" * 55)
    print(f"Wave height: {HEIGHT:.2f} m")
    print(f"Wave period: {PERIOD:.2f} s")
    print(f"Water depth: {DEPTH:.2f} m")
    print(f"Wave number: {k:.8f} 1/m")
    print(f"Current velocity: {CURRENT:.2f} m/s")
    print(f"Cylinder diameter: {DIAMETER:.2f} m")

    for name, peak in zip(histories, peaks):
        print(f"{name:20s}: {peak:10.4f} kN/m")

    print("=" * 55)
    print("Forces are local values per unit member length.")
    print("No distributed structural integration performed.")


if __name__ == "__main__":
    main()
