"""Animated offshore jacket hydrodynamic demonstration."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from fluidmec.hydrodynamics import (
    generate_jacket,
    jacket_load_history,
)
from fluidmec.waves import solve_wave_number

OUTPUT = Path("outputs/lesson33")
OUTPUT.mkdir(parents=True, exist_ok=True)

H = 2.0
T = 8.0
DEPTH = 40.0
DIRECTION = 30.0

jacket = generate_jacket(
    DEPTH,
    30.0,
    30.0,
    bays=2,
    bracing="x",
)

time = np.linspace(0, 2 * T, 241)

result = jacket_load_history(
    jacket,
    time=time,
    wave_height=H,
    period=T,
    current_velocity=1.0,
    wave_direction=DIRECTION,
    current_direction=0.0,
    density=1025.0,
    points=33,
)

force = result["total"]["total_force"]
moment = result["total"]["total_moment"]

shear = np.hypot(force[:, 0], force[:, 1])
overturning = np.hypot(moment[:, 0], moment[:, 1])

peak = int(np.argmax(overturning))

k = solve_wave_number(T, DEPTH)
omega = 2 * np.pi / T
beta = np.deg2rad(DIRECTION)

x = np.linspace(-24, 24, 65)
y = np.linspace(-24, 24, 65)
X, Y = np.meshgrid(x, y)

colors = {
    "Columns": "#83B8DB",
    "Horizontals": "#B8C5D1",
    "Diagonals": "#E8A04B",
}

plt.style.use("dark_background")

fig = plt.figure(figsize=(16, 10))
grid = fig.add_gridspec(2, 2, width_ratios=[1.5, 1])

ax = fig.add_subplot(grid[:, 0], projection="3d")
ax_shear = fig.add_subplot(grid[0, 1])
ax_moment = fig.add_subplot(grid[1, 1])

fig.suptitle(
    "FLUIDMEC | Offshore Jacket Hydrodynamics",
    fontsize=20,
    fontweight="bold",
)

ax_shear.plot(time, shear / 1e6, color="#60C5EE")
ax_moment.plot(time, overturning / 1e6, color="#E8A04B")

ax_shear.set_ylabel("Base shear (MN)")
ax_moment.set_ylabel("Overturning moment (MN m)")

for axis in (ax_shear, ax_moment):
    axis.set_xlabel("Time (s)")
    axis.grid(alpha=0.2)

shear_marker = ax_shear.axvline(0, color="white")
moment_marker = ax_moment.axvline(0, color="white")

ax_moment.scatter(
    time[peak],
    overturning[peak] / 1e6,
    color="#FF5959",
    zorder=5,
)

force_scale = 15 / max(
    np.linalg.norm(force, axis=1).max(),
    1.0,
)


def draw_frame(index):
    ax.clear()

    for member in jacket["members"]:
        a = member["start"]
        b = member["end"]

        ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            [a[2], b[2]],
            color=colors[member["group"]],
            linewidth=member["diameter"] * 0.8,
        )

    phase = k * (X * np.cos(beta) + Y * np.sin(beta)) - omega * time[index]

    eta = H / 2 * np.cos(phase)

    ax.plot_surface(
        X,
        Y,
        eta,
        cmap="ocean",
        alpha=0.40,
        linewidth=0,
        antialiased=True,
    )

    ax.plot_surface(
        X,
        Y,
        np.full_like(X, -DEPTH),
        color="#66594A",
        alpha=0.35,
    )

    # Arrow represents global resultant force, not its
    # physical line of action.
    f = force[index] * force_scale

    ax.quiver(
        0,
        0,
        -DEPTH / 2,
        f[0],
        f[1],
        f[2],
        color="#FF5959",
        linewidth=3,
        arrow_length_ratio=0.2,
    )

    ax.set(
        xlim=(-25, 25),
        ylim=(-25, 25),
        zlim=(-DEPTH - 2, 5),
        xlabel="X (m)",
        ylabel="Y (m)",
        zlabel="Z (m)",
    )

    ax.set_box_aspect((50, 50, 45))
    ax.view_init(elev=23, azim=35 + 0.1 * index)

    ax.set_title(
        f"Time: {time[index]:.2f} s\n"
        f"Base shear: {shear[index] / 1e6:.3f} MN | "
        f"Moment: {overturning[index] / 1e6:.3f} MN m"
    )

    shear_marker.set_xdata([time[index], time[index]])
    moment_marker.set_xdata([time[index], time[index]])


draw_frame(peak)

fig.tight_layout()

fig.savefig(
    OUTPUT / "jacket_peak_loading.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    OUTPUT / "jacket_peak_loading.pdf",
    bbox_inches="tight",
)

animation = FuncAnimation(
    fig,
    draw_frame,
    frames=range(0, len(time), 3),
    interval=100,
    repeat=True,
)

animation.save(
    OUTPUT / "jacket_loading.gif",
    writer=PillowWriter(fps=10),
    dpi=100,
)

np.savetxt(
    OUTPUT / "jacket_load_history.csv",
    np.column_stack(
        (
            time,
            force,
            moment,
            shear,
            overturning,
        )
    ),
    delimiter=",",
    header="time_s,Fx_N,Fy_N,Fz_N,Mx_Nm,My_Nm,Mz_Nm,base_shear_N,overturning_Nm",
    comments="",
)

print("Members:", jacket["counts"])
print("Lengths:", jacket["lengths"])
print(f"Peak base shear: {shear.max() / 1e6:.6f} MN")
print(f"Peak overturning: {overturning.max() / 1e6:.6f} MN m")
print(f"Peak overturning time: {time[peak]:.6f} s")
print("Output directory:", OUTPUT.resolve())

plt.close(fig)
