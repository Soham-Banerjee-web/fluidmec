"""Animations of numerical sediment morphodynamics."""

import numpy as np

from .sediment_plots import _axes, _bed_history


def animate_bed_evolution(
    position,
    result,
    interval=80,
    max_frames=120,
    ax=None,
):
    """Animate a numerical Exner bed solution.

    Parameters
    ----------
    position : array_like
        Cell-centre positions in metres.
    result : dict
        Output of solve_exner_1d.
    interval : float
        Playback interval in milliseconds.
    max_frames : int
        Maximum number of numerical snapshots.
    ax : matplotlib.axes.Axes, optional
        Existing plotting axes.

    Returns
    -------
    figure, animation
        Matplotlib figure and FuncAnimation object.

    Notes
    -----
    Animation playback time is independent of the
    physical simulation time. Selected numerical
    snapshots are displayed without interpolation.
    """
    x, time, bed = _bed_history(position, result)

    interval = float(interval)

    if not np.isfinite(interval) or interval <= 0:
        raise ValueError("Animation interval must be positive and finite.")

    if (
        isinstance(max_frames, (bool, np.bool_))
        or not isinstance(max_frames, (int, np.integer))
        or max_frames < 2
    ):
        raise ValueError("max_frames must be an integer of at least two.")

    from matplotlib.animation import FuncAnimation

    fig, ax = _axes(ax)

    ax.plot(
        x,
        bed[0],
        linestyle="--",
        color="grey",
        label="Initial bed",
    )

    (line,) = ax.plot(
        x,
        bed[0],
        linewidth=2.5,
        label="Numerical bed",
    )

    lower = float(np.min(bed))
    upper = float(np.max(bed))

    padding = max(
        0.05 * (upper - lower),
        1e-6,
    )

    ax.set_xlim(x[0], x[-1])

    ax.set_ylim(
        lower - padding,
        upper + padding,
    )

    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Bed elevation (m)")

    ax.grid(alpha=0.2)
    ax.legend()

    title = ax.set_title(f"Bed evolution | t = {time[0]:.2f} s")

    frames = np.unique(
        np.linspace(
            0,
            time.size - 1,
            min(max_frames, time.size),
            dtype=int,
        )
    )

    def update(frame):
        line.set_ydata(bed[frame])

        title.set_text(f"Bed evolution | t = {time[frame]:.2f} s")

        return line, title

    animation = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=interval,
        blit=False,
        repeat=True,
    )

    return fig, animation
