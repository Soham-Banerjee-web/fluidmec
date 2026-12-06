"""Scientific visualization of buoyancy-driven flows."""

import numpy as np

from fluidmec.buoyancy import gravity_currents as gc
from fluidmec.buoyancy import internal_waves as iw
from fluidmec.buoyancy import jets, plumes


def _plot(x, y, xlabel, ylabel, title, ax=None):
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 5))
    else:
        fig = ax.figure

    ax.plot(x, y, linewidth=2)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(alpha=0.25)

    return fig, ax


def plot_density_stratification(elevation, density, ax=None):
    """Plot density against vertical elevation."""
    return _plot(
        density,
        elevation,
        "Density (kg/m³)",
        "Elevation (m)",
        "Density stratification",
        ax,
    )


def plot_buoyancy_frequency(elevation, frequency, ax=None):
    """Plot buoyancy frequency against elevation."""
    return _plot(
        frequency,
        elevation,
        "Frequency (rad/s)",
        "Elevation (m)",
        "Buoyancy frequency",
        ax,
    )


def plot_internal_wave_dispersion(
    wavenumber,
    upper_depth,
    lower_depth,
    upper_density,
    lower_density,
    ax=None,
):
    """Plot two-layer internal wave dispersion."""
    omega = iw.internal_wave_angular_frequency(
        wavenumber,
        upper_depth,
        lower_depth,
        upper_density,
        lower_density,
    )

    return _plot(
        wavenumber,
        omega,
        "Wavenumber (m⁻¹)",
        "Frequency (rad/s)",
        "Internal wave dispersion",
        ax,
    )


def plot_internal_wave_interface(
    position,
    time,
    amplitude,
    wavenumber,
    angular_frequency,
    ax=None,
):
    """Plot progressive interfacial displacement."""
    eta = iw.internal_wave_elevation(
        position,
        time,
        amplitude,
        wavenumber,
        angular_frequency,
    )

    return _plot(
        position,
        eta,
        "Position (m)",
        "Interface elevation (m)",
        "Internal wave interface",
        ax,
    )


def plot_gravity_current_front(
    time,
    front_velocity,
    ax=None,
):
    """Plot constant-speed front propagation."""
    x = gc.gravity_current_front_position(time, front_velocity)

    return _plot(
        time,
        x,
        "Time (s)",
        "Front position (m)",
        "Gravity current propagation",
        ax,
    )


def plot_gravity_current_froude(
    current_depth,
    total_depth,
    ax=None,
):
    """Plot Benjamin Froude number."""
    fr = gc.benjamin_froude_number(current_depth, total_depth)

    return _plot(
        np.asarray(current_depth) / total_depth,
        fr,
        "Relative depth",
        "Froude number",
        "Benjamin gravity current model",
        ax,
    )


def plot_jet_centerline_velocity(
    distance,
    momentum_flux,
    decay_coefficient=6.0,
    ax=None,
):
    """Plot empirical round-jet velocity decay."""
    u = jets.jet_centerline_velocity(distance, momentum_flux, decay_coefficient)

    return _plot(
        distance,
        u,
        "Distance (m)",
        "Velocity (m/s)",
        "Turbulent jet velocity decay",
        ax,
    )


def plot_jet_radial_velocity(
    radial_position,
    centerline_velocity,
    width,
    ax=None,
):
    """Plot Gaussian jet velocity profile."""
    u = jets.jet_gaussian_velocity(radial_position, centerline_velocity, width)

    return _plot(
        radial_position,
        u,
        "Radial position (m)",
        "Velocity (m/s)",
        "Gaussian jet profile",
        ax,
    )


def plot_pure_plume_radius(
    height,
    entrainment=0.1,
    ax=None,
):
    """Plot pure plume spreading radius."""
    radius = plumes.pure_plume_radius(height, entrainment)

    return _plot(
        radius,
        height,
        "Radius (m)",
        "Height (m)",
        "Pure plume spreading",
        ax,
    )


def plot_pure_plume_velocity(
    height,
    buoyancy_flux,
    entrainment=0.1,
    ax=None,
):
    """Plot pure plume velocity."""
    velocity = plumes.pure_plume_velocity(height, buoyancy_flux, entrainment)

    return _plot(
        velocity,
        height,
        "Velocity (m/s)",
        "Height (m)",
        "Pure plume velocity",
        ax,
    )


def plot_integral_plume(result):
    """Plot numerical integral plume solution."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 9),
        constrained_layout=True,
    )

    fields = [
        ("volume_flux", "Volume flux (m³/s)"),
        ("momentum_flux", "Momentum flux (m⁴/s²)"),
        ("buoyancy_flux", "Buoyancy flux (m⁴/s³)"),
        ("velocity", "Velocity (m/s)"),
        ("radius", "Radius (m)"),
        ("buoyancy", "Buoyancy (m/s²)"),
    ]

    for ax, (field, label) in zip(axes.flat, fields):
        _plot(
            result[field],
            result["height"],
            label,
            "Height (m)",
            field.replace("_", " ").title(),
            ax,
        )

    return fig, axes


def animate_buoyancy_transport(
    position,
    result,
    interval=80,
    max_frames=120,
):
    """Animate numerical buoyancy transport."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    x = np.asarray(position)
    history = np.asarray(result["buoyancy"])
    time = np.asarray(result["time"])

    if history.ndim != 2 or history.shape[1] != x.size:
        raise ValueError("Position and solution shapes differ.")

    if max_frames < 2:
        raise ValueError("At least two frames are required.")

    fig, ax = plt.subplots(figsize=(10, 5))

    (line,) = ax.plot(x, history[0], linewidth=2)

    lower = float(np.min(history))
    upper = float(np.max(history))
    margin = max(0.05 * (upper - lower), 1e-9)

    ax.set(
        xlabel="Position (m)",
        ylabel="Buoyancy (m/s²)",
        ylim=(lower - margin, upper + margin),
    )

    ax.grid(alpha=0.25)

    frames = np.linspace(
        0,
        len(time) - 1,
        min(max_frames, len(time)),
        dtype=int,
    )

    def update(index):
        line.set_ydata(history[index])
        ax.set_title(f"Buoyancy transport: t = {time[index]:.2f} s")

        return (line,)

    animation = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=interval,
        blit=False,
    )

    return fig, animation
