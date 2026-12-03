
"""Reusable scientific plots for linear regular waves.

Plotting functions return Matplotlib figure and axes
objects. They do not call show(), savefig() or close().

The user owns the returned figure and its lifecycle.
"""

import numpy as np

from fluidmec.waves import (
    breaking_utilisation,
    miche_breaking_steepness,
    recommend_wave_theory,
)

from ._backend import get_pyplot
from .wave_data import (
    RegularWave,
    directional_surface_data,
    particle_orbit_data,
    wave_field_data,
    wave_packet_data,
)

BLUE = "#176B9B"
NAVY = "#15324A"
ORANGE = "#D97732"
GREEN = "#20866C"


def _axes(ax=None, figsize=(12, 6)):
    """Create axes or reuse user-supplied axes."""
    if ax is not None:
        return ax.figure, ax

    plt = get_pyplot()

    return plt.subplots(
        figsize=figsize,
        layout="constrained",
    )


def _style(ax, title, xlabel, ylabel):
    """Apply consistent scientific axis labels."""
    ax.set(
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
    )

    ax.title.set_fontweight("bold")
    ax.grid(alpha=0.15)


def _wave_boundaries(ax, wave, data):
    """Draw reference surface, SWL and seabed."""
    ax.plot(
        data["x"],
        data["eta"],
        color=NAVY,
        linewidth=1.8,
        label="Linear free surface",
    )

    ax.axhline(
        0.0,
        color="grey",
        linestyle="--",
        linewidth=0.8,
    )

    ax.axhline(
        -wave.depth,
        color="#947454",
        linewidth=2.0,
    )

    margin = max(
        wave.amplitude * 1.3,
        wave.depth * 0.03,
    )

    ax.set_ylim(
        -wave.depth * 1.02,
        margin,
    )


def _levels(values, *, signed=False):
    """Generate nondegenerate contour levels."""
    maximum = float(np.max(np.abs(values)))

    if maximum == 0.0:
        maximum = 1.0

    if signed:
        return np.linspace(-maximum, maximum, 41)

    return np.linspace(0.0, maximum, 41)


def plot_surface_elevation(
    wave: RegularWave,
    time: float = 0.0,
    *,
    ax=None,
    wavelengths: float = 2.0,
):
    """Plot linear free-surface elevation.

    Parameters
    ----------
    wave : RegularWave
        Regular-wave configuration.
    time : float
        Evaluation time [s].
    ax : matplotlib.axes.Axes, optional
        Existing axes.
    wavelengths : float
        Horizontal domain length in wavelengths.

    Returns
    -------
    figure, axes
        Matplotlib figure and axes.
    """
    data = wave_field_data(
        wave,
        time,
        wavelengths=wavelengths,
        nx=601,
        nz=2,
    )

    fig, ax = _axes(ax)

    ax.plot(
        data["x"],
        data["eta"],
        color=BLUE,
        linewidth=2.5,
    )

    ax.fill_between(
        data["x"],
        data["eta"],
        -wave.depth,
        color=BLUE,
        alpha=0.15,
    )

    ax.axhline(0.0, color="grey", linestyle="--")
    ax.axhline(-wave.depth, color="#947454")

    _style(
        ax,
        f"Linear wave surface | t = {time:.2f} s",
        "Horizontal position [m]",
        "Elevation [m]",
    )

    return fig, ax


def _vector_field(
    wave,
    time,
    ax,
    wavelengths,
    *,
    acceleration=False,
):
    """Render a velocity or local acceleration field."""
    data = wave_field_data(
        wave,
        time,
        wavelengths=wavelengths,
    )

    fig, ax = _axes(ax)

    if acceleration:
        horizontal = data["ax"]
        vertical = data["az"]
        magnitude = data["acceleration"]
        units = "m/s²"
        title = "Local acceleration field"
    else:
        horizontal = data["u"]
        vertical = data["w"]
        magnitude = data["speed"]
        units = "m/s"
        title = "Velocity field"

    image = ax.contourf(
        data["X"],
        data["Z"],
        magnitude,
        levels=_levels(magnitude),
        cmap="viridis",
    )

    # Subsample the numerical grid for readable arrows.
    selection = (slice(None, None, 8), slice(None, None, 12))

    ax.quiver(
        data["X"][selection],
        data["Z"][selection],
        horizontal[selection],
        vertical[selection],
        color="white",
        angles="xy",
        scale_units="xy",
        scale=(
            max(float(np.max(magnitude)), 1e-12)
            / (0.025 * wave.wavelength)
        ),
        width=0.002,
    )

    fig.colorbar(
        image,
        ax=ax,
        label=f"Magnitude [{units}]",
    )

    _wave_boundaries(ax, wave, data)

    _style(
        ax,
        f"{title} | t = {time:.2f} s",
        "Horizontal position [m]",
        "Vertical position [m]",
    )

    return fig, ax


def plot_velocity_field(
    wave: RegularWave,
    time: float = 0.0,
    *,
    ax=None,
    wavelengths: float = 2.0,
):
    """Plot first-order velocity contours and vectors.

    Velocity magnitude is expressed in m/s.
    Arrow directions represent local velocity vectors.
    Arrow lengths are scaled for visual readability.

    Returns a Matplotlib figure and axes.
    """
    return _vector_field(
        wave, time, ax, wavelengths
    )


def plot_acceleration_field(
    wave: RegularWave,
    time: float = 0.0,
    *,
    ax=None,
    wavelengths: float = 2.0,
):
    """Plot first-order local acceleration vectors.

    Magnitude is expressed in m/s^2.
    Nonlinear convective acceleration is excluded.

    Returns a Matplotlib figure and axes.
    """
    return _vector_field(
        wave,
        time,
        ax,
        wavelengths,
        acceleration=True,
    )


def plot_pressure_field(
    wave: RegularWave,
    time: float = 0.0,
    *,
    component: str = "dynamic",
    ax=None,
    wavelengths: float = 2.0,
):
    """Plot wave pressure contours in kPa.

    Parameters
    ----------
    wave : RegularWave
        Regular-wave configuration.
    time : float
        Evaluation time [s].
    component : {"dynamic", "hydrostatic", "gauge"}
        Pressure component to display.
    ax : matplotlib.axes.Axes, optional
        Existing axes.
    wavelengths : float
        Horizontal domain length in wavelengths.

    Returns
    -------
    figure, axes
        Matplotlib figure and axes.

    Notes
    -----
    Gauge pressure excludes atmospheric pressure.
    Dynamic pressure is a signed perturbation.
    Calculations use the mean water column.
    """
    keys = {
        "dynamic": "dynamic_pressure",
        "hydrostatic": "hydrostatic_pressure",
        "gauge": "gauge_pressure",
    }

    if component not in keys:
        raise ValueError(
            "Component must be dynamic, hydrostatic or gauge."
        )

    data = wave_field_data(
        wave,
        time,
        wavelengths=wavelengths,
    )

    values = data[keys[component]] / 1000.0

    signed = component == "dynamic" or np.min(values) < 0

    fig, ax = _axes(ax)

    image = ax.contourf(
        data["X"],
        data["Z"],
        values,
        levels=_levels(values, signed=signed),
        cmap="RdBu_r" if signed else "viridis",
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Pressure [kPa]",
    )

    _wave_boundaries(ax, wave, data)

    _style(
        ax,
        f"{component.capitalize()} pressure | t = {time:.2f} s",
        "Horizontal position [m]",
        "Vertical position [m]",
    )

    return fig, ax


def plot_particle_orbits(
    wave: RegularWave,
    *,
    ax=None,
    samples: int = 241,
):
    """Plot first-order particle orbital trajectories.

    Trajectories are evaluated over one wave period.
    Mean particle locations span the water column.

    Returns a Matplotlib figure and axes.

    Notes
    -----
    Equal axis scaling preserves orbital geometry.
    No second-order Stokes drift is included.
    """
    from .wave_data import _count

    samples = _count(samples, "Samples", minimum=3)

    fig, ax = _axes(ax)

    times = np.linspace(
        0.0, wave.period, samples
    )

    x_centres = np.linspace(
        0.15 * wave.wavelength,
        0.85 * wave.wavelength,
        5,
    )

    z_centres = np.linspace(
        -0.1 * wave.depth,
        -wave.depth,
        6,
    )

    for x0 in x_centres:
        for z0 in z_centres:
            data = particle_orbit_data(
                wave, x0, z0, times
            )

            ax.plot(
                data["X"],
                data["Z"],
                color=BLUE,
                linewidth=1.3,
            )

            ax.scatter(
                x0, z0,
                s=8,
                color=NAVY,
            )

            ax.scatter(
                data["X"][0],
                data["Z"][0],
                s=18,
                color=ORANGE,
            )

    ax.axhline(0.0, color="grey", linestyle="--")
    ax.axhline(-wave.depth, color="#947454")

    ax.set_aspect("equal", adjustable="box")

    _style(
        ax,
        "First-order particle orbital trajectories",
        "Horizontal position [m]",
        "Vertical position [m]",
    )

    return fig, ax


def plot_directional_surface(
    wave: RegularWave,
    time: float = 0.0,
    *,
    direction_deg: float = 30.0,
    wavelengths: float = 2.0,
    ax=None,
):
    """Plot a three-dimensional directional wave surface.

    Direction is measured counterclockwise from +x
    in degrees. Surface elevation is expressed in metres.

    Returns a Matplotlib figure and 3D axes.

    Notes
    -----
    Vertical visual exaggeration may result from the
    figure aspect ratio. Coordinate labels retain SI units.
    """
    data = directional_surface_data(
        wave,
        time,
        direction_deg=direction_deg,
        wavelengths=wavelengths,
    )

    if ax is None:
        plt = get_pyplot()
        fig = plt.figure(
            figsize=(12, 8),
            layout="constrained",
        )
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

        if not hasattr(ax, "plot_surface"):
            raise ValueError("A 3D axes object is required.")

    surface = ax.plot_surface(
        data["X"],
        data["Y"],
        data["eta"],
        cmap="coolwarm",
        linewidth=0,
        antialiased=True,
        vmin=-max(wave.amplitude, 1e-12),
        vmax=max(wave.amplitude, 1e-12),
    )

    fig.colorbar(
        surface,
        ax=ax,
        shrink=0.65,
        label="Elevation [m]",
    )

    ax.set(
        title=f"Directional wave | β = {direction_deg:g}°",
        xlabel="x [m]",
        ylabel="y [m]",
        zlabel="Elevation [m]",
    )

    ax.view_init(elev=30, azim=-60)

    return fig, ax


def plot_energy_transport(
    wave: RegularWave,
    time: float = 0.0,
    *,
    frequency_fraction: float = 0.05,
    ax=None,
):
    """Plot a two-frequency wave group and its envelope.

    Displays carrier phase velocity and finite-difference
    envelope velocity, together with reference regular-wave
    energy density and flux.

    Returns a Matplotlib figure and axes.
    """
    data = wave_packet_data(
        wave,
        time,
        frequency_fraction=frequency_fraction,
    )

    fig, ax = _axes(ax)

    ax.plot(
        data["x"],
        data["eta"],
        color=BLUE,
        linewidth=1.5,
        label="Superposed waves",
    )

    ax.plot(
        data["x"],
        data["envelope"],
        color=ORANGE,
        linestyle="--",
        label="Modulation envelope",
    )

    ax.plot(
        data["x"],
        -data["envelope"],
        color=ORANGE,
        linestyle="--",
    )

    ax.text(
        0.02,
        0.97,
        (
            f"Carrier speed = {data['phase_velocity']:.3f} m/s\n"
            f"Envelope speed = {data['envelope_velocity']:.3f} m/s\n"
            f"Reference E = {wave.energy_density:.1f} J/m²\n"
            f"Reference P = {wave.energy_flux / 1000:.2f} kW/m"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        bbox={
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "none",
        },
    )

    ax.legend(loc="lower right")

    _style(
        ax,
        f"Dispersive wave group | t = {time:.2f} s",
        "Horizontal position [m]",
        "Elevation [m]",
    )

    return fig, ax


def plot_wave_applicability(
    wave: RegularWave | None = None,
    *,
    ax=None,
    resolution: int = 300,
):
    """Plot heuristic wave theory applicability regions.

    Parameters
    ----------
    wave : RegularWave or None
        Optional wave configuration to mark on the diagram.
    ax : matplotlib.axes.Axes, optional
        Existing axes.
    resolution : int
        Sample count along each dimension.

    Returns
    -------
    figure, axes
        Matplotlib figure and axes.

    Notes
    -----
    Regions follow Fluidmec's configurable screening
    conventions, not experimentally validated universal
    theory boundaries.
    """
    from matplotlib.colors import BoundaryNorm, ListedColormap

    from .wave_data import _count

    resolution = _count(
        resolution, "Resolution", minimum=10
    )

    fig, ax = _axes(ax)

    depths = np.geomspace(0.005, 2.0, resolution)
    steepness = np.geomspace(1e-5, 0.2, resolution)

    D, S = np.meshgrid(depths, steepness)

    labels = [
        "linear_airy_candidate",
        "stokes_candidate",
        "nonlinear_shallow_water_candidate",
        "cnoidal_long_wave_candidate",
        "higher_order_numerical_candidate",
        "breaking_wave_assessment",
    ]

    names = [
        "Airy",
        "Stokes",
        "Nonlinear shallow water",
        "Cnoidal / long wave",
        "Higher-order numerical",
        "Breaking assessment",
    ]

    theory = recommend_wave_theory(S, 1.0, D)

    codes = np.full(theory.shape, -1, dtype=int)

    for index, label in enumerate(labels):
        codes[theory == label] = index

    if np.any(codes < 0):
        raise ValueError(
            "Unknown theory label in applicability data."
        )

    cmap = ListedColormap([
        GREEN,
        "#438CBA",
        "#9BC7E4",
        "#D5B35B",
        ORANGE,
        "#B94343",
    ])

    norm = BoundaryNorm(
        np.arange(-0.5, 6.5),
        cmap.N,
    )

    image = ax.pcolormesh(
        D, S, codes,
        cmap=cmap,
        norm=norm,
        shading="auto",
    )

    bar = fig.colorbar(
        image,
        ax=ax,
        ticks=np.arange(6),
    )

    bar.ax.set_yticklabels(names)

    utilisation = breaking_utilisation(
        S, 1.0, D
    )

    contours = ax.contour(
        D,
        S,
        utilisation,
        levels=[0.8, 1.0],
        colors=["white", "black"],
        linewidths=1.5,
    )

    ax.clabel(
        contours,
        fmt={0.8: "80%", 1.0: "100%"},
        fontsize=8,
    )

    ax.plot(
        depths,
        miche_breaking_steepness(1.0, depths),
        color="black",
        linestyle=":",
        label="Miche limit",
    )

    if wave is not None and wave.wave_height > 0:
        ax.scatter(
            wave.depth / wave.wavelength,
            wave.wave_height / wave.wavelength,
            color="white",
            edgecolor="black",
            marker="*",
            s=180,
            zorder=5,
            label="Selected wave",
        )

    ax.set(
        xscale="log",
        yscale="log",
    )

    ax.legend(loc="lower right")

    _style(
        ax,
        "Wave theory screening — heuristic boundaries",
        "Relative depth h/L [-]",
        "Wave steepness H/L [-]",
    )

    return fig, ax
