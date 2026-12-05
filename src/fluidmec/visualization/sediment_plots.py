"""Scientific visualisation of sediment transport.

Matplotlib is imported lazily so that it remains
an optional dependency of Fluidmec.

Plotting functions return a Matplotlib figure and axes.
No function automatically displays or saves a figure.
"""

import numpy as np

from fluidmec import sediment


def _pyplot():
    """Load the optional plotting backend."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Install Fluidmec with visualization support: "
            "pip install fluidmec[visualization]"
        ) from exc

    return plt


def _vector(value, name, positive=False):
    """Validate a finite one-dimensional numeric array."""
    array = np.asarray(value, dtype=float)

    if array.ndim != 1 or array.size < 2:
        raise ValueError(f"{name} must contain at least two values.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")

    if positive and np.any(array <= 0):
        raise ValueError(f"{name} must be positive.")

    return array


def _coordinate(value, name, positive=False):
    """Validate an increasing plotting coordinate."""
    array = _vector(value, name, positive)

    if np.any(np.diff(array) <= 0):
        raise ValueError(f"{name} must be strictly increasing.")

    return array


def _axes(ax=None, projection=None):
    """Create or reuse Matplotlib axes."""
    if ax is not None:
        if projection == "3d" and ax.name != "3d":
            raise ValueError("Three-dimensional axes required.")

        return ax.figure, ax

    plt = _pyplot()

    fig = plt.figure(
        figsize=(8, 5),
        layout="constrained",
    )

    ax = fig.add_subplot(
        111,
        projection=projection,
    )

    return fig, ax


def _style(ax, xlabel, ylabel, title, legend=False):
    """Apply consistent scientific plot labels."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.grid(
        True,
        alpha=0.18,
        linestyle="--",
    )

    if legend:
        ax.legend()

    return ax


def _bed_history(position, result):
    """Validate numerical morphodynamic solution data."""
    x = _coordinate(position, "position")

    time = _coordinate(result["time"], "time")

    bed = np.asarray(result["bed_elevation"], dtype=float)

    if bed.shape != (time.size, x.size):
        raise ValueError(
            "Bed history must have shape (number of times, number of positions)."
        )

    if not np.all(np.isfinite(bed)):
        raise ValueError("Bed history must be finite.")

    return x, time, bed


def plot_settling_velocity(
    diameter,
    particle_density=2650.0,
    fluid_density=1000.0,
    kinematic_viscosity=1e-6,
    gravity=9.81,
    ax=None,
):
    """Compare settling velocity correlations.

    Diameter is supplied in metres and displayed in mm.
    Stokes and Newton curves are comparison asymptotes;
    extrapolated portions are not validated predictions.
    """
    d = _coordinate(diameter, "diameter", positive=True)

    stokes = sediment.stokes_settling_velocity(
        d,
        particle_density,
        fluid_density,
        kinematic_viscosity,
        gravity=gravity,
    )

    newton = sediment.newton_settling_velocity(
        d,
        particle_density,
        fluid_density,
        gravity=gravity,
    )

    fc = sediment.ferguson_church_settling_velocity(
        d,
        particle_density,
        fluid_density,
        kinematic_viscosity,
        gravity=gravity,
    )

    fig, ax = _axes(ax)

    ax.loglog(
        d * 1000,
        stokes,
        "--",
        label="Stokes asymptote",
    )

    ax.loglog(
        d * 1000,
        newton,
        ":",
        label="Newton asymptote",
    )

    ax.loglog(
        d * 1000,
        fc,
        linewidth=2.5,
        label="Ferguson-Church",
    )

    _style(
        ax,
        "Particle diameter (mm)",
        "Settling velocity (m/s)",
        "Particle settling velocity",
        legend=True,
    )

    return fig, ax


def plot_particle_drag(reynolds_number, ax=None):
    """Compare spherical-particle drag correlations."""
    re = _coordinate(
        reynolds_number,
        "reynolds_number",
        positive=True,
    )

    if np.any(re > 2e5):
        raise ValueError("Reynolds number exceeds the sphere model range.")

    sphere = sediment.sphere_drag_coefficient(re)

    fig, ax = _axes(ax)

    ax.loglog(
        re,
        sphere,
        linewidth=2.5,
        label="Piecewise sphere model",
    )

    ax.loglog(
        re,
        sediment.stokes_drag_coefficient(re),
        "--",
        label="Stokes asymptote",
    )

    valid = re <= 1000

    if np.any(valid):
        ax.loglog(
            re[valid],
            sediment.schiller_naumann_drag_coefficient(re[valid]),
            ":",
            linewidth=2,
            label="Schiller-Naumann",
        )

    _style(
        ax,
        "Particle Reynolds number",
        "Drag coefficient",
        "Particle drag correlations",
        legend=True,
    )

    return fig, ax


def plot_shields_diagram(
    dimensionless_diameter,
    ax=None,
):
    """Plot the critical Shields threshold."""
    dstar = _coordinate(
        dimensionless_diameter,
        "dimensionless_diameter",
        positive=True,
    )

    critical = sediment.critical_shields_parameter(dstar)

    fig, ax = _axes(ax)

    lower = float(np.min(critical)) / 5
    upper = float(np.max(critical)) * 5

    ax.fill_between(
        dstar,
        lower,
        critical,
        alpha=0.15,
        label="Below threshold",
    )

    ax.fill_between(
        dstar,
        critical,
        upper,
        alpha=0.15,
        label="Above threshold",
    )

    ax.loglog(
        dstar,
        critical,
        color="black",
        linewidth=2.5,
        label="Soulsby-Whitehouse",
    )

    ax.set_ylim(lower, upper)

    _style(
        ax,
        "Dimensionless particle diameter",
        "Shields parameter",
        "Incipient sediment motion",
        legend=True,
    )

    return fig, ax


def plot_sediment_regime_map(
    shear_velocity,
    settling_velocity,
    beta=1.0,
    von_karman=0.4,
    ax=None,
):
    """Plot heuristic Rouse-number transport regimes."""
    ustar = _coordinate(
        shear_velocity,
        "shear_velocity",
        positive=True,
    )

    ws = _coordinate(
        settling_velocity,
        "settling_velocity",
    )

    if np.any(ws < 0):
        raise ValueError("Settling velocity must be nonnegative.")

    uu, ww = np.meshgrid(ustar, ws)

    rouse = sediment.rouse_number(
        ww,
        uu,
        beta=beta,
        von_karman=von_karman,
    )

    regimes = sediment.sediment_suspension_regime(rouse)

    names = [
        "strong_suspension",
        "suspension_dominated",
        "mixed_transport",
        "bedload_dominated",
    ]

    labels = [
        "Strong suspension",
        "Suspension dominated",
        "Mixed transport",
        "Bedload dominated",
    ]

    codes = np.full(rouse.shape, -1, dtype=int)

    for i, name in enumerate(names):
        codes[regimes == name] = i

    if np.any(codes < 0):
        raise ValueError("Unrecognised sediment suspension regime.")

    from matplotlib.colors import BoundaryNorm, ListedColormap

    cmap = ListedColormap(
        [
            "#4575B4",
            "#66C2A5",
            "#F6C85F",
            "#D6604D",
        ]
    )

    norm = BoundaryNorm(
        np.arange(-0.5, 4.5, 1),
        cmap.N,
    )

    fig, ax = _axes(ax)

    mesh = ax.pcolormesh(
        ustar,
        ws,
        codes,
        cmap=cmap,
        norm=norm,
        shading="auto",
    )

    colorbar = fig.colorbar(
        mesh,
        ax=ax,
        ticks=np.arange(4),
    )

    colorbar.ax.set_yticklabels(labels)

    _style(
        ax,
        "Shear velocity (m/s)",
        "Settling velocity (m/s)",
        "Rouse sediment regimes",
    )

    return fig, ax


def plot_bedload_transport(shields, ax=None):
    """Compare dimensionless bedload transport models."""
    theta = _coordinate(shields, "shields")

    if np.any(theta < 0):
        raise ValueError("Shields parameter must be nonnegative.")

    mpm = sediment.meyer_peter_muller_transport(theta)

    wp = sediment.wong_parker_transport(theta)

    fig, ax = _axes(ax)

    ax.plot(
        theta,
        mpm,
        linewidth=2.5,
        label="Meyer-Peter-Muller",
    )

    ax.plot(
        theta,
        wp,
        linewidth=2.5,
        label="Wong-Parker",
    )

    ax.axvline(
        0.047,
        linestyle="--",
        alpha=0.6,
        label="MPM threshold",
    )

    ax.axvline(
        0.0495,
        linestyle=":",
        alpha=0.6,
        label="Wong-Parker threshold",
    )

    _style(
        ax,
        "Shields parameter",
        "Dimensionless bedload transport",
        "Bedload model comparison",
        legend=True,
    )

    return fig, ax


def plot_rouse_profiles(
    water_depth,
    reference_elevation,
    reference_concentration,
    rouse_numbers,
    n_points=301,
    ax=None,
):
    """Plot vertical Rouse concentration profiles."""
    numbers = np.atleast_1d(np.asarray(rouse_numbers, dtype=float))

    if (
        numbers.ndim != 1
        or numbers.size == 0
        or not np.all(np.isfinite(numbers))
        or np.any(numbers < 0)
    ):
        raise ValueError("Invalid Rouse numbers.")

    z = sediment.rouse_elevation_grid(
        water_depth,
        reference_elevation,
        n_points=n_points,
    )

    fig, ax = _axes(ax)

    for number in numbers:
        concentration = sediment.rouse_concentration(
            z,
            water_depth,
            reference_elevation,
            reference_concentration,
            number,
        )

        ax.plot(
            concentration,
            z / water_depth,
            linewidth=2,
            label=f"P = {number:g}",
        )

    _style(
        ax,
        "Volumetric concentration",
        "Relative elevation z/h",
        "Rouse concentration profiles",
        legend=True,
    )

    return fig, ax


def plot_sediment_exchange(
    position,
    erosion,
    deposition,
    ax=None,
):
    """Plot erosion, deposition and net upward mass flux.

    Erosion and deposition are nonnegative mass fluxes
    in kg/m2/s. Net upward exchange is E - D.
    """
    x = _coordinate(position, "position")

    e = np.broadcast_to(
        np.asarray(erosion, dtype=float),
        x.shape,
    )

    d = np.broadcast_to(
        np.asarray(deposition, dtype=float),
        x.shape,
    )

    if (
        not np.all(np.isfinite(e))
        or not np.all(np.isfinite(d))
        or np.any(e < 0)
        or np.any(d < 0)
    ):
        raise ValueError("Exchange fluxes must be finite and nonnegative.")

    net = e - d

    fig, ax = _axes(ax)

    ax.plot(
        x,
        e,
        label="Erosion",
        linewidth=2,
    )

    ax.plot(
        x,
        d,
        label="Deposition",
        linewidth=2,
    )

    ax.plot(
        x,
        net,
        color="black",
        linewidth=2,
        label="Net upward exchange",
    )

    ax.fill_between(
        x,
        0,
        net,
        where=net > 0,
        alpha=0.15,
        color="#C65D3B",
    )

    ax.fill_between(
        x,
        0,
        net,
        where=net < 0,
        alpha=0.15,
        color="#2878B5",
    )

    ax.axhline(0, color="grey", linewidth=0.8)

    _style(
        ax,
        "Distance (m)",
        "Mass flux (kg/m2/s)",
        "Bed-water sediment exchange",
        legend=True,
    )

    return fig, ax


def plot_bed_evolution(
    position,
    result,
    n_profiles=5,
    ax=None,
):
    """Plot selected time-dependent bed profiles."""
    x, time, bed = _bed_history(position, result)

    if (
        isinstance(n_profiles, (bool, np.bool_))
        or not isinstance(n_profiles, (int, np.integer))
        or n_profiles < 2
    ):
        raise ValueError("n_profiles must be an integer of at least two.")

    indices = np.unique(
        np.linspace(
            0,
            time.size - 1,
            min(n_profiles, time.size),
            dtype=int,
        )
    )

    fig, ax = _axes(ax)

    for i in indices:
        ax.plot(
            x,
            bed[i],
            linewidth=2,
            label=f"t = {time[i]:.1f} s",
        )

    _style(
        ax,
        "Distance (m)",
        "Bed elevation (m)",
        "Morphodynamic bed evolution",
        legend=True,
    )

    return fig, ax


def plot_morphodynamic_surface(
    position,
    result,
    ax=None,
):
    """Plot the numerical bed as a 3D space-time surface."""
    x, time, bed = _bed_history(position, result)

    xx, tt = np.meshgrid(x, time)

    fig, ax = _axes(ax, projection="3d")

    surface = ax.plot_surface(
        xx,
        tt,
        bed,
        cmap="viridis",
        linewidth=0,
        antialiased=True,
        rcount=min(150, time.size),
        ccount=min(150, x.size),
    )

    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Time (s)")
    ax.set_zlabel("Bed elevation (m)")

    ax.set_title("Morphodynamic space-time surface")

    ax.view_init(elev=28, azim=-125)

    fig.colorbar(
        surface,
        ax=ax,
        shrink=0.65,
        label="Bed elevation (m)",
    )

    return fig, ax


def plot_sediment_conservation(
    result,
    ax=None,
):
    """Plot the Exner solver mass conservation residual."""
    time = _coordinate(result["time"], "time")

    residual = _vector(
        result["mass_residual"],
        "mass_residual",
    )

    if residual.shape != time.shape:
        raise ValueError("Mass residual must match the time array.")

    fig, ax = _axes(ax)

    ax.plot(
        time,
        residual,
        linewidth=1.8,
        label="Mass residual",
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    _style(
        ax,
        "Time (s)",
        "Mass residual (kg/m)",
        "Numerical sediment conservation",
        legend=True,
    )

    return fig, ax


def plot_sediment_dashboard(
    diameter,
    position,
    result,
    particle_density=2650.0,
    fluid_density=1000.0,
    kinematic_viscosity=1e-6,
    water_depth=5.0,
    reference_elevation=0.25,
    reference_concentration=0.001,
):
    """Create an integrated six-panel sediment dashboard."""
    plt = _pyplot()

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(16, 15),
        layout="constrained",
    )

    try:
        plot_settling_velocity(
            diameter,
            particle_density,
            fluid_density,
            kinematic_viscosity,
            ax=axes[0, 0],
        )

        plot_shields_diagram(
            np.geomspace(0.1, 1000, 300),
            ax=axes[0, 1],
        )

        plot_bedload_transport(
            np.linspace(0, 0.5, 300),
            ax=axes[1, 0],
        )

        plot_rouse_profiles(
            water_depth,
            reference_elevation,
            reference_concentration,
            [0.3, 0.8, 1.5, 2.5, 5],
            ax=axes[1, 1],
        )

        plot_bed_evolution(
            position,
            result,
            ax=axes[2, 0],
        )

        plot_sediment_conservation(
            result,
            ax=axes[2, 1],
        )

        fig.suptitle(
            "Fluidmec | Sediment Transport and Morphodynamics",
            fontsize=20,
            fontweight="bold",
        )

    except Exception:
        plt.close(fig)
        raise

    return fig, axes
