
"""Numerical data for regular-wave visualisation.

All dimensional quantities use SI units.

The calculations represent first-order, incompressible,
inviscid, irrotational surface gravity waves over a
horizontal impermeable seabed.

Coordinates use z = 0 at the still-water level and
z = -depth at the seabed.

The numerical functions do not require Matplotlib.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from fluidmec.core._validation import (
    as_float_array,
    validate_non_negative,
    validate_positive,
)
from fluidmec.core.constants import ENGINEERING_GRAVITY
from fluidmec.waves import (
    cosh_depth_factor,
    group_velocity_factor,
    sinh_depth_factor,
    solve_wave_number,
)


def _scalar(value, name, *, positive=False, non_negative=False):
    """Validate a finite scalar configuration value."""
    if positive:
        result = validate_positive(value, name)
    elif non_negative:
        result = validate_non_negative(value, name)
    else:
        result = as_float_array(value, name)

    if result.ndim != 0:
        raise ValueError(f"{name} must be scalar.")

    return float(result)


def _count(value, name, minimum=2):
    """Validate an integer grid or sample count."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(
            f"{name} must be an integer >= {minimum}."
        )

    return int(value)


def _finite_fields(data):
    """Reject nonfinite numerical outputs."""
    for name, value in data.items():
        if not np.all(np.isfinite(value)):
            raise ValueError(
                f"{name} exceeds the supported numerical range."
            )

    return data


@dataclass(frozen=True)
class RegularWave:
    """Configuration for a linear regular gravity wave.

    Parameters
    ----------
    wave_height : float
        Non-negative crest-to-trough wave height [m].
    period : float
        Positive wave period [s].
    depth : float
        Positive still-water depth [m].
    density : float, optional
        Positive fluid density [kg/m^3].
        Defaults to 1025 kg/m^3.
    gravity : float, optional
        Positive gravitational acceleration [m/s^2].
    phase_offset : float, optional
        Initial phase offset [rad].

    Notes
    -----
    Wave number is obtained from linear dispersion.
    The configuration does not enforce small-amplitude
    applicability or guarantee that waves are unbroken.

    Use assess_wave_applicability for preliminary
    physical applicability screening.
    """

    wave_height: float
    period: float
    depth: float
    density: float = 1025.0
    gravity: float = ENGINEERING_GRAVITY
    phase_offset: float = 0.0

    def __post_init__(self):
        """Validate and normalise configuration inputs."""
        values = {
            "wave_height": _scalar(
                self.wave_height,
                "Wave height",
                non_negative=True,
            ),
            "period": _scalar(
                self.period, "Period", positive=True
            ),
            "depth": _scalar(
                self.depth, "Depth", positive=True
            ),
            "density": _scalar(
                self.density, "Density", positive=True
            ),
            "gravity": _scalar(
                self.gravity, "Gravity", positive=True
            ),
            "phase_offset": _scalar(
                self.phase_offset, "Phase offset"
            ),
        }

        for name, value in values.items():
            object.__setattr__(self, name, value)

    @property
    def amplitude(self):
        """Wave amplitude H/2 [m]."""
        return self.wave_height / 2.0

    @cached_property
    def omega(self):
        """Angular frequency 2*pi/T [rad/s]."""
        return _scalar(
            2.0 * np.pi / self.period,
            "Angular frequency",
            positive=True,
        )

    @cached_property
    def wave_number(self):
        """Linear dispersion wave number [rad/m]."""
        return solve_wave_number(
            self.period,
            self.depth,
            self.gravity,
        )

    @cached_property
    def wavelength(self):
        """Wavelength 2*pi/k [m]."""
        return _scalar(
            2.0 * np.pi / self.wave_number,
            "Wavelength",
            positive=True,
        )

    @cached_property
    def phase_velocity(self):
        """Linear phase velocity omega/k [m/s]."""
        return self.omega / self.wave_number

    @cached_property
    def group_velocity(self):
        """Linear group velocity [m/s]."""
        return self.phase_velocity * group_velocity_factor(
            self.wave_number * self.depth
        )

    @cached_property
    def energy_density(self):
        """Mean linear-wave energy per unit area [J/m^2]."""
        with np.errstate(over="ignore", invalid="ignore"):
            energy = (
                np.float64(self.density)
                * self.gravity
                * self.wave_height
                * self.wave_height
                / 8.0
            )

        return _scalar(
            energy, "Energy density", non_negative=True
        )

    @cached_property
    def energy_flux(self):
        """Mean energy flux per unit crest width [W/m]."""
        return _scalar(
            self.energy_density * self.group_velocity,
            "Energy flux",
            non_negative=True,
        )


def wave_field_data(
    wave: RegularWave,
    time: float = 0.0,
    *,
    wavelengths: float = 2.0,
    nx: int = 241,
    nz: int = 81,
) -> dict:
    """Evaluate linear wave fields on a rectangular grid.

    Parameters
    ----------
    wave : RegularWave
        Validated regular-wave configuration.
    time : float, optional
        Evaluation time [s].
    wavelengths : float, optional
        Positive horizontal domain length in wavelengths.
    nx, nz : int, optional
        Horizontal and vertical grid sample counts.

    Returns
    -------
    dict
        x, z : one-dimensional coordinates [m].
        X, Z : two-dimensional mesh coordinates [m].
        eta : surface elevation along x [m].
        u, w : velocity components [m/s].
        speed : velocity magnitude [m/s].
        ax, az : local acceleration components [m/s^2].
        acceleration : acceleration magnitude [m/s^2].
        dynamic_pressure : pressure perturbation [Pa].
        hydrostatic_pressure : hydrostatic gauge pressure [Pa].
        gauge_pressure : total linearised gauge pressure [Pa].

    Notes
    -----
    Field arrays have shape (nz, nx).
    The domain is the mean water column, not the
    instantaneous moving free-surface domain.

    Acceleration is first-order local acceleration;
    nonlinear convective acceleration is excluded.
    """
    time = _scalar(time, "Time")
    wavelengths = _scalar(
        wavelengths, "Domain wavelengths", positive=True
    )
    nx = _count(nx, "nx")
    nz = _count(nz, "nz")

    k = wave.wave_number
    omega = wave.omega
    a = wave.amplitude
    g = wave.gravity

    x = np.linspace(
        0.0, wavelengths * wave.wavelength, nx
    )
    z = np.linspace(-wave.depth, 0.0, nz)

    X, Z = np.meshgrid(x, z)

    theta = k * X - omega * time + wave.phase_offset

    C = cosh_depth_factor(k, Z, wave.depth)
    S = sinh_depth_factor(k, Z, wave.depth)

    velocity_scale = g * a * k / omega
    acceleration_scale = g * a * k

    u = velocity_scale * C * np.cos(theta)
    w = velocity_scale * S * np.sin(theta)

    ax = acceleration_scale * C * np.sin(theta)
    az = -acceleration_scale * S * np.cos(theta)

    pd = wave.density * g * a * C * np.cos(theta)
    ph = -wave.density * g * Z

    eta = a * np.cos(
        k * x - omega * time + wave.phase_offset
    )

    return _finite_fields({
        "x": x,
        "z": z,
        "X": X,
        "Z": Z,
        "eta": eta,
        "u": u,
        "w": w,
        "speed": np.hypot(u, w),
        "ax": ax,
        "az": az,
        "acceleration": np.hypot(ax, az),
        "dynamic_pressure": pd,
        "hydrostatic_pressure": ph,
        "gauge_pressure": ph + pd,
    })


def particle_orbit_data(
    wave: RegularWave,
    x0,
    z0,
    time,
) -> dict:
    """Calculate first-order particle orbital coordinates.

    Parameters
    ----------
    wave : RegularWave
        Regular-wave configuration.
    x0 : array_like
        Mean horizontal particle positions [m].
    z0 : array_like
        Mean vertical positions [m], within [-depth, 0].
    time : array_like
        Evaluation times [s].

    Returns
    -------
    dict
        X, Z : instantaneous particle positions [m].
        xi, zeta : first-order displacements [m].
        horizontal_radius, vertical_radius : orbital
            semi-axis lengths [m].

    Notes
    -----
    Inputs follow standard NumPy broadcasting rules.
    These trajectories are first-order closed orbits.
    Stokes drift and nonlinear particle advection
    are not represented.
    """
    x0 = as_float_array(x0, "Mean x")
    z0 = as_float_array(z0, "Mean z")
    time = as_float_array(time, "Time")

    x0, z0, time = np.broadcast_arrays(
        x0, z0, time
    )

    k = wave.wave_number
    omega = wave.omega

    C = cosh_depth_factor(k, z0, wave.depth)
    S = sinh_depth_factor(k, z0, wave.depth)

    scale = (
        wave.gravity * wave.amplitude * k / omega**2
    )

    A = scale * C
    B = scale * S

    theta = k * x0 - omega * time + wave.phase_offset

    xi = -A * np.sin(theta)
    zeta = B * np.cos(theta)

    return _finite_fields({
        "X": x0 + xi,
        "Z": z0 + zeta,
        "xi": xi,
        "zeta": zeta,
        "horizontal_radius": A,
        "vertical_radius": B,
    })


def directional_surface_data(
    wave: RegularWave,
    time: float = 0.0,
    *,
    direction_deg: float = 0.0,
    wavelengths: float = 2.0,
    nx: int = 121,
    ny: int = 121,
) -> dict:
    """Calculate a directional linear plane-wave surface.

    Parameters
    ----------
    wave : RegularWave
        Regular-wave configuration.
    time : float, optional
        Evaluation time [s].
    direction_deg : float, optional
        Propagation direction measured counterclockwise
        from the positive x-axis [degrees].
    wavelengths : float, optional
        Side length of the square domain in wavelengths.
    nx, ny : int, optional
        Grid sample counts.

    Returns
    -------
    dict
        X, Y : horizontal mesh coordinates [m].
        eta : surface elevation [m].
        kx, ky : directional wave-number components [rad/m].

    Notes
    -----
    This is a directional plane wave, not a nonlinear
    three-dimensional free-surface flow solution.
    """
    time = _scalar(time, "Time")
    direction_deg = _scalar(
        direction_deg, "Direction"
    )
    wavelengths = _scalar(
        wavelengths, "Domain wavelengths", positive=True
    )
    nx = _count(nx, "nx")
    ny = _count(ny, "ny")

    beta = np.deg2rad(direction_deg % 360.0)

    kx = wave.wave_number * np.cos(beta)
    ky = wave.wave_number * np.sin(beta)

    length = wavelengths * wave.wavelength

    x = np.linspace(0.0, length, nx)
    y = np.linspace(0.0, length, ny)

    X, Y = np.meshgrid(x, y)

    theta = (
        kx * X
        + ky * Y
        - wave.omega * time
        + wave.phase_offset
    )

    return _finite_fields({
        "X": X,
        "Y": Y,
        "eta": wave.amplitude * np.cos(theta),
        "kx": kx,
        "ky": ky,
    })


def wave_packet_data(
    wave: RegularWave,
    time: float = 0.0,
    *,
    frequency_fraction: float = 0.05,
    wavelengths: float = 20.0,
    nx: int = 2001,
) -> dict:
    """Calculate a two-frequency dispersive wave group.

    Parameters
    ----------
    wave : RegularWave
        Reference wave configuration.
    time : float, optional
        Evaluation time [s].
    frequency_fraction : float, optional
        Fractional angular-frequency half-separation.
        Must lie strictly between zero and one.
    wavelengths : float, optional
        Domain length in reference wavelengths.
    nx : int, optional
        Horizontal sample count.

    Returns
    -------
    dict
        x : horizontal coordinate [m].
        eta : superposed wave elevation [m].
        envelope : absolute modulation envelope [m].
        envelope_velocity : finite-difference group speed [m/s].
        phase_velocity : carrier phase speed [m/s].
        group_velocity : reference analytical group speed [m/s].
        energy_density : reference wave energy [J/m^2].
        energy_flux : reference wave energy flux [W/m].

    Notes
    -----
    Each component has half the reference amplitude.
    The maximum combined envelope equals the reference
    amplitude.

    The reference energy and flux are for the original
    regular wave, not the mean energy of the two-wave
    superposition.
    """
    time = _scalar(time, "Time")
    fraction = _scalar(
        frequency_fraction,
        "Frequency fraction",
        positive=True,
    )

    if fraction >= 1.0:
        raise ValueError(
            "Frequency fraction must be less than one."
        )

    wavelengths = _scalar(
        wavelengths, "Domain wavelengths", positive=True
    )
    nx = _count(nx, "nx")

    omega1 = wave.omega * (1.0 - fraction)
    omega2 = wave.omega * (1.0 + fraction)

    k1 = solve_wave_number(
        2.0 * np.pi / omega1,
        wave.depth,
        wave.gravity,
    )
    k2 = solve_wave_number(
        2.0 * np.pi / omega2,
        wave.depth,
        wave.gravity,
    )

    delta_k = k2 - k1
    delta_omega = omega2 - omega1

    if delta_k <= 0.0 or delta_omega <= 0.0:
        raise ValueError(
            "Frequency separation is numerically unresolved."
        )

    x = np.linspace(
        0.0, wavelengths * wave.wavelength, nx
    )

    phase1 = k1 * x - omega1 * time + wave.phase_offset
    phase2 = k2 * x - omega2 * time + wave.phase_offset

    eta = (
        wave.amplitude / 2.0
        * (np.cos(phase1) + np.cos(phase2))
    )

    envelope = wave.amplitude * np.abs(
        np.cos(
            (delta_k * x - delta_omega * time) / 2.0
        )
    )

    return _finite_fields({
        "x": x,
        "eta": eta,
        "envelope": envelope,
        "envelope_velocity": delta_omega / delta_k,
        "phase_velocity": (omega1 + omega2) / (k1 + k2),
        "group_velocity": wave.group_velocity,
        "energy_density": wave.energy_density,
        "energy_flux": wave.energy_flux,
    })
