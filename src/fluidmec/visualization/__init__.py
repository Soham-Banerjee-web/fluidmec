"""Scientific visualisation utilities for Fluidmec.

Numerical data functions require only NumPy.
Plotting and animation functions require the optional
visualization dependency group.
"""

from .hydrodynamic_animation import animate_jacket_loading
from .hydrodynamic_data import (
    hydrodynamic_convergence_data,
    member_force_magnitudes,
    member_moment_magnitudes,
)
from .hydrodynamic_plots import (
    plot_directional_envelope,
    plot_group_contributions,
    plot_hydrodynamic_dashboard,
    plot_jacket_geometry,
    plot_jacket_loading,
    plot_load_convergence,
    plot_member_force_vectors,
    plot_structure_load_history,
)
from .wave_animation import animate_particle_orbits
from .wave_data import (
    RegularWave,
    directional_surface_data,
    particle_orbit_data,
    wave_field_data,
    wave_packet_data,
)
from .wave_plots import (
    plot_acceleration_field,
    plot_directional_surface,
    plot_energy_transport,
    plot_particle_orbits,
    plot_pressure_field,
    plot_surface_elevation,
    plot_velocity_field,
    plot_wave_applicability,
)

__all__ = [
    "RegularWave",
    "animate_particle_orbits",
    "directional_surface_data",
    "particle_orbit_data",
    "plot_acceleration_field",
    "plot_directional_surface",
    "plot_energy_transport",
    "plot_particle_orbits",
    "plot_pressure_field",
    "plot_surface_elevation",
    "plot_velocity_field",
    "plot_wave_applicability",
    "wave_field_data",
    "wave_packet_data",
    "animate_jacket_loading",
    "hydrodynamic_convergence_data",
    "member_force_magnitudes",
    "member_moment_magnitudes",
    "plot_directional_envelope",
    "plot_group_contributions",
    "plot_hydrodynamic_dashboard",
    "plot_jacket_geometry",
    "plot_jacket_loading",
    "plot_load_convergence",
    "plot_member_force_vectors",
    "plot_structure_load_history",
]
