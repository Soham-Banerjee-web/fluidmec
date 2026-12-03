
# Wave Visualisation

Fluidmec provides reusable scientific visualisation
functions for linear regular surface gravity waves.

## Installation

The numerical data functions require only NumPy.

For plotting and animation support:

```bash
pip install "fluidmec[visualization]"
```

## Regular-wave configuration

```python
from fluidmec.visualization import RegularWave

wave = RegularWave(
    wave_height=2.0,
    period=8.0,
    depth=20.0,
    density=1025.0,
)

print(wave.wavelength)
print(wave.group_velocity)
print(wave.energy_flux)
```

The configuration is immutable. Dispersion and derived
wave quantities are cached when first requested.

## Numerical fields

```python
from fluidmec.visualization import wave_field_data

data = wave_field_data(
    wave,
    time=2.0,
    nx=241,
    nz=81,
)

print(data["u"].shape)
print(data["dynamic_pressure"].max())
```

Field arrays have shape `(nz, nx)`.

All dimensional numerical data use SI units.

## Velocity and acceleration

The linear velocity components are

\[
u=\frac{gak}{\omega}C(z)\cos\theta,
\]

\[
w=\frac{gak}{\omega}S(z)\sin\theta.
\]

Local acceleration is

\[
a_x=gakC(z)\sin\theta,
\]

\[
a_z=-gakS(z)\cos\theta.
\]

Nonlinear convective acceleration is excluded.

## Pressure decomposition

\[
p_d=\rho gaC(z)\cos\theta,
\]

\[
p_h=-\rho gz,
\]

\[
p_g=p_h+p_d.
\]

Numerical pressure data are expressed in Pa.
Pressure plots use kPa.

## Reusable plots

```python
from fluidmec.visualization import (
    plot_velocity_field,
    plot_pressure_field,
)

fig, ax = plot_velocity_field(wave)

fig.savefig(
    "velocity_field.png",
    dpi=300,
    bbox_inches="tight",
)

fig, ax = plot_pressure_field(
    wave,
    component="dynamic",
)
```

Plotting functions return figure and axes objects.
They do not automatically display, save or close figures.

## Existing Matplotlib axes

```python
import matplotlib.pyplot as plt

from fluidmec.visualization import plot_velocity_field

fig, ax = plt.subplots()

plot_velocity_field(wave, ax=ax)
```

## Particle trajectories

```python
import numpy as np

from fluidmec.visualization import particle_orbit_data

time = np.linspace(0, wave.period, 200)

data = particle_orbit_data(
    wave,
    x0=10.0,
    z0=-5.0,
    time=time,
)
```

Particle coordinates represent first-order closed orbits.
Stokes drift is not included.

## Particle animation

```python
from fluidmec.visualization import animate_particle_orbits

fig, animation = animate_particle_orbits(
    wave,
    frames=120,
    fps=20,
)

animation.save(
    "particle_motion.gif",
    writer="pillow",
    fps=20,
    dpi=120,
)
```

The caller must retain the animation object.

## Directional wave surfaces

```python
from fluidmec.visualization import plot_directional_surface

fig, ax = plot_directional_surface(
    wave,
    direction_deg=35.0,
)
```

Direction is measured counterclockwise from the
positive x-axis.

## Wave groups and energy transport

The regular-wave reference energy is

\[
E=\frac18\rho gH^2.
\]

The energy flux per unit crest width is

\[
P=Ec_g.
\]

The wave group visualisation uses two nearby
frequencies and the finite-depth dispersion relation.

## Applicability diagrams

The theory-selection map uses the preliminary
screening rules implemented in Fluidmec's wave
applicability module.

The boundaries are heuristic and do not guarantee
the validity of a particular wave theory.

## Scientific limitations

- First-order linear regular surface gravity waves.
- Incompressible, inviscid and irrotational flow.
- Constant water depth and horizontal seabed.
- No background currents.
- No nonlinear convective acceleration.
- No Stokes drift.
- No breaking-wave or turbulence simulation.
- Pressure and velocity fields use the mean water column.
- Three-dimensional surfaces represent directional
  plane waves, not full three-dimensional CFD.
- Energy values refer to the reference regular wave.

## API reference

::: fluidmec.visualization.wave_data
    options:
      members: true
      show_root_heading: false
      show_source: true
      filters:
        - "!^_"

::: fluidmec.visualization.wave_plots
    options:
      members: true
      show_root_heading: false
      show_source: true
      filters:
        - "!^_"

::: fluidmec.visualization.wave_animation
    options:
      members: true
      show_root_heading: false
      show_source: true
      filters:
        - "!^_"


## Headless rendering

Fluidmec supports non-interactive scientific rendering
using Matplotlib's Agg backend.

### Linux, Docker and cloud servers

```bash
export MPLBACKEND=Agg
```

### Windows PowerShell

```powershell
$env:MPLBACKEND = "Agg"
```

### Python configuration

```python
import matplotlib

matplotlib.use("Agg")

from fluidmec.visualization import (
    RegularWave,
    plot_velocity_field,
)

wave = RegularWave(2.0, 8.0, 20.0)

fig, ax = plot_velocity_field(wave)

fig.savefig("velocity_field.png", dpi=300)
```

The backend should be selected before importing pyplot.

Headless rendering supports PNG, PDF, SVG and GIF
generation without a graphical display server.

Fluidmec does not automatically override the user's
Matplotlib backend.
