# Sediment Transport Visualisation

## Overview

Fluidmec provides reusable scientific plotting and
animation functions for sediment transport analysis.

The visualisation functions use the production
sediment transport and morphodynamic models.

Matplotlib is an optional dependency.

## Installation

Install the visualisation dependencies:

```bash
pip install fluidmec[visualization]
```

## Supported analyses

- Particle settling velocity comparisons.
- Particle drag correlations.
- Critical Shields diagrams.
- Rouse-number sediment regime maps.
- Bedload transport comparisons.
- Vertical Rouse concentration profiles.
- Erosion and deposition distributions.
- Time-dependent bed evolution.
- Three-dimensional morphodynamic surfaces.
- Numerical mass conservation diagnostics.
- Animated bed evolution.
- Integrated sediment dashboards.

## Settling velocity example

```python
import numpy as np
import matplotlib.pyplot as plt

from fluidmec.visualization import (
    plot_settling_velocity,
)

diameter = np.geomspace(1e-5, 1e-2, 300)

fig, ax = plot_settling_velocity(
    diameter,
    particle_density=2650,
    fluid_density=1000,
    kinematic_viscosity=1e-6,
)

fig.savefig(
    "settling_velocity.png",
    dpi=300,
)

plt.show()
```

## Morphodynamic surface example

```python
import numpy as np

from fluidmec.sediment import solve_exner_1d
from fluidmec.visualization import (
    plot_morphodynamic_surface,
)

x = np.arange(100) + 0.5

initial = 0.2 * np.sin(
    2 * np.pi * x / 100
)

result = solve_exner_1d(
    initial,
    1,
    0.4,
    0.012,
    1000,
    100,
)

fig, ax = plot_morphodynamic_surface(
    x, result
)

fig.savefig(
    "morphodynamic_surface.pdf"
)
```

## Animation example

```python
from matplotlib.animation import PillowWriter

from fluidmec.visualization import (
    animate_bed_evolution,
)

fig, animation = animate_bed_evolution(
    x,
    result,
    max_frames=100,
)

animation.save(
    "bed_evolution.gif",
    writer=PillowWriter(fps=12),
)
```

The animation displays selected numerical snapshots.
Playback time does not represent physical time directly.

## Scientific dashboard

Run the integrated example from the project root:

```bash
python examples/sediment_visualization_analysis.py
```

The example generates PNG, PDF, SVG, GIF and CSV
outputs in outputs/lesson44/.

## Scientific conventions

- Dimensional input quantities use SI units.
- Particle diameter is displayed in millimetres
  in the settling velocity comparison.
- Bed elevation is positive upward.
- Net upward sediment exchange is E - D.
- Mass conservation residual is expressed in kg/m
  of channel width.
- Rouse transport regimes are heuristic.
- Stokes and Newton asymptotes may extend beyond
  their physical validity ranges.

## Customisation

Plotting functions return Matplotlib figures and axes.

Individual plotting functions accept existing axes
where appropriate. This supports integration into
custom engineering dashboards.

The functions do not automatically display or save
figures. Users control the output format, resolution
and figure lifecycle.

## Limitations

Visualisation does not independently establish
the physical accuracy of the underlying model.

The morphodynamic surfaces represent one-dimensional
bed evolution over time, not a two-dimensional
horizontal seabed simulation.

The current Exner solver uses a simplified linear
transport closure and prescribed exchange fluxes.

## Plotting API

::: fluidmec.visualization.sediment_plots
    options:
      show_root_heading: true
      show_source: true
      members_order: source

## Animation API

::: fluidmec.visualization.sediment_animation
    options:
      show_root_heading: true
      show_source: true

## References

1. Ferguson, R. I. and Church, M. (2004).
   A simple universal equation for grain settling velocity.
   Journal of Sedimentary Research, 74(6), 933-937.

2. Soulsby, R. (1997).
   Dynamics of Marine Sands. Thomas Telford.

3. Wong, M. and Parker, G. (2006).
   Reanalysis and correction of bed-load relation of
   Meyer-Peter and Muller using their own database.
   Journal of Hydraulic Engineering, 132(11), 1159-1168.

4. Paola, C. and Voller, V. R. (2005).
   A generalized Exner equation for sediment mass balance.
   Journal of Geophysical Research: Earth Surface,
   110, F04014.
