# Offshore Hydrodynamic Visualisation

Fluidmec provides engineering visualisation tools for fixed
offshore jacket structures subjected to regular waves and
prescribed steady currents.

## Installation

```bash
pip install "fluidmec[visualization]"
```

## Quick start

```python
import numpy as np

from fluidmec.hydrodynamics import (
    generate_jacket,
    jacket_load_history,
)

from fluidmec.visualization import (
    plot_jacket_loading,
    plot_hydrodynamic_dashboard,
)

jacket = generate_jacket(
    depth=40,
    base_width=30,
    base_length=30,
)

result = jacket_load_history(
    jacket,
    time=np.linspace(0, 8, 256, endpoint=False),
    wave_height=2,
    period=8,
    current_velocity=1,
    wave_direction=30,
)

fig, ax = plot_jacket_loading(jacket, result)

fig.savefig("jacket_loading.png", dpi=300)
```

## Available functionality

- Three-dimensional jacket geometry.
- Member force magnitude calculations.
- Member overturning moment calculations.
- Structural loading colour maps.
- Member resultant force vectors.
- Global structural load histories.
- Signed structural group contributions.
- Directional loading envelopes.
- Spatial and temporal convergence studies.
- Combined engineering dashboards.
- Animated offshore hydrodynamic loading.

## Physical conventions

| Quantity | Unit |
| --- | --- |
| Length | m |
| Time | s |
| Velocity | m/s |
| Acceleration | m/s² |
| Force | N |
| Moment | N m |
| Density | kg/m³ |
| Wave direction | degrees |
| Phase offset | radians |

The vertical coordinate is positive upwards, with the mean
water surface at z = 0.

Wave direction is measured from positive x towards positive y.

Plots may display forces in kN or MN and moments in MN m.

## Member force magnitude

The resultant member force is

\[
F = \sqrt{F_x^2 + F_y^2 + F_z^2}.
\]

Member loading plots use a fixed colour scale based on the
maximum member force across the supplied time history.

## Overturning moment

The horizontal overturning moment magnitude is

\[
M_{\mathrm{OT}} = \sqrt{M_x^2 + M_y^2}.
\]

Structural group contributions are projected onto the global
horizontal moment direction at the critical loading time.

Negative contributions represent opposing moments.

## Numerical convergence

Spatial quadrature and temporal sampling are varied
independently against a highly resolved numerical reference.

The relative percentage error is

\[
\epsilon_N =
100\frac{|Q_N-Q_{\mathrm{ref}}|}
{|Q_{\mathrm{ref}}|}.
\]

Numerical convergence does not establish experimental accuracy.

## Assumptions and limitations

- Fixed rigid structural members.
- Linear regular-wave kinematics.
- Morison-equation hydrodynamic loading.
- Prescribed steady current interaction.
- No structural deformation or dynamic response.
- No wake shielding or diffraction modelling.
- Force arrows originate at illustrative member midpoints.
- Structural centre lines do not represent cylinder surfaces.
- Directional envelopes depend on angular sampling resolution.
- Closed polar plots assume a complete directional sweep.
- Animations display precomputed numerical results.
- Numerical convergence is not experimental validation.

## API reference

### Numerical data processing

::: fluidmec.visualization.hydrodynamic_data

### Engineering plots

::: fluidmec.visualization.hydrodynamic_plots

### Animation

::: fluidmec.visualization.hydrodynamic_animation
