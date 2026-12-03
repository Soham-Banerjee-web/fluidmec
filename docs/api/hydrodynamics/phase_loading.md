
# Wave Phase and Time-Dependent Loading

## Overview

The phase loading module extends Fluidmec's member
force and moment calculations to simultaneous
multi-member hydrodynamic load histories.

It supports spatial wave phase differences,
harmonic load combination, periodic peak detection,
temporal refinement and directional load envelopes.

## Coordinate conventions

- Cartesian x and y coordinates are horizontal.
- z is positive upwards.
- The still water level is z = 0.
- Wave directions are measured from +x towards +y.
- Direction inputs are in degrees.
- Wave phases are in radians.
- All physical quantities use SI units.

## Directional wave phase

The wave phase is

$$
\theta =
k(x\cos\beta+y\sin\beta)
-\omega t+\phi_0
$$

The spatial phase difference between two positions is

$$
\Delta\theta =
k(\Delta x\cos\beta+\Delta y\sin\beta)
$$

The signed wave travel delay is

$$
\Delta t=\frac{\Delta\theta}{\omega}
$$

## Harmonic load combination

For harmonic loads with a common angular frequency,

$$
F_j(t)=A_j\cos(\omega t-\phi_j)
$$

the combined complex amplitude is

$$
Z=\sum_j A_j e^{i\phi_j}
$$

The resultant amplitude and phase are obtained
from the magnitude and argument of Z.

For two equal-amplitude harmonic loads,

$$
A_T=2A\left|\cos\frac{\Delta\theta}{2}\right|
$$

This expression does not generally describe
nonlinear Morison drag.

## Simultaneous structural loading

Member force and moment histories are calculated
using wave_current_member_force_moment.

All members are evaluated at common time samples
and about a common global reference point.

$$
\mathbf F_T(t)=\sum_j\mathbf F_j(t)
$$

$$
\mathbf M_T(t)=\sum_j\mathbf M_j(t)
$$

The horizontal base shear and overturning moment
are calculated from the signed vector sums.

## Temporal sampling

One wave period is discretised into N samples:

$$
\Delta t=\frac{T}{N}
$$

The repeated endpoint is excluded.

For sufficiently smooth maxima, sampled peak
underestimation is bounded by a second-order
temporal discretisation relationship.

## Quadratic peak refinement

Three neighbouring samples are used to estimate
a local quadratic maximum.

Periodic neighbours are used at the first and
last samples.

The refinement is an interpolation estimate.

The directional envelope solver re-evaluates the
physical member solver at candidate refined times
and retains the larger physical objective value.

## Directional load envelopes

For a given wave direction,

$$
M_{\mathrm{env}}(\beta)=
\max_t M_{\mathrm{OT}}(t,\beta)
$$

The critical sampled direction is determined by
comparing the directional peak values.

The directional sweep is discrete and does not
guarantee a continuous global maximum.

Vertical force and torsion envelopes use absolute
magnitudes while preserving their signed values.

## Engineering example

```python
from fluidmec.hydrodynamics import (
    directional_load_envelope,
)

members = [
    {
        "name": "A",
        "start": [0, 0, -40],
        "end": [0, 0, 0],
        "diameter": 4,
    },
    {
        "name": "B",
        "start": [30, 0, -40],
        "end": [30, 0, 0],
        "diameter": 4,
    },
]

result = directional_load_envelope(
    members,
    directions=[0, 30, 60, 90],
    wave_height=2,
    period=8,
    depth=40,
    reference=[0, 0, -40],
    current_velocity=1,
    samples=256,
)

print(result["critical"]["overturning"])
```

## Assumptions and limitations

- Regular monochromatic linear waves.
- Prescribed steady currents.
- Fixed straight cylindrical members.
- Mean submerged geometry.
- No wave diffraction or wake shielding.
- No instantaneous wetting and drying.
- No structural dynamic response.
- No irregular-wave spectra.
- No wave-current dispersion coupling.
- No fatigue or structural capacity assessment.

The calculated quantities are time-dependent
applied hydrodynamic loads.

The moving wave surface in the animation is
illustrative; it does not modify the mean
submerged integration limits.

Displayed force vectors are positioned at member
midpoints for visualisation only.

## Numerical verification

Tests include:

- Directional phase and Cartesian projection.
- Signed wave travel delay.
- Analytical harmonic load cancellation.
- Periodic time grids.
- Peak interpolation and periodic boundaries.
- Controlled temporal convergence.
- Independent member summation.
- Horizontal and vertical moment decomposition.
- Two-column inertia cancellation.
- Uniform-current directional envelopes.

## Visualisation

Run the complete engineering example:

```bash
python examples/phase_loading_example.py --animate
```

Results are saved under outputs/lesson32/.

## API reference

::: fluidmec.hydrodynamics.phase_loading

## References

1. Dean and Dalrymple (1991).
   Water Wave Mechanics for Engineers and Scientists.

2. Morison et al. (1950).
   The Force Exerted by Surface Waves on Piles.

3. Sarpkaya (2010).
   Wave Forces on Offshore Structures.
