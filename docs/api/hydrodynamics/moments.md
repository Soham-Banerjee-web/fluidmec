
# Base Shear and Overturning Moments

## Overview

The moments module calculates applied hydrodynamic
forces and moments for fixed offshore structural members.

It extends the distributed loading module using
three-dimensional Cartesian moment integration.

## Coordinate system

- x and y are horizontal coordinates.
- z is positive upwards.
- The still water level is z = 0.
- The seabed is z = -h.
- Moments follow the right-hand rule.
- All physical quantities use SI units.

The moment reference must be supplied explicitly
when a seabed reference is required.

## Concentrated force moment

For a force acting at a global position r,

$$
\mathbf M_O=
(\mathbf r-\mathbf r_O)\times\mathbf F
$$

The Cartesian components are

$$
M_x=r_yF_z-r_zF_y
$$

$$
M_y=r_zF_x-r_xF_z
$$

$$
M_z=r_xF_y-r_yF_x
$$

Here the position components are relative to the
moment reference point.

## Distributed loading

The integrated force is

$$
\mathbf F=
\int_{s_a}^{s_b}\mathbf f(s)\,ds
$$

The integrated moment is

$$
\mathbf M_O=
\int_{s_a}^{s_b}
(\mathbf r(s)-\mathbf r_O)
\times\mathbf f(s)\,ds
$$

Actual submerged member length is used.

## Horizontal and vertical contributions

The horizontal-force moment is calculated using

$$
\mathbf F_H=(F_x,F_y,0)
$$

The vertical-force moment is calculated using

$$
\mathbf F_V=(0,0,F_z)
$$

Their signed vector sum equals the total moment.

For loading in the x-z plane,

$$
M_y=r_zF_x-r_xF_z
$$

Vertical hydrodynamic forces on inclined members
can contribute to global overturning.

## Drag and inertia contributions

Morison drag and inertia moments are integrated
separately.

$$
\mathbf M=\mathbf M_D+\mathbf M_I
$$

## Global structural resultants

Horizontal base shear magnitude:

$$
V_b=\sqrt{F_x^2+F_y^2}
$$

Overturning moment magnitude:

$$
M_{OT}=\sqrt{M_x^2+M_y^2}
$$

Vertical-axis torsion:

$$
M_T=M_z
$$

These quantities describe applied hydrodynamic
loading, not structural support reactions.

## Reference transfer

Moments can be transferred between reference points:

$$
\mathbf M_B=
\mathbf M_A+
(\mathbf r_A-\mathbf r_B)\times\mathbf F
$$

## Resultant line of action

The closest central-axis position relative to the
moment reference is

$$
\mathbf r_c=
\frac{\mathbf F\times\mathbf M}
{\|\mathbf F\|^2}
$$

A residual couple parallel to the resultant force
may remain.

The central axis is undefined for zero resultant
force.

## Engineering example

```python
from fluidmec.hydrodynamics import (
    wave_current_member_force_moment,
    base_shear,
    overturning_moment,
)

result = wave_current_member_force_moment(
    start=[0, 0, -40],
    end=[0, 0, 0],
    wave_height=0,
    period=8,
    depth=40,
    time=0,
    diameter=4,
    current_velocity=2,
    reference=[0, 0, -40],
)

print(base_shear(result["total_force"]))
print(overturning_moment(result["total_moment"]))
```

Expected values:

- Base shear: 328000 N.
- Overturning moment: 6560000 N m.

For a linear current profile, specify
current_exponent=1.

The corresponding overturning moment is 3280000 N m.

## Numerical verification

Verification includes:

- Independent Cartesian cross products.
- Reference-point transfer.
- Horizontal and vertical force decomposition.
- Analytical uniform and power-law current loading.
- Polynomial distributed load integration.
- Independent Airy inertia moment integration.
- Consistency with the distributed loading module.
- Endpoint reversal invariance.
- Numerical convergence.
- Multidimensional time arrays.

## Structural load combination

Member force and moment vectors must be summed at
a common time and about a common reference.

Individual peak magnitudes must not be added and
reported as simultaneous global peak loading.

## Assumptions and limitations

- Fixed straight circular cylindrical members.
- Constant diameter and Morison coefficients.
- Linear Airy wave kinematics.
- Prescribed steady currents.
- Mean submerged geometry.
- No diffraction or wake shielding.
- No instantaneous wetting or drying.
- No structural dynamic response.
- No soil-structure interaction.
- No structural stress or buckling calculations.
- No structural design safety factors.

The illustrative jacket example is a hydrodynamic
load calculation, not a structural safety assessment.

## Visualisation

Run:

```bash
python examples/hydrodynamic_moments_example.py
```

Outputs are saved under outputs/lesson31/.

## API reference

::: fluidmec.hydrodynamics.moments

## References

1. Morison et al. (1950).
   The Force Exerted by Surface Waves on Piles.

2. Dean and Dalrymple (1991).
   Water Wave Mechanics for Engineers and Scientists.

3. Sarpkaya (2010).
   Wave Forces on Offshore Structures.
