
# Structural Member Orientation

## Overview

This module extends scalar Morison loading to fixed
three-dimensional circular cylindrical members.

It supports arbitrary member orientations, vector
projections, global force components and broadcast
calculations over multiple members and time samples.

## Coordinate convention

The global coordinate system is right-handed:

- x: longitudinal horizontal direction.
- y: transverse horizontal direction.
- z: vertical direction, positive upwards.

The still water level is z = 0.

Vectors have shape `(..., 3)`, with Cartesian components
stored along the final array axis.

## Member geometry

For endpoints A and B,

$$
\mathbf d=\mathbf r_B-\mathbf r_A
$$

$$
L_m=\|\mathbf d\|
$$

$$
\mathbf e=\frac{\mathbf d}{L_m}
$$

Zero-length structural members are invalid.

## Orientation angles

Inclination is measured above the horizontal xy plane.

Azimuth is measured from positive x towards positive y.

$$
\mathbf e=
\begin{bmatrix}
\cos\theta\cos\alpha\\
\cos\theta\sin\alpha\\
\sin\theta
\end{bmatrix}
$$

Angles are interpreted in degrees by default.

## Vector projection

The axial component of a fluid vector is

$$
\mathbf U_\parallel=
(\mathbf U\cdot\mathbf e)\mathbf e
$$

The normal component is

$$
\mathbf U_\perp=
\mathbf U-(\mathbf U\cdot\mathbf e)\mathbf e
$$

The normal projection matrix is

$$
\mathbf P_\perp=\mathbf I-\mathbf e\mathbf e^T
$$

The same projection is applied to fluid acceleration.

## Vector Morison equation

The normal drag force per unit length is

$$
\mathbf f_D=
\frac12\rho C_D D
\|\mathbf U_\perp\|\mathbf U_\perp
$$

The normal inertia force per unit length is

$$
\mathbf f_I=
\rho C_M\frac{\pi D^2}{4}\mathbf a_\perp
$$

The total force is

$$
\mathbf f=\mathbf f_D+\mathbf f_I
$$

All force components are expressed in N/m of actual
structural member length.

The existing scalar Morison functions are reused
internally to calculate force magnitudes and multipliers.

## Engineering example

```python
from fluidmec.hydrodynamics import (
    unit_vector_from_angles,
    vector_morison_force_components,
)

direction = unit_vector_from_angles(
    inclination=45,
    azimuth=0,
)

drag, inertia, total = vector_morison_force_components(
    velocity=[2.0, 0.0, 0.0],
    acceleration=[1.0, 0.0, 0.0],
    direction=direction,
    diameter=4.0,
    drag_coefficient=1.0,
    inertia_coefficient=2.0,
    density=1025.0,
)

print(total)
```

Expected result in N/m:

```text
[15779.67, 0.0, -15779.67]
```

## Broadcasting

Vector inputs use shape `(..., 3)`.

Physical scalar parameters broadcast against the
leading vector dimensions.

For M members and T time samples, member directions
can be represented by shape `(M, 1, 3)` and velocities
by shape `(T, 3)`.

The resulting force array has shape `(M, T, 3)`.

## Assumptions and limitations

- Fixed circular cylindrical members.
- Cross-flow independence approximation.
- Undisturbed prescribed fluid kinematics.
- User-specified hydrodynamic coefficients.
- No axial skin friction or end-face loading.
- No vortex-induced lift.
- No structural motion or relative acceleration.
- No diffraction or wake-interference modelling.
- No distributed force integration in this module.

Forces are local values per unit actual member length.

The module does not calculate complete structural
base shear or overturning moments.

The coefficients and geometric applicability must
be assessed for each engineering application.

## Verification

The test suite verifies:

- Member geometry and unit vectors.
- Projection orthogonality and reconstruction.
- Projection matrix symmetry and idempotence.
- Scalar Morison compatibility.
- Inclined-member analytical solutions.
- Coordinate rotation invariance.
- Member endpoint reversal invariance.
- Physical scaling and limiting cases.
- Broadcasting and invalid inputs.
- Integration with existing Airy wave kinematics.

## API reference

::: fluidmec.hydrodynamics.orientation

## Visualisation

Run:

```bash
python examples/member_orientation_example.py
```

The dashboard and 3D jacket visualisation are saved
under `outputs/lesson29/`.

The jacket model illustrates local midpoint force
vectors. It is not a distributed structural solver.

## References

1. Morison, J. R., O'Brien, M. P., Johnson, J. W.,
   and Schaaf, S. A. (1950).
   The Force Exerted by Surface Waves on Piles.

2. Sarpkaya, T. (2010).
   Wave Forces on Offshore Structures.

3. DNV-RP-C205.
   Environmental Conditions and Environmental Loads.
