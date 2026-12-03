
# Wave–Current Interaction

## Overview

The wave-current module provides engineering calculations
for combined wave and prescribed steady-current loading
on fixed circular cylindrical members.

All calculations use SI units and support NumPy-compatible
array inputs where applicable.

## Governing equations

### Combined velocity

$$
u = U_c + u_w
$$

where $U_c$ is the signed steady-current velocity and
$u_w$ is the horizontal wave-induced velocity.

For a regular linear wave,

$$
u_w = U_m \cos(kx-\omega t)
$$

### Local acceleration

For a prescribed steady current,

$$
\frac{\partial U_c}{\partial t}=0
$$

Therefore, within the local-acceleration approximation,

$$
a_x=\frac{\partial u_w}{\partial t}
$$

### Combined Morison loading

$$
f_D=\frac{1}{2}\rho C_D D
(U_c+u_w)|U_c+u_w|
$$

$$
f_I=\rho C_M\frac{\pi D^2}{4}a_x
$$

$$
f=f_D+f_I
$$

All force components are expressed in N/m.

### Current-to-wave velocity ratio

$$
R_c=\frac{U_c}{U_m}
$$

The wave velocity amplitude must be positive when
evaluating this ratio.

### Peak absolute drag amplification

For constant drag coefficient and positive wave amplitude,

$$
A_D=(1+|R_c|)^2
$$

This expression describes drag amplification, not
total Morison force amplification.

### Prescribed power-law current profile

$$
U_c(z)=U_s\left(\frac{z+h}{h}\right)^p
$$

where:

- $U_s$ is the signed surface current velocity.
- $h$ is the water depth.
- $z$ is elevation relative to still water level.
- $p$ is a positive empirical exponent.

The profile is evaluated within the mean water column.

## Parameters and units

| Parameter | Description | Unit |
|---|---|---|
| H | Wave height | m |
| T | Wave period | s |
| h | Water depth | m |
| z | Vertical elevation | m |
| D | Cylinder diameter | m |
| k | Wave number | 1/m |
| Uc | Current velocity | m/s |
| Um | Wave velocity amplitude | m/s |
| rho | Fluid density | kg/m³ |
| Cd | Drag coefficient | Dimensionless |
| Cm | Inertia coefficient | Dimensionless |
| fD | Drag per unit length | N/m |
| fI | Inertia per unit length | N/m |

## Engineering example

```python
from fluidmec.hydrodynamics import morison_force_components

wave_velocity = 2.0
current_velocity = 1.0

drag, inertia, total = morison_force_components(
    velocity=wave_velocity + current_velocity,
    acceleration=0.0,
    diameter=4.0,
    drag_coefficient=1.0,
    inertia_coefficient=2.0,
    density=1025.0,
)

print(drag)
print(inertia)
print(total)
```

Expected results:

- Drag: 18450 N/m
- Inertia: 0 N/m
- Total: 18450 N/m

## Assumptions and limitations

- Fixed circular cylindrical members.
- Collinear horizontal wave and current velocities.
- Linear Airy wave kinematics.
- Prescribed steady currents.
- Still-water wave dispersion.
- Constant specified hydrodynamic coefficients.
- Local wave acceleration approximation.
- Mean water column coordinate convention.
- No wake shielding or structural interaction.
- No diffraction or wave blocking calculations.
- No current-induced modification of wave dispersion.
- No full material-acceleration calculation.

The power-law profile is an empirical approximation,
not a turbulent boundary-layer solution.

The module is intended for engineering analysis and
preliminary calculations. Application-specific
validation is required for design use.

## Verification

The test suite includes analytical comparisons,
limiting cases, numerical consistency, broadcasting
and invalid-input checks.

Small absolute tolerances are used in force comparisons
to accommodate numerical dispersion-solver errors near
force zero crossings.

## API reference

::: fluidmec.hydrodynamics.wave_current

## Visualisation

Run the engineering dashboard example:

```bash
python examples/wave_current_example.py
```

The generated dashboard is saved in `outputs/lesson28/`.

## References

1. Morison, J. R., O'Brien, M. P., Johnson, J. W.,
   and Schaaf, S. A. (1950).
   The Force Exerted by Surface Waves on Piles.

2. Dean, R. G., and Dalrymple, R. A. (1991).
   Water Wave Mechanics for Engineers and Scientists.

3. Sarpkaya, T. (2010).
   Wave Forces on Offshore Structures.
