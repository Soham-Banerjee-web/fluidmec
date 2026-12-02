
# Wave Particle Kinematics

The `fluidmec.waves.kinematics` module provides first-order
fluid velocities, accelerations and particle orbital trajectories
for linear progressive gravity waves.

## Coordinate convention

- Horizontal coordinate \(x\) is positive in the propagation direction.
- Vertical coordinate \(z\) is positive upwards.
- Still water level is located at \(z=0\).
- The impermeable seabed is located at \(z=-h\).
- All dimensional inputs and outputs use SI units.

## Governing equations

The linear dispersion relation is

\[
\omega^2 = gk\tanh(kh).
\]

The wave phase is

\[
\theta = kx-\omega t+\theta_0.
\]

### Orbital semi-axes

\[
A_x =
a\frac{\cosh[k(z+h)]}{\sinh(kh)}
\]

\[
A_z =
a\frac{\sinh[k(z+h)]}{\sinh(kh)}
\]

### Particle velocity

\[
u=\omega A_x\cos\theta
\]

\[
w=\omega A_z\sin\theta
\]

### First-order acceleration

\[
a_x=\omega^2 A_x\sin\theta
\]

\[
a_z=-\omega^2 A_z\cos\theta
\]

### Particle displacement

\[
\xi=-A_x\sin\theta
\]

\[
\zeta=A_z\cos\theta
\]

The approximate instantaneous particle coordinates are

\[
x_p=x_0+\xi
\]

\[
z_p=z_0+\zeta.
\]

## Basic usage

```python
from fluidmec.waves import (
    particle_velocity,
    particle_acceleration,
    particle_position,
    solve_wave_number,
)

a = 1.0
T = 8.0
h = 20.0

k = solve_wave_number(T, h)

u, w = particle_velocity(
    a, 10.0, -5.0, 0.0, k, h
)

ax, az = particle_acceleration(
    a, 10.0, -5.0, 0.0, k, h
)

xp, zp = particle_position(
    a, 10.0, -5.0, 0.0, k, h
)
```

## Vectorised depth profiles

```python
import numpy as np

from fluidmec.waves import (
    orbital_velocity_amplitudes,
    solve_wave_number,
)

h = 20.0
k = solve_wave_number(8.0, h)

z = np.linspace(-h, 0.0, 200)

u_max, w_max = orbital_velocity_amplitudes(
    1.0, k, z, h
)
```

## Numerical stability

The module reuses the stable exponential depth factors
implemented in `fluidmec.waves.airy`.

This avoids direct evaluation of overflowing hyperbolic
functions for large dimensionless water depths.

The supported numerical range remains limited by the
floating-point representation of the inputs and intermediate
quantities. Nonfinite calculated results are rejected.

## Assumptions and limitations

- First-order linear Airy wave theory.
- Incompressible, inviscid and irrotational fluid.
- Constant depth and a horizontal impermeable seabed.
- No background current.
- No surface tension.
- No nonlinear convective acceleration.
- No second-order Stokes drift.
- No wave stretching above the mean water level.
- No automatic enforcement of wave-theory applicability.

Particle position is a first-order analytical approximation,
not numerical integration of the full Lagrangian equations.

Returned particle coordinates are not clipped to the mean
water column.

## Validation

The accompanying tests verify:

- Analytical velocity and acceleration equations.
- Impermeable seabed boundary conditions.
- Free-surface kinematic boundary conditions.
- Velocity potential gradients.
- Incompressibility and irrotationality.
- Temporal differentiation of velocity and displacement.
- Elliptical orbital trajectories.
- Deep-water and shallow-water limits.
- NumPy broadcasting and scalar return types.
- Invalid input and numerical overflow handling.

## Visualisation

From the project root:

```bash
python examples/wave_kinematics_example.py
python examples/wave_kinematics_example.py --animate
```

Generated files:

- `outputs/wave_kinematics_analysis.png`
- `outputs/wave_particle_orbits.gif`

## API reference

::: fluidmec.waves.kinematics
    options:
      members: true
      show_root_heading: false
      show_source: true
      filters:
        - "!^_"

## References

Dean, R. G. and Dalrymple, R. A. (1991).
*Water Wave Mechanics for Engineers and Scientists*.
World Scientific.
