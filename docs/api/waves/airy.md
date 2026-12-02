# Linear Airy Wave Theory

The Airy module implements first-order, finite-depth
surface gravity wave fields.

## Coordinate convention

- x: horizontal position, positive in the direction
  of propagation.
- z: vertical position, positive upwards.
- z = 0: still-water level.
- z = -h: horizontal impermeable seabed.
- t: time in seconds.

All dimensional quantities use SI units.

## Governing equations

For incompressible, irrotational flow, the velocity
potential satisfies Laplace's equation:

\[
\frac{\partial^2\phi}{\partial x^2}
+
\frac{\partial^2\phi}{\partial z^2}=0
\]

### Wave phase

\[
\theta=kx-\omega t+\theta_0
\]

### Surface elevation

\[
\eta=a\cos\theta
\]

where wave amplitude is half the wave height.

### Dispersion relation

\[
\omega^2=gk\tanh(kh)
\]

The period-based functions reuse the existing
Fluidmec dispersion solver.

### Velocity potential

\[
\phi=
\frac{ga}{\omega}
\frac{\cosh[k(z+h)]}{\cosh(kh)}
\sin\theta
\]

The velocity convention is

\[
u=\frac{\partial\phi}{\partial x},
\qquad
w=\frac{\partial\phi}{\partial z}
\]

### Stream function

\[
\psi=
\frac{ga}{\omega}
\frac{\sinh[k(z+h)]}{\cosh(kh)}
\cos\theta
\]

The stream function convention is

\[
u=\frac{\partial\psi}{\partial z},
\qquad
w=-\frac{\partial\psi}{\partial x}
\]

The stream function is zero at the seabed.

Instantaneous streamlines are not equivalent
to particle trajectories in unsteady flow.

## Boundary conditions

### Impermeable seabed

\[
\frac{\partial\phi}{\partial z}=0
\quad\text{at }z=-h
\]

### Dynamic free-surface condition

\[
\frac{\partial\phi}{\partial t}+g\eta=0
\quad\text{at }z=0
\]

### Kinematic free-surface condition

\[
\frac{\partial\eta}{\partial t}
=
\frac{\partial\phi}{\partial z}
\quad\text{at }z=0
\]

## Numerical stability

Direct evaluation of hyperbolic functions can
overflow for large dimensionless water depths.

Fluidmec uses the equivalent exponential forms:

\[
C(z)=
e^{kz}
\frac{1+e^{-2k(z+h)}}{1+e^{-2kh}}
\]

\[
S(z)=
e^{kz}
\frac{1-e^{-2k(z+h)}}{1+e^{-2kh}}
\]

NumPy expm1 reduces cancellation near the seabed.

These formulations are valid within the mean
water column, where exponential arguments
remain non-positive.

## Symbols and units

| Symbol | Description | SI unit |
|---|---|---|
| a | Wave amplitude | m |
| h | Water depth | m |
| x | Horizontal coordinate | m |
| z | Vertical coordinate | m |
| t | Time | s |
| k | Wave number | rad/m |
| omega | Angular frequency | rad/s |
| eta | Surface elevation | m |
| phi | Velocity potential | m²/s |
| psi | Stream function | m²/s |

## Basic example

```python
from fluidmec.waves import (
    surface_elevation_from_period,
    velocity_potential_from_period,
    stream_function_from_period,
)

a = 1.0
T = 8.0
h = 20.0
x = 10.0
z = -5.0
t = 0.0

eta = surface_elevation_from_period(a, x, t, T, h)

phi = velocity_potential_from_period(
    a, x, z, t, T, h
)

psi = stream_function_from_period(
    a, x, z, t, T, h
)

print(eta, phi, psi)
```

## Vectorised spatial wave fields

```python
import numpy as np

from fluidmec.waves import (
    solve_wave_number,
    velocity_potential,
    stream_function,
)

a = 1.0
T = 8.0
h = 20.0

k = solve_wave_number(T, h)

x = np.linspace(0.0, 200.0, 500)
z = np.linspace(-h, 0.0, 100)

xx, zz = np.meshgrid(x, z)

phi = velocity_potential(a, xx, zz, 0.0, k, h)
psi = stream_function(a, xx, zz, 0.0, k, h)

print(phi.shape)
print(psi.shape)
```

Both fields have shape (100, 500).

## Assumptions and limitations

- Small-amplitude linear gravity waves.
- Incompressible, inviscid and irrotational fluid.
- Constant water depth.
- Horizontal impermeable seabed.
- No background current.
- Negligible surface tension and dissipation.
- Two-dimensional progressive waves.
- Free-surface conditions linearised at z = 0.
- Potential and stream-function calculations are
  restricted to the mean water column.
- Wave breaking, nonlinear harmonics and mean
  mass transport are not represented.
- Extreme dimensional inputs may exceed the
  supported floating-point range.
- Applicability of linear theory must be
  assessed separately.

## Scientific validation

The test suite includes:

- Analytical wave phase and surface elevation.
- Spatial and temporal periodicity.
- Stable depth attenuation calculations.
- Deep-water limiting solutions.
- Laplace equation residuals.
- Dynamic and kinematic boundary conditions.
- Impermeable seabed validation.
- Potential and stream-function consistency.
- NumPy broadcasting and input validation.

Finite-difference residuals depend on the
chosen spatial and temporal discretisation.

## Visualisation

Run the example script to generate a
high-resolution scientific dashboard.

```powershell
python examples/airy_wave_example.py
```

To additionally generate an animated GIF:

```powershell
python examples/airy_wave_example.py --animate
```

Output files are saved in the project outputs
directory.

## API Reference

::: fluidmec.waves.airy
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

