# Internal Gravity Waves

The internal waves module provides linear two-layer
rigid-lid dispersion, long-wave propagation, layer
velocities, energy transport and continuous-stratification
frequency calculations.

## Model geometry

The upper layer has depth h1 and density rho1.
The lower layer has depth h2 and density rho2.

Elevation is positive upwards. Stable stratification
requires the lower density to exceed the upper density.

## Boussinesq long waves

The effective depth is

$$
h_e=\frac{h_1h_2}{h_1+h_2}.
$$

The reduced-gravity long-wave speed is

$$
c_0=\sqrt{g'h_e}.
$$

The full-density long-wave speed is

$$
c_0=
\sqrt{
\frac{g(\rho_2-\rho_1)}
{\rho_1/h_1+\rho_2/h_2}
}.
$$

## Finite-depth dispersion

The rigid-lid dispersion relation is

$$
\omega^2=
\frac{gk(\rho_2-\rho_1)}
{\rho_1\coth(kh_1)+\rho_2\coth(kh_2)}.
$$

Phase velocity is

$$
c_p=\frac{\omega}{k}.
$$

Group velocity is

$$
c_g=\frac{d\omega}{dk}.
$$

Both velocities return their analytical long-wave
limits at zero wavenumber.

The inverse dispersion solver uses bracket expansion
followed by bisection. Layer parameters must be scalar,
while angular frequency may be an array.

Zero angular frequency returns zero wavenumber by
convention. Neutral density and zero gravity cannot
support positive-frequency gravity waves.

## Interfacial displacement

$$
\eta=a\cos(kx-\omega t+\theta).
$$

## Long-wave layer velocities

For a progressive long wave with zero net transport,

$$
u_1=-\frac{c_0\eta}{h_1},
\qquad
u_2=\frac{c_0\eta}{h_2}.
$$

These satisfy

$$
h_1u_1+h_2u_2=0.
$$

These are long-wave layer-averaged velocities, not
finite-depth local velocity profiles.

## Wave energy and flux

The mean total wave energy per horizontal area is

$$
\overline{E}
=\frac12g(\rho_2-\rho_1)a^2.
$$

The mean energy flux per unit crest width is

$$
P=\overline{E}c_g.
$$

## Continuous stratification

For constant buoyancy frequency and a nonrotating
Boussinesq fluid,

$$
\omega^2=N^2
\frac{k_h^2}{k_h^2+m^2}.
$$

The continuous-stratification model is distinct from
the sharp-interface two-layer model.

## Example

```python
from fluidmec.buoyancy import (
    internal_wave_angular_frequency,
    internal_wave_group_velocity,
    internal_wave_wavenumber,
)

layers = (20, 80, 1000, 1025)

omega = internal_wave_angular_frequency(
    0.025, *layers
)

cg = internal_wave_group_velocity(
    0.025, *layers
)

k = internal_wave_wavenumber(
    omega, *layers
)

print(omega, cg, k)
```

## Assumptions and limitations

The two-layer formulation assumes homogeneous density
within each layer, stable or neutral stratification,
incompressibility, inviscid flow, irrotational wave
motion, rigid horizontal boundaries, small amplitude
and no background current.

It excludes free-surface coupling, nonlinear solitary
waves, wave breaking, turbulence, mixing, rotation,
viscous damping and shear-induced instability.

The implementation does not enforce a universal
small-amplitude criterion. Users must check whether
their physical parameters satisfy linear wave theory.

## References

- Gill, A. E. (1982). Atmosphere-Ocean Dynamics.
  Academic Press.
- Sutherland, B. R. (2010). Internal Gravity Waves.
  Cambridge University Press.
- Turner, J. S. (1973). Buoyancy Effects in Fluids.
  Cambridge University Press.

## API reference

::: fluidmec.buoyancy.internal_waves
    options:
      show_root_heading: false
      members:
        - internal_effective_depth
        - internal_long_wave_speed
        - two_layer_long_wave_speed
        - internal_wave_angular_frequency
        - internal_wave_phase_velocity
        - internal_wave_group_velocity
        - internal_wave_wavenumber
        - internal_wave_elevation
        - internal_long_wave_velocities
        - internal_wave_energy
        - internal_wave_energy_flux
        - continuous_internal_wave_frequency
