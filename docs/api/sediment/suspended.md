# Suspended Sediment Transport

This module implements sediment concentration conversions,
turbulent diffusivity, suspension diagnostics, vertical
sediment fluxes and depth-integrated suspended transport.

All dimensional quantities use SI units.

## Concentration

The mass concentration is

$$
C_m = \rho_p C_v
$$

The sediment-water mixture density is

$$
\rho_m = \rho(1-C_v)+\rho_p C_v
$$

## Rouse number

$$
P = \frac{w_s}{\beta\kappa u_*}
$$

The Rouse number compares particle settling with turbulent
mixing. The regime classifications are approximate
descriptive indicators, not universal entrainment criteria.

The diffusivity ratio is defined as

$$
\beta = \frac{\varepsilon_s}{\nu_t}
$$

## Turbulent diffusivity

The parabolic momentum diffusivity model is

$$
\nu_t = \kappa u_* z\left(1-\frac{z}{h}\right)
$$

Sediment diffusivity is

$$
\varepsilon_s = \beta\nu_t
$$

Elevation is measured upward from the sediment bed.

## Vertical sediment flux

Upward flux is positive.

$$
J_z = -w_s C_v-\varepsilon_s\frac{dC_v}{dz}
$$

At local equilibrium with zero net vertical flux,

$$
\frac{dC_v}{dz}=-\frac{w_sC_v}{\varepsilon_s}
$$

The equilibrium-gradient function requires strictly
positive sediment diffusivity. It is not evaluated
directly at the bed or free surface where the
parabolic diffusivity becomes zero.

## Suspended sediment transport

$$
q_s = \int_{z_0}^{z_N}u(z)C_v(z)\,dz
$$

The integral is evaluated using the composite trapezoidal
method on a strictly increasing elevation grid.

Nonuniform elevation grids are supported.

The result represents signed solid-volume transport per
unit channel width in m2/s.

Integration is limited to the supplied elevation interval.
No extrapolation to the bed or free surface is applied.

For multidimensional profiles, the final axis represents
the vertical coordinate.

## Example

```python
import numpy as np

from fluidmec.sediment import (
    rouse_number,
    suspended_sediment_discharge,
)

p = rouse_number(
    settling_velocity=0.02,
    shear_velocity=0.05,
)

z = np.linspace(0, 5, 101)

qs = suspended_sediment_discharge(
    elevation=z,
    velocity=1.2,
    volumetric_concentration=0.001,
)

print(p)
print(qs)
```

The uniform-profile example is an analytical integration
benchmark, not an equilibrium concentration prediction.

## Physical assumptions and limitations

- Non-cohesive sediment for suspension modelling.
- Dilute suspension for the turbulent diffusion model.
- Prescribed settling velocity.
- Steady, idealised open-channel diffusivity.
- Constant diffusivity ratio within each model evaluation.
- No explicit turbulence closure or sediment feedback.
- No hindered settling or flocculation model.
- No independent prediction of sediment entrainment.
- No sediment availability or reference concentration model.
- No automatic correction for waves or stratification.

Concentration conversions accept volume fractions between
zero and one. This mathematical range does not imply that
the dilute suspension model remains physically valid at
high sediment concentrations.

## API reference

::: fluidmec.sediment.suspended
    options:
      show_root_heading: true
      show_source: true

## Further reading

- Rouse, H. (1937). Modern conceptions of the mechanics
  of fluid turbulence. Transactions of the American
  Society of Civil Engineers.

- van Rijn, L. C. (1984). Sediment transport, Part II:
  Suspended load transport. Journal of Hydraulic Engineering.

- Soulsby, R. (1997). Dynamics of Marine Sands.
  Thomas Telford.
