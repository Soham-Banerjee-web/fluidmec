
# Hydrodynamic Coefficients

This module provides dimensionless flow parameters,
added mass calculations, force regime classification
and preliminary Morison equation applicability screening.

## Governing equations

### Reynolds number

$$
Re = \frac{U_m D}{\nu}
$$

### Keulegan-Carpenter number

$$
KC = \frac{U_m T}{D}
$$

### Oscillatory frequency parameter

$$
\beta = \frac{D^2}{\nu T}
$$

For nonzero oscillatory velocity:

$$
\beta = \frac{Re}{KC}
$$

### Displaced fluid mass

$$
m_f = \rho \frac{\pi D^2}{4}
$$

### Added mass

$$
m_a = C_A \rho \frac{\pi D^2}{4}
$$

### Inertia coefficient

$$
C_M = 1 + C_A
$$

### Drag-to-inertia peak ratio

$$
R = \frac{C_D KC}{\pi^2 C_M}
$$

### Equal-force KC

$$
KC_{equal} = \frac{\pi^2 C_M}{C_D}
$$

### Relative surface roughness

$$
\epsilon_r = \frac{k_s}{D}
$$

### Relative member diameter

$$
\delta = \frac{D}{\lambda}
$$

### Diffraction parameter

$$
kD = \frac{2\pi D}{\lambda}
$$

## Example

```python
from fluidmec.hydrodynamics import (
    cylinder_flow_parameters,
    drag_inertia_ratio,
    hydrodynamic_force_regime,
)

re, kc, beta = cylinder_flow_parameters(
    velocity=2.0,
    diameter=4.0,
    period=8.0,
    kinematic_viscosity=1.05e-6,
)

ratio = drag_inertia_ratio(
    kc_number=kc,
    drag_coefficient=1.0,
    inertia_coefficient=2.0,
)

print(re, kc, beta)
print(ratio)
print(hydrodynamic_force_regime(kc))
```

## Engineering assumptions

- Fixed circular cylindrical members.
- Sinusoidal oscillatory flow for peak-force comparisons.
- Prescribed hydrodynamic coefficients.
- Non-negative added mass coefficient in the conversion model.
- Consistent SI units.
- Undisturbed normal fluid velocity.
- No explicit wake shielding or structural interaction.
- No automatic empirical coefficient prediction.

The default relative-diameter threshold of 0.2 is
a preliminary screening criterion, not a design-code
compliance check.

The default force-regime tolerance of 5 percent is
a configurable numerical classification convention.

The drag-to-inertia ratio compares individual peak
magnitudes rather than simultaneous forces.

## Analytical verification

For a cylinder with a diameter of 4 m, peak velocity
of 2 m/s, period of 8 s and kinematic viscosity of
1.05e-6 m2/s:

| Parameter | Expected result |
|---|---:|
| Reynolds number | 7.619048e6 |
| KC number | 4.000000 |
| Frequency parameter | 1.904762e6 |
| Drag/inertia ratio | 0.202642 |
| Equal-force KC | 19.739209 |

The force ratio assumes Cd = 1 and Cm = 2.

## API reference

::: fluidmec.hydrodynamics.coefficients

## References

- Morison, J. R., O'Brien, M. P., Johnson, J. W.,
  and Schaaf, S. A. (1950). The Force Exerted by
  Surface Waves on Piles.

- Sarpkaya, T. (2010). Wave Forces on Offshore
  Structures. Cambridge University Press.

- DNV-RP-C205. Environmental Conditions and
  Environmental Loads.
