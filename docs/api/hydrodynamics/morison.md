
# Morison's Equation

Morison's equation estimates hydrodynamic loading on
fixed, slender cylindrical structural members.

## Governing equations

### Drag force per unit length

$$
f_D = \frac{1}{2}\rho C_D D u|u|
$$

### Inertia force per unit length

$$
f_I = \rho C_M \frac{\pi D^2}{4}
\frac{\partial u}{\partial t}
$$

### Total force per unit length

$$
f = f_D + f_I
$$

## Parameters

| Symbol | Description | SI unit |
|---|---|---|
| rho | Fluid density | kg/m³ |
| D | Cylinder diameter | m |
| u | Normal fluid velocity | m/s |
| a | Normal fluid acceleration | m/s² |
| Cd | Drag coefficient | Dimensionless |
| Cm | Inertia coefficient | Dimensionless |
| f | Force per unit length | N/m |

## Example

```python
from fluidmec.hydrodynamics import morison_force_components

drag, inertia, total = morison_force_components(
    velocity=2.0,
    acceleration=1.0,
    diameter=4.0,
    drag_coefficient=1.0,
    inertia_coefficient=2.0,
    density=1025.0,
)

print(drag)
print(inertia)
print(total)
```

## Analytical verification

For the example above:

- Drag force: 8200.000 N/m
- Inertia force: 25761.060 N/m
- Total force: 33961.060 N/m

## Assumptions and limitations

- Fixed circular cylindrical members.
- Undisturbed normal fluid velocity and acceleration.
- Prescribed hydrodynamic coefficients.
- Negligible diffraction effects.
- No explicit wake shielding or member interaction.
- No structural motion or lift force.
- Consistent SI units.

Default coefficients are illustrative values and should
not be interpreted as universally applicable design values.

## API reference

::: fluidmec.hydrodynamics.morison

## Reference

Morison, J. R., O'Brien, M. P., Johnson, M. P.,
and Schaaf, S. A. (1950).
The Force Exerted by Surface Waves on Piles.
