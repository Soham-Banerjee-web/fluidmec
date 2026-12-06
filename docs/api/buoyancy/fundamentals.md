# Buoyancy Fundamentals

The buoyancy module provides fundamental calculations for
density-driven flows, environmental fluid mechanics and
stratified fluid systems.

## Physical conventions

- All dimensional inputs use SI units.
- Vertical forces and signed buoyancy are positive upwards.
- Density anomaly is parcel density minus ambient density.
- Reduced gravity is non-negative.
- The default reference density is the ambient density.
- Atwood number is non-negative and independent of input order.

## Density anomaly

$$
\Delta \rho = \rho_p - \rho_a
$$

The relative density anomaly is

$$
\epsilon = \frac{\rho_p-\rho_a}{\rho_a}.
$$

## Reduced gravity and buoyancy

$$
g' = g\frac{|\rho_p-\rho_a|}{\rho_0}
$$

$$
b = -g\frac{\rho_p-\rho_a}{\rho_0}
$$

Reduced gravity is a reference-density acceleration scale.
Signed buoyancy indicates the direction of the driving force.

## Hydrostatic force balance

$$
F_A = \rho_a gV
$$

$$
W = \rho_p gV
$$

$$
F_z = (\rho_a-\rho_p)gV
$$

The ideal hydrostatic force divided by parcel mass is

$$
a_z = g\frac{\rho_a-\rho_p}{\rho_p}.
$$

This does not include added mass, drag, entrainment or dynamic
pressure effects.

## Atwood number

$$
A = \frac{|\rho_1-\rho_2|}{\rho_1+\rho_2}
$$

## Characteristic scales

$$
U_b = \sqrt{g'L}
$$

$$
t_b = \sqrt{\frac{L}{g'}}
$$

$$
Fr_d = \frac{|U|}{\sqrt{g'L}}
$$

These are dimensional scaling relationships, not complete
gravity-current or plume models.

Zero reduced gravity produces a zero buoyancy velocity scale
and an infinite buoyancy timescale. The densimetric Froude
number is undefined at zero reduced gravity.

## Example

```python
from fluidmec.buoyancy import (
    buoyancy,
    reduced_gravity,
    buoyancy_velocity_scale,
    net_buoyancy_force,
)

rho_parcel = 1025.0
rho_ambient = 1000.0

gp = reduced_gravity(rho_parcel, rho_ambient)

signed_b = buoyancy(rho_parcel, rho_ambient)

velocity = buoyancy_velocity_scale(gp, 0.1)

force = net_buoyancy_force(
    rho_parcel, rho_ambient, 0.01
)

print(gp)
print(signed_b)
print(velocity)
print(force)
```

Expected results:

- Reduced gravity: 0.24525 m/s²
- Signed buoyancy: -0.24525 m/s²
- Velocity scale: approximately 0.156605 m/s
- Net vertical force: -2.4525 N

## Assumptions and limitations

The hydrostatic force calculations assume uniform ambient
density over the displaced volume and uniform gravity.

The reference-density buoyancy scale is useful for
Boussinesq-type modelling but does not itself establish
whether the Boussinesq approximation is valid.

Characteristic scales do not account for geometry-dependent
front Froude numbers, turbulence, viscosity, entrainment,
stratification, confinement or non-hydrostatic effects.

## API reference

::: fluidmec.buoyancy.fundamentals
    options:
      show_root_heading: false
      members:
        - density_anomaly
        - relative_density_anomaly
        - reduced_gravity
        - buoyancy
        - atwood_number
        - archimedes_force
        - parcel_weight
        - net_buoyancy_force
        - parcel_buoyancy_acceleration
        - buoyancy_velocity_scale
        - buoyancy_time_scale
        - densimetric_froude_number
