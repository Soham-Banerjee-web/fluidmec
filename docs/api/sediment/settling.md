# Particle Properties and Settling Velocity

This module provides fundamental particle properties,
dimensionless parameters and terminal settling velocity
models for sediment transport applications.

## Physical assumptions

- All dimensional quantities use SI units.
- Isolated particles in a stationary Newtonian fluid.
- Settling particles are denser than the surrounding fluid.
- Constant gravitational acceleration and fluid properties.
- No hindered settling or particle interactions.
- No explicit liquid-droplet deformation.

## Settling models

### Stokes settling

Applicable to creeping flow where viscous drag dominates.

### Newton settling

Uses a prescribed constant drag coefficient.
Applicable only where that coefficient is appropriate.

### Ferguson-Church settling

An empirical relationship connecting viscous and
inertial settling regimes.

The default coefficients represent natural sediment.
Other particle shapes may require different coefficients.

## Particle properties API

::: fluidmec.sediment.properties
    options:
      show_root_heading: true
      show_source: true

## Settling velocity API

::: fluidmec.sediment.settling
    options:
      show_root_heading: true
      show_source: true

## References

Ferguson, R. I. and Church, M. (2004).
A Simple Universal Equation for Grain Settling Velocity.
Journal of Sedimentary Research, 74(6), 933-937.
