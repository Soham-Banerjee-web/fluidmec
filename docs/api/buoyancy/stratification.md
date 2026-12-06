# Boussinesq Approximation and Stratification

This module provides density perturbation calculations,
linear temperature-salinity equations of state, vertical
stratification analysis and hydrostatic pressure integration.

## Boussinesq approximation

Density is decomposed into a constant reference density
and a local perturbation:

$$
\rho = \rho_0 + \rho'
$$

For small relative density perturbations, density variations
can be neglected in inertial terms while retained in the
gravitational buoyancy term.

The Boussinesq momentum equation is

$$
\frac{D\mathbf{u}}{Dt}
=
-\frac{1}{\rho_0}\nabla p'
+\nu\nabla^2\mathbf{u}
+b\hat{\mathbf{z}}.
$$

The signed buoyancy is

$$
b=-g\frac{\rho-\rho_0}{\rho_0}.
$$

The density-variation screening parameter is

$$
\epsilon=\frac{|\rho-\rho_0|}{\rho_0}.
$$

The default screening tolerance is 0.05. This is a
configurable engineering criterion, not a universal
condition guaranteeing Boussinesq validity.

## Linear equation of state

At fixed pressure, the first-order density approximation is

$$
\rho=\rho_0
[1-\alpha(T-T_0)+\beta(S-S_0)].
$$

Temperature differences may be expressed in kelvin or
degrees Celsius. Salinity is expressed in g/kg.

The thermal and haline buoyancy contributions are

$$
b_T=g\alpha(T-T_0)
$$

$$
b_S=-g\beta(S-S_0).
$$

## Density stratification

Elevation is positive upwards.

A linear density profile is defined as

$$
\rho(z)=\rho_0+\Gamma(z-z_0).
$$

The density gradient is expressed in kg/m^4.

- Negative gradient: stable density stratification.
- Zero gradient: neutral density stratification.
- Positive gradient: unstable density stratification.

These classifications describe static density stability,
not stability against every possible shear instability.

The buoyancy gradient is

$$
\frac{db}{dz}
=-\frac{g}{\rho_0}\frac{d\rho}{dz}.
$$

## Stratified hydrostatic pressure

$$
p(z)=p_s+g\int_z^{z_s}\rho(\zeta)d\zeta.
$$

The numerical implementation uses cumulative trapezoidal
quadrature on strictly increasing one-dimensional elevations.

The final elevation is the pressure reference surface.
Zero surface pressure produces gauge pressure.

For a linear density profile, the integration is exact
apart from floating-point rounding. For smooth nonlinear
profiles, trapezoidal quadrature is second-order accurate
under regular grid refinement.

## Example

```python
import numpy as np
from fluidmec.buoyancy import (
    linear_density_profile,
    density_gradient,
    buoyancy_gradient,
    stratified_hydrostatic_pressure,
)

z = np.linspace(-10, 0, 101)

rho = linear_density_profile(z, 1000, -0.5)

gradient = density_gradient(z, rho)

db_dz = buoyancy_gradient(gradient, 1000)

pressure = stratified_hydrostatic_pressure(z, rho)

print(rho[0])
print(db_dz[0])
print(pressure[0])
```

Expected results:

- Bottom density: 1005 kg/m³.
- Buoyancy gradient: approximately 0.004905 s⁻².
- Bottom gauge pressure: 98345.25 Pa.

## Assumptions and limitations

The equation of state is a local linear approximation with
user-supplied constant coefficients. It does not model
pressure-dependent compressibility, nonlinear seawater
thermodynamics, cabbeling or thermobaricity.

The module provides fundamental calculations, not a complete
Boussinesq CFD solver.

The density stability classification assumes a vertical
gravitational field and does not account for velocity shear.

## API reference

::: fluidmec.buoyancy.stratification
    options:
      show_root_heading: false
      members:
        - thermal_density_anomaly
        - haline_density_anomaly
        - linear_equation_of_state
        - thermal_buoyancy
        - haline_buoyancy
        - boussinesq_parameter
        - boussinesq_validity
        - linear_density_profile
        - density_gradient
        - stratification_status
        - buoyancy_gradient
        - stratified_hydrostatic_pressure
