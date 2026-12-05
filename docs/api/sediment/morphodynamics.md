# Sediment Morphodynamics and the Exner Equation

## Overview

Fluidmec provides conservative one-dimensional sediment
bed evolution using finite-volume spatial discretisation
and explicit Euler time integration.

All dimensional quantities use SI units.

## Bed sediment properties

The solid fraction is

$$
\phi_s=1-p
$$

The dry bulk sediment density is

$$
\rho_{\mathrm{dry}}=\rho_p(1-p)
$$

The sediment mass inventory per unit area is

$$
B=\rho_p(1-p)H_b
$$

## Generalised Exner equation

For constant bed porosity,

$$
(1-p)\frac{\partial z_b}{\partial t}
+\frac{\partial q_b}{\partial x}
=\frac{D-E}{\rho_p}
$$

Bed elevation is positive upward. Bedload flux is signed
and positive in the positive x direction.

Erosion and deposition are nonnegative mass fluxes in
kg/m2/s.

Bedload transport is solid volumetric flux per unit width
in m2/s.

## Finite-volume discretisation

The conservative cell-centred update is

$$
z_i^{n+1}=z_i^n+
\frac{\Delta t}{1-p}
\left[
-\frac{q_{i+1/2}-q_{i-1/2}}{\Delta x_i}
+\frac{D_i-E_i}{\rho_p}
\right]
$$

The face-flux array contains N+1 values for N cells.

Scalar or nonuniform cell widths are supported.

## Linear morphodynamic closure

The simplified perturbation flux is

$$
q_b=K(z_b-z_{\mathrm{ref}})
$$

The associated propagation speed is

$$
c_m=\frac{K}{1-p}
$$

This closure is intended for numerical verification
and simplified analysis, not general predictive
sediment transport modelling.

## Stability

The first-order upwind scheme requires

$$
\mathrm{CFL}_m=
\frac{|c_m|\Delta t}{\Delta x}\leq1
$$

A default target CFL of 0.8 is used when calculating
recommended time steps.

The CFL condition applies to the linear transport
closure, not arbitrary prescribed sediment fluxes.

## Boundary conditions

- Periodic: flux leaving the domain re-enters.
- Open: prescribed inflow bed elevation and upwind outflow.
- Closed: zero sediment flux at both boundary faces.

## Conservation

The solid-volume budget per unit channel width is

$$
\Delta V_s=
\int(q_{\mathrm{left}}-q_{\mathrm{right}})\,dt
+\int\int\frac{D-E}{\rho_p}\,dx\,dt
$$

The solver returns the computed volume change,
boundary budget, source budget and mass residual.

The mass residual has units kg/m of channel width.

## Example

```python
import numpy as np

from fluidmec.sediment import solve_exner_1d

x = (np.arange(100) + 0.5)

initial_bed = 0.2 * np.sin(
    2 * np.pi * x / 100
)

result = solve_exner_1d(
    initial_bed=initial_bed,
    cell_width=1.0,
    porosity=0.4,
    transport_sensitivity=0.012,
    duration=1000.0,
    n_steps=100,
)

print(result["cfl"])
print(result["bed_elevation"][-1])
```

## Scientific visualisation

Run from the project root:

```bash
python examples/sediment_morphodynamics_analysis.py
```

The example generates a scientific dashboard,
CSV datasets and animated bedform evolution.

Outputs are written to outputs/lesson43/.

## Assumptions and limitations

- One-dimensional spatial domain.
- Constant porosity in the time-dependent solver.
- Constant linear transport sensitivity.
- Prescribed erosion and deposition source terms.
- First-order spatial and temporal discretisation.
- No coupled hydrodynamic feedback.
- No finite erodible-layer or bedrock constraint.
- No sediment sorting or armouring.
- No bed-slope transport correction.
- No explicit suspended sediment conservation solver.
- No local scour prediction or experimental calibration.

The numerical verification uses manufactured analytical
solutions and conservation benchmarks.

## API reference

::: fluidmec.sediment.morphodynamics
    options:
      show_root_heading: true
      show_source: true
      members_order: source
      show_signature_annotations: true

## References

1. Exner, F. M. (1925). Uber die Wechselwirkung zwischen
   Wasser und Geschiebe in Flussen.

2. Paola, C. and Voller, V. R. (2005).
   A generalized Exner equation for sediment mass balance.
   Journal of Geophysical Research: Earth Surface,
   110, F04014.

3. LeVeque, R. J. (2002).
   Finite Volume Methods for Hyperbolic Problems.
   Cambridge University Press.

4. Soulsby, R. (1997).
   Dynamics of Marine Sands. Thomas Telford.
