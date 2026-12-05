# Sediment Erosion and Deposition

## Overview

The sediment exchange module provides analytical and numerical
methods for modelling sediment exchange between the bed and
the water column.

The framework supports cohesive and noncohesive sediment
exchange, transient suspended sediment concentrations,
and conservative finite-bed simulations.

All dimensional quantities use SI units.

## Physical parameters

| Parameter | Description | Unit |
|---|---|---|
| tau_b | Applied bed shear stress | Pa |
| tau_ce | Critical erosion shear stress | Pa |
| tau_cd | Critical deposition shear stress | Pa |
| M | Erodibility coefficient | kg/m2/s |
| ws | Settling velocity | m/s |
| Cb | Near-bed mass concentration | kg/m3 |
| Cm | Depth-averaged mass concentration | kg/m3 |
| h | Water depth | m |
| E | Erosion mass flux | kg/m2/s |
| D | Deposition mass flux | kg/m2/s |
| B | Available bed sediment inventory | kg/m2 |
| kd | Effective deposition velocity | m/s |

## Cohesive sediment erosion

The Partheniades-type erosion formulation is

$$
E=M\left[\max\left(
\frac{\tau_b}{\tau_{ce}}-1,0
\right)\right]^n
$$

The classical linear formulation corresponds to n = 1.

The erosion coefficient and critical stress must be
calibrated for the sediment bed under consideration.

## Cohesive sediment deposition

The Krone-type deposition formulation is

$$
D=w_s C_b\max\left(
1-\frac{\tau_b}{\tau_{cd}},0
\right)
$$

This empirical closure represents stress-dependent
deposition efficiency.

## Noncohesive sediment exchange

The dimensionless transport stage is

$$
T=\max\left(
\frac{\theta}{\theta_{cr}}-1,0
\right)
$$

The van Rijn reference concentration relation is

$$
C_{a,eq}=0.015\frac{d}{a}
\frac{T^{1.5}}{D_*^{0.3}}
$$

The corresponding reference mass concentration is

$$
C_{b,eq}=\rho_p C_{a,eq}
$$

A simplified equilibrium-relaxation exchange closure is

$$
E=w_s C_{b,eq}
$$

$$
D=w_s C_b
$$

The Shields parameter should represent grain-related
bed shear stress.

This closure is not a complete implementation of the
original van Rijn suspended-load transport model.

## Net sediment exchange

Positive net exchange represents upward sediment transfer
from the bed into the water column.

$$
J=E-D
$$

Negative net exchange represents deposition.

## Suspended sediment mass conservation

For a closed water column with constant depth,

$$
h\frac{dC_m}{dt}=E-D
$$

Using a prescribed near-bed concentration ratio,

$$
C_b=r_b C_m
$$

the effective deposition velocity becomes

$$
k_d=w_s r_b p_d
$$

where p_d is the deposition efficiency.

The governing linear equation is

$$
h\frac{dC_m}{dt}=E-k_dC_m
$$

## Analytical transient solution

For constant coefficients and positive deposition velocity,

$$
C_{eq}=\frac{E}{k_d}
$$

$$
C_m(t)=C_{eq}+
(C_0-C_{eq})\exp\left(-\frac{k_dt}{h}\right)
$$

The characteristic response time is

$$
t_c=\frac{h}{k_d}
$$

For zero deposition velocity,

$$
C_m(t)=C_0+\frac{Et}{h}
$$

These analytical solutions assume unlimited sediment
availability when erosion is active.

## Explicit numerical integration

The forward Euler discretisation is

$$
C_m^{n+1}=C_m^n+
\frac{\Delta t}{h}(E^n-k_dC_m^n)
$$

The dimensionless exchange time-step number is

$$
\lambda=\frac{k_d\Delta t}{h}
$$

The positivity-preserving condition is

$$
0\leq\lambda\leq1
$$

This condition is stricter than the linear asymptotic
stability condition for positive deposition velocity.

## Finite-bed sediment conservation

Define the suspended sediment inventory per unit bed area:

$$
S=hC_m
$$

The total available sediment inventory is

$$
M_{total}=S+B
$$

During each numerical step, sediment transfers are
limited by the available inventories.

$$
\Delta m_E=\min(E\Delta t,B^n)
$$

$$
\Delta m_D=\min(D\Delta t,S^n)
$$

The conservative updates are

$$
S^{n+1}=S^n+\Delta m_E-\Delta m_D
$$

$$
B^{n+1}=B^n-\Delta m_E+\Delta m_D
$$

Therefore,

$$
S^{n+1}+B^{n+1}=S^n+B^n
$$

## Scientific example

Run the independent reference analysis from the project root:

```bash
python examples/sediment_exchange_analysis.py
```

The example generates:

- Cohesive erosion and deposition curves.
- Net sediment exchange regime maps.
- Noncohesive reference concentration curves.
- Analytical transient concentration solutions.
- Finite-bed sediment inventory histories.
- Numerical time-step convergence curves.
- CSV datasets for reproducibility.
- PNG, PDF and SVG scientific dashboards.

Outputs are written to `outputs/lesson42/`.

The example uses independent reference implementations
of the new exchange equations. Passing its benchmarks
does not independently validate the production API.

## Assumptions and limitations

- Constant water depth in transient water-column models.
- No horizontal sediment advection or diffusion.
- No external sediment supply in closed-column simulations.
- Prescribed settling velocity and near-bed concentration ratio.
- Empirical erosion and deposition parameters.
- No explicit cohesive sediment consolidation model.
- No explicit flocculation or hindered settling model.
- No sediment bed elevation evolution.
- No sediment sorting or armouring.
- No coupled hydrodynamic feedback.
- Dilute sediment suspension assumptions.

The models are intended for scientific and engineering
analysis within their stated assumptions.

Site-specific calibration and experimental validation
are required for predictive engineering applications.

## API reference

::: fluidmec.sediment.exchange
    options:
      show_root_heading: true
      show_source: true
      members_order: source
      show_signature_annotations: true

## References

1. Partheniades, E. (1965). Erosion and deposition of
   cohesive soils. Journal of the Hydraulics Division,
   91(1), 105-139.

2. Krone, R. B. (1962). Flume studies of the transport
   of sediment in estuarial shoaling processes.
   University of California, Berkeley.

3. Van Rijn, L. C. (1984). Sediment transport, Part II:
   Suspended load transport. Journal of Hydraulic
   Engineering, 110(11), 1613-1641.

4. Soulsby, R. (1997). Dynamics of Marine Sands.
   Thomas Telford.

