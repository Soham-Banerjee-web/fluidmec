# Scientific Assumptions and Engineering Conventions

## Purpose

Fluidmec provides reusable scientific calculations for fluid mechanics, hydraulics and wave mechanics. Its models are based on stated mathematical assumptions and must be selected according to the physical conditions of the problem.

## Units

Fluidmec uses SI units unless explicitly documented otherwise.

| Quantity | Unit |
|---|---|
| Length, depth and elevation | m |
| Time and period | s |
| Velocity | m/s |
| Acceleration | m/s² |
| Density | kg/m³ |
| Dynamic viscosity | Pa·s |
| Kinematic viscosity | m²/s |
| Pressure | Pa |
| Force | N |
| Moment | N·m |
| Wave number | rad/m |
| Angular frequency | rad/s |
| Wave energy density | J/m² |
| Wave energy flux | W/m |

## Explicit parameter usage

Users are encouraged to supply engineering quantities using named arguments. This reduces ambiguity when functions accept multiple quantities with similar numerical types.

```python
from fluidmec.core import reynolds_number

reynolds = reynolds_number(
    velocity=2.0,
    length=0.5,
    kinematic_viscosity=1e-6,
)
```

## Core fluid mechanics

### Dimensionless numbers

Dimensionless parameters describe the relative importance of physical mechanisms. Their interpretation depends on the characteristic scales and flow geometry selected by the user.

### Hydrostatics

Constant-density hydrostatic models assume a stationary fluid, uniform gravitational acceleration and an appropriate pressure reference. Stratified pressure calculations account for prescribed density variation with depth.

### Bernoulli equation

The ideal Bernoulli equation assumes steady, incompressible, inviscid flow along a streamline. Extended energy equations may include specified pump head, turbine head and energy losses.

### Continuity

Mass conservation applies to a defined control volume. Constant-density formulations additionally assume incompressibility.

### Pipe flow

Darcy–Weisbach calculations represent distributed friction losses. Friction-factor correlations must be selected according to the Reynolds number, relative roughness and applicable flow regime.

### Open-channel flow

Manning and Chézy formulations represent empirical resistance relationships. Normal-depth calculations assume steady, uniform flow in a prismatic channel.

## Linear wave mechanics

Linear Airy wave theory assumes:

- Small wave amplitude relative to the relevant horizontal and vertical length scales.
- Incompressible and inviscid fluid.
- Irrotational wave motion.
- Constant water depth and a horizontal impermeable seabed.
- Linearised free-surface boundary conditions.
- No background current or surface-tension contribution.

The vertical coordinate is positive upwards, with zero at the still-water level.

Particle accelerations are first-order local accelerations. Nonlinear convective acceleration and Stokes drift are not included in the linear kinematics model.

## Wave applicability and breaking

Breaking criteria and wave-theory recommendations are preliminary engineering screening tools. Empirical thresholds are not universal physical boundaries and should not replace application-specific analysis.

## Numerical integration

Sampled-data integration uses the composite trapezoidal rule. Accuracy depends on the sampling resolution and smoothness of the integrand.

## Scientific visualisation

Visualisations represent the underlying mathematical models and are not experimental measurements or CFD solutions.

## Verification and validation

Mathematical verification, numerical convergence, experimental validation and engineering application qualification are distinct activities.

Passing software tests does not establish suitability for every engineering application.

## Foundational references

- White, F. M., Fluid Mechanics.
- Chow, V. T. (1959), Open-Channel Hydraulics.
- Colebrook, C. F. (1939), Turbulent Flow in Pipes, with Particular Reference to the Transition Region Between the Smooth and Rough Pipe Laws.
- Dean, R. G. and Dalrymple, R. A. (1991), Water Wave Mechanics for Engineers and Scientists.
- US Army Corps of Engineers (2002), Coastal Engineering Manual, EM 1110-2-1100.

These references provide theoretical background. Specific equation references and independent benchmark comparisons should be recorded alongside individual engineering models as verification progresses.