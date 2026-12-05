# Particle Drag and Numerical Settling Solvers

Reynolds-dependent drag correlations and numerical
terminal velocity solvers for isolated rigid spheres.

## Physical assumptions

- Isolated rigid spherical particles.
- Stationary Newtonian fluid.
- Constant fluid properties.
- Positive downward particle velocity.
- Drag acts opposite to relative particle motion.
- No hindered settling or particle deformation.

## Drag correlations

### Stokes drag

Appropriate for creeping flow.

### Schiller-Naumann correlation

Supported for positive particle Reynolds numbers
up to 1000.

### Combined sphere drag model

Uses Schiller-Naumann below Reynolds number 1000
and a constant drag coefficient of 0.44 above it,
up to Reynolds number 200000.

The model has a small discontinuity at Reynolds
number 1000.

## Numerical method

The solver uses bracketed bisection to calculate
terminal settling velocity.

Convergence requires the absolute force residual
divided by the submerged particle weight to satisfy
the specified relative tolerance.

An exception is raised if convergence cannot be
established or the solution lies outside the
supported correlation range.

## Drag API

::: fluidmec.sediment.drag
    options:
      show_root_heading: true
      show_source: true

## Numerical solver API

::: fluidmec.sediment.solvers
    options:
      show_root_heading: true
      show_source: true
