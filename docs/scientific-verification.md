# Scientific Verification

## Verification philosophy

Fluidmec distinguishes mathematical implementation
verification from experimental model validation.

Analytical benchmarks and automated tests establish
correctness for the tested equations, numerical
methods and physical assumptions.

## Verification commands

Run these commands from the repository root:

```bash
python scripts/verify_release.py
python scripts/verify_sediment_release.py
python scripts/verify_sediment_numerics.py
python scripts/audit_v040.py
```

## Sediment transport verification

The sediment package includes checks for:

- Particle geometry and submerged weight.
- Analytical terminal settling velocity.
- Particle drag direction and force balance.
- Dimensionless sediment parameters.
- Critical Shields thresholds.
- Empirical bedload transport relationships.
- Suspended sediment concentration conversions.
- Turbulent sediment diffusion.
- Analytical Rouse concentration profiles.
- Sediment exchange and finite-bed conservation.
- Exner finite-volume morphodynamics.

## Numerical verification

The morphodynamic verification suite compares
numerical bedform propagation with the analytical
solution of the linear advection equation.

Grid refinement is used to assess the observed
convergence order.

Conservation is checked against the discrete
solid sediment volume balance.

The explicit upwind method is restricted by
its applicable CFL stability condition.

## Reproducibility

The release verification scripts generate:

- Analytical benchmark results in JSON format.
- A complete public API inventory.
- Numerical convergence data in CSV format.
- Scientific verification figures in PNG, PDF and SVG.

Generated files are written to outputs/lesson45/.

## Limitations

Empirical sediment transport correlations are
applicable only within their physical assumptions.

The current sediment exchange models use
simplified prescribed erosion and deposition laws.

The Exner solver represents one-dimensional
morphodynamics with a simplified transport closure.

Laboratory and field validation remain necessary
before using model predictions for safety-critical
or site-specific engineering design.
