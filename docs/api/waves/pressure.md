
# Wave-Induced Dynamic Pressure

The `fluidmec.waves.pressure` module implements first-order
wave-induced pressure, hydrostatic pressure decomposition,
and monochromatic pressure-based wave reconstruction.

## Coordinate convention

- Horizontal coordinate x is positive in the propagation direction.
- Vertical coordinate z is positive upwards.
- Still water level is at z = 0.
- The seabed is at z = -h.
- All dimensional quantities use SI units.

## Governing equations

The linearised unsteady Bernoulli equation gives

\[
p_g = -\rho gz-\rho\frac{\partial\phi}{\partial t}.
\]

The hydrostatic gauge pressure is

\[
p_h=-\rho gz.
\]

The pressure response factor is

\[
K_p=\frac{\cosh[k(z+h)]}{\cosh(kh)}.
\]

The wave-induced pressure perturbation is

\[
p'=\rho gaK_p\cos\theta.
\]

Total gauge pressure is

\[
p_g=p_h+p'.
\]

Absolute pressure is

\[
p_{\mathrm{abs}}=p_{\mathrm{atm}}+p_g.
\]

Wave-induced pressure must not be confused with the
velocity-based dynamic pressure rho*U^2/2.

## Pressure reconstruction

For a known monochromatic wave number,

\[
\eta=\frac{p'}{\rho gK_p}.
\]

For pressure amplitude Pa,

\[
H=\frac{2P_a}{\rho gK_p}.
\]

For peak-to-peak pressure range,

\[
H=\frac{\Delta p_{\mathrm{pp}}}{\rho gK_p}.
\]

The default minimum accepted pressure response is 0.1.
This limits the inverse correction gain to 10.

The threshold is configurable and is not a universal
engineering standard. Low responses are rejected
rather than silently clipped.

## Basic usage

```python
from fluidmec.waves import (
    solve_wave_number,
    wave_dynamic_pressure,
    wave_gauge_pressure,
    wave_absolute_pressure,
)

k = solve_wave_number(8.0, 20.0)

pd = wave_dynamic_pressure(
    1.0, 0.0, -5.0, 0.0, k, 20.0
)

pg = wave_gauge_pressure(
    1.0, 0.0, -5.0, 0.0, k, 20.0
)

pabs = wave_absolute_pressure(
    1.0, 0.0, -5.0, 0.0, k, 20.0
)
```

## Sensor reconstruction

```python
from fluidmec.waves import (
    extract_wave_pressure,
    solve_wave_number,
    surface_elevation_from_pressure,
)

k = solve_wave_number(8.0, 20.0)

pressure = extract_wave_pressure(
    measured_pressure=160000.0,
    z=-5.0,
    atmospheric_pressure=101325.0,
)

eta = surface_elevation_from_pressure(
    pressure, k, -5.0, 20.0
)
```

For gauge-pressure measurements, use an atmospheric
reference of zero.

For absolute-pressure measurements, supply the
appropriate measured atmospheric reference.

## Numerical stability

The pressure response factor reuses the stable exponential
depth factors implemented in `fluidmec.waves.airy`.

This avoids direct hyperbolic overflow at large kh.

Responses may underflow to zero at extreme depths.
Such responses cannot be inverted and are rejected.

Nonfinite results are rejected throughout the pressure API.

## Assumptions and limitations

- First-order linear Airy wave theory.
- Incompressible, inviscid and irrotational fluid.
- Constant density and water depth.
- No background current or surface tension.
- No nonlinear velocity-head contribution.
- No instantaneous free-surface stretching.
- No cavitation or structural interaction model.
- Fixed and known sensor elevation.
- Known monochromatic wave number for reconstruction.
- No automatic removal of tidal trends or sensor drift.
- No irregular-wave spectral reconstruction.

The linear pressure field is evaluated within the mean
water column. Near wave troughs, some evaluation points
may lie above the instantaneous physical water surface.

## Validation

The accompanying tests verify:

- Hydrostatic pressure and pressure decomposition.
- Analytical pressure response factors.
- Unsteady Bernoulli consistency.
- Horizontal and vertical momentum equations.
- Pressure periodicity.
- Deep-water and shallow-water limits.
- Wave-height and surface-elevation reconstruction.
- Gauge and absolute sensor pressure extraction.
- Numerical overflow and underflow handling.
- Reconstruction threshold enforcement.
- NumPy broadcasting and scalar return types.

## Visualisation

```bash
python examples/wave_pressure_example.py
```

Generated output:

`outputs/wave_pressure_analysis.png`

## API reference

::: fluidmec.waves.pressure
    options:
      members: true
      show_root_heading: false
      show_source: true
      filters:
        - "!^_"

## References

Dean, R. G. and Dalrymple, R. A. (1991).
*Water Wave Mechanics for Engineers and Scientists*.
World Scientific.
