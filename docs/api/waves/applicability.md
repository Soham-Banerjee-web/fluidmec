
# Wave Theory Applicability and Breaking Limits

The `fluidmec.waves.applicability` module provides
preliminary engineering screening for regular surface
gravity waves.

It evaluates dimensionless wave parameters, approximate
breaking limits and candidate wave theories.

## Dimensionless parameters

Wave steepness:

\[
S=\frac{H}{L}.
\]

Dimensionless amplitude:

\[
ka=\frac{\pi H}{L}.
\]

Relative water depth:

\[
\delta=\frac{h}{L}.
\]

Relative wave height:

\[
R_H=\frac{H}{h}.
\]

Ursell number:

\[
U_r=\frac{HL^2}{h^3}.
\]

An equivalent Ursell expression is

\[
U_r=\frac{8\pi^2ka}{(kh)^3}.
\]

The Ursell number convention must be checked before
comparing results against external publications.

## Miche breaking criterion

\[
H_{\mathrm{Miche}}
=0.142L\tanh\left(\frac{2\pi h}{L}\right).
\]

The deep-water asymptote is

\[
H_{\mathrm{Miche}}\approx0.142L.
\]

The shallow-water asymptote is

\[
H_{\mathrm{Miche}}\approx0.892h.
\]

## Depth-limited breaking

\[
H_{\mathrm{depth}}=\gamma h.
\]

The default empirical breaker index is 0.78.
It is configurable and is not a universal constant.

## Combined screening limit

\[
H_{\mathrm{limit}}
=\min(H_{\mathrm{Miche}},H_{\mathrm{depth}}).
\]

Breaking utilisation is

\[
B=\frac{H}{H_{\mathrm{limit}}}.
\]

The default warning threshold is 0.8.

The status labels are:

- `below_limit`
- `approaching_limit`
- `at_or_above_limit`

These labels refer to adopted screening criteria,
not observed physical breaking states.

## Theory selection

Candidate theories are recommended using configurable
thresholds.

Default screening settings:

| Parameter | Default |
|---|---:|
| Linear ka limit | 0.05 |
| Linear H/h limit | 0.1 |
| Linear Ursell limit | 1.0 |
| Cnoidal Ursell threshold | 26.0 |
| Cnoidal relative depth limit | 0.1 |
| Higher-order ka threshold | 0.3 |
| Breaking warning ratio | 0.8 |

These values are heuristic screening settings.
They are not universal accuracy or validity boundaries.

## Basic usage

```python
from fluidmec.waves import assess_wave_applicability

report = assess_wave_applicability(
    wave_height=2.0,
    period=8.0,
    depth=20.0,
)

print(report["recommended_theory"])
print(report["ursell_number"])
print(report["breaking_utilisation"])
```

## Custom thresholds

```python
from fluidmec.waves import recommend_wave_theory

theory = recommend_wave_theory(
    wave_height=2.0,
    wavelength=100.0,
    depth=20.0,
    linear_ka_limit=0.1,
    linear_ursell_limit=3.0,
)
```

## Vectorised assessment

```python
import numpy as np

from fluidmec.waves import assess_wave_applicability

depths = np.linspace(2.0, 100.0, 200)

report = assess_wave_applicability(
    wave_height=1.0,
    period=8.0,
    depth=depths,
)

print(report["breaking_utilisation"])
```

## Numerical stability

The Ursell number is evaluated logarithmically to
reduce premature overflow.

Miche's limiting wave height uses its shallow-water
asymptote for sufficiently small kh.

The implementation validates inputs, rejects
nonfinite outputs and supports NumPy broadcasting.

## Assumptions and limitations

- Regular progressive surface gravity waves.
- No explicit background-current correction.
- Local water depth and wavelength.
- Linear dispersion estimates the wavelength.
- Strong nonlinearity may invalidate that estimate.
- Breaking criteria are approximate.
- Bathymetric slope and wave history are not modelled.
- No direct breaking-wave or turbulence simulation.
- Candidate theory recommendations are heuristic.
- No structural safety or final design certification.

## Scientific validation

Validation includes analytical benchmarks, deep-water
and shallow-water asymptotes, dimensionless scale
invariance, threshold boundaries, vectorised inputs,
numerical stability and dispersion consistency.

## Visualisation

Run:

```bash
python examples/wave_applicability_example.py
```

The generated dashboard is saved to:

`outputs/wave_applicability_analysis.png`

## API reference

::: fluidmec.waves.applicability
    options:
      members: true
      show_root_heading: false
      show_source: true
      filters:
        - "!^_"

## References

Miche, R. (1944).
Mouvements ondulatoires de la mer en profondeur
constante ou decroissante.

Dean, R. G. and Dalrymple, R. A. (1991).
Water Wave Mechanics for Engineers and Scientists.
World Scientific.

US Army Corps of Engineers.
Coastal Engineering Manual, EM 1110-2-1100.

