
# Wave Energy and Power

The `fluidmec.waves.energy` module calculates mean
wave energy density, energy transport and simplified
wave energy conversion.

## Regular wave energy

For a regular progressive linear wave, the mean
potential and kinetic energies are equal:

\[
E_P=E_K=\frac{1}{16}\rho gH^2.
\]

The total mean wave energy per unit horizontal area is

\[
E=\frac18\rho gH^2.
\]

Energy density is expressed in J/m².

## Wave energy flux

Wave energy propagates at the group velocity:

\[
P=Ec_g.
\]

The energy flux is expressed in W/m of wave crest width.

For finite water depth,

\[
c_g=\frac{\omega}{2k}
\left(1+\frac{2kh}{\sinh(2kh)}\right).
\]

## Deep-water approximation

\[
P=\frac{\rho g^2H^2T}{32\pi}.
\]

## Shallow-water approximation

\[
P=\frac18\rho gH^2\sqrt{gh}.
\]

## Irregular waves

For spectral significant wave height Hm0,

\[
E=\frac1{16}\rho gH_{m0}^2.
\]

For deep-water irregular waves,

\[
P=\frac{\rho g^2H_{m0}^2T_e}{64\pi}.
\]

The energy period Te is defined using spectral moments
as m(-1)/m0.

Regular wave height and significant wave height must
not be interchanged.

## Basic usage

```python
from fluidmec.waves import (
    wave_energy_density,
    wave_power_from_period,
)

energy = wave_energy_density(2.0)

power = wave_power_from_period(
    wave_height=2.0,
    period=8.0,
    depth=20.0,
)
```

## Irregular-wave power

```python
from fluidmec.waves import (
    deep_water_irregular_wave_power,
)

power = deep_water_irregular_wave_power(
    significant_wave_height=2.0,
    energy_period=8.0,
)
```

## Simplified energy conversion

```python
from fluidmec.waves import wave_converter_power

converted = wave_converter_power(
    incident_wave_power=20000.0,
    capture_width=10.0,
    efficiency=0.3,
)
```

The converted power is 60000 W.

Capture width represents effective hydrodynamic
capture width, not necessarily geometric device width.

## Numerical stability

Energy calculations use square-root scaling to reduce
premature overflow from directly squaring wave height.

Finite-depth power calculations reuse the validated
dispersion and group velocity modules.

All public functions support NumPy broadcasting.
Nonfinite inputs and outputs are rejected.

## Assumptions and limitations

- Linear small-amplitude surface gravity waves.
- Constant fluid density and local water depth.
- No background current.
- No wave breaking, dissipation or reflection.
- No directional wave spectrum.
- Deep-water irregular-wave power requires an
  appropriate spectral energy period.
- The converter model does not predict device
  hydrodynamics or actual electrical performance.
- Deep- and shallow-water approximations must be
  assessed by the caller.

## Scientific validation

Tests include:

- Analytical energy expressions.
- Kinetic and potential energy equipartition.
- Numerical integration of kinetic energy.
- Numerical integration of pressure work.
- Deep-water and shallow-water limits.
- Regular and irregular wave conventions.
- NumPy broadcasting.
- Numerical overflow rejection.

## Visualisation

Run:

```bash
python examples/wave_energy_example.py
```

Generated output:

`outputs/wave_energy_analysis.png`

## API reference

::: fluidmec.waves.energy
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
