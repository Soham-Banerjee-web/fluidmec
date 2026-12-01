# Fundamental Wave Parameters

The wave parameters module provides geometric and kinematic
relationships for regular surface waves.

## Import

```python
from fluidmec.waves import (
    wave_amplitude,
    wave_number,
    angular_frequency,
    wave_regime,
)
```

## Governing equations

| Quantity | Equation | SI unit |
|---|---|---|
| Amplitude | \(a=H/2\) | m |
| Wave height | \(H=2a\) | m |
| Frequency | \(f=1/T\) | Hz |
| Period | \(T=1/f\) | s |
| Angular frequency | \(\omega=2\pi/T\) | rad/s |
| Wave number | \(k=2\pi/\lambda\) | rad/m |
| Wavelength | \(\lambda=2\pi/k\) | m |
| Wave steepness | \(H/\lambda\) | Dimensionless |
| Dimensionless amplitude | \(ka\) | Dimensionless |
| Relative water depth | \(h/\lambda\) | Dimensionless |
| Dimensionless depth | \(kh\) | Dimensionless |
| Phase velocity | \(c=\lambda/T\) | m/s |

## Wave classification

| Regime | Relative depth |
|---|---|
| Shallow | \(h/\lambda \leq 0.05\) |
| Intermediate | \(0.05 < h/\lambda < 0.5\) |
| Deep | \(h/\lambda \geq 0.5\) |

## Assumptions and limitations

- All dimensional quantities use SI units.
- The amplitude-height relationship assumes sinusoidal waves.
- Wave numbers represent positive magnitudes.
- Water depth, wavelength and period must be positive.
- Wave heights and amplitudes may be zero.
- Scalar and NumPy array inputs are supported.
- Array operations follow NumPy broadcasting rules.
- Wave classification thresholds are engineering conventions.
- The functions do not enforce the linear dispersion relation.
- Wave breaking and nonlinear wave effects are not modelled.
- Phase velocity is distinct from fluid particle velocity.
- Dry-bed conditions are outside the intended domain.

## Example

```python
from fluidmec.waves import (
    wave_number,
    angular_frequency,
    wave_steepness,
    wave_regime,
)

H = 2.0
T = 8.0
L = 80.0
h = 20.0

print(wave_number(L))
print(angular_frequency(T))
print(wave_steepness(H, L))
print(wave_regime(h, L))
```

The example demonstrates parameter relationships using
independently prescribed inputs. It is not a verified
solution of the linear dispersion relation.

## API reference

::: fluidmec.waves.parameters
    options:
      members: true
      show_root_heading: false
      show_source: true
      filters:
        - "!^_"

## References

Dean, R. G., and Dalrymple, R. A. (1991).
*Water Wave Mechanics for Engineers and Scientists*.
World Scientific.
