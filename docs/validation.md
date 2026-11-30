# Engineering Validation

Fluidmec aims to verify engineering calculations
against analytical solutions, conservation principles
and established mathematical formulations.

## Reference Benchmarks

| Calculation | Reference result |
|---|---:|
| Reynolds number | 1000000 |
| Hydrostatic pressure | 98100 Pa |
| Bernoulli downstream pressure | 120000 Pa |
| Laminar Darcy factor at Re = 1000 | 0.064 |
| Colebrook factor at Re = 100000 and roughness ratio 0.001 | 0.0221745 |

See the Quick Start guide and release verification
script for benchmark inputs.

## Conservation Principles

### Mass conservation

$$
\dot{m}=\rho UA
$$

### Energy conservation

$$
H=\frac{p}{\rho g}+\frac{U^2}{2g}+z
$$

### Hydrostatic equilibrium

$$
\frac{dp}{dz}=-\rho g
$$

Here, $z$ is positive upwards.

## Testing Strategy

- Analytical benchmarks
- Invalid input testing
- Scalar and vectorised calculations
- Conservation checks
- Numerical convergence
- Regression testing

## Run Verification

```bash
python scripts/verify_release.py
```

## Coverage

```bash
python -m pytest --disable-plugin-autoload -p pytest_cov.plugin --cov=fluidmec.core --cov-report=term-missing
```

!!! note
    Code coverage does not establish physical accuracy
    or suitability for every engineering application.

!!! warning
    Independent validation is required for
    safety-critical engineering decisions.
