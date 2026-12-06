# Fluidmec

**Scientific Python tools for fluid mechanics and computational engineering.**

[![PyPI](https://img.shields.io/pypi/v/fluidmec)](https://pypi.org/project/fluidmec/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://pypi.org/project/fluidmec/)
[![License](https://img.shields.io/github/license/Soham-Banerjee-web/fluidmec)](https://github.com/Soham-Banerjee-web/fluidmec/blob/main/LICENSE)
[![Documentation](https://img.shields.io/badge/docs-online-blue)](https://soham-banerjee-web.github.io/fluidmec/)
[![Development status](https://img.shields.io/badge/status-early%20development-orange)](https://pypi.org/project/fluidmec/)

[Documentation](https://soham-banerjee-web.github.io/fluidmec/) · [PyPI](https://pypi.org/project/fluidmec/) · [Source code](https://github.com/Soham-Banerjee-web/fluidmec) · [Report an issue](https://github.com/Soham-Banerjee-web/fluidmec/issues)

## Overview

Fluidmec is an open-source Python library designed to make fundamental fluid mechanics calculations reusable, transparent and reproducible. It provides a modular interface to engineering equations and selected numerical solvers, reducing the need to repeatedly implement standard calculations from scratch.

The project is intended for students, researchers and engineers working in hydraulics, coastal and offshore engineering, hydrodynamics and scientific computing. Its long-term goal is to extend these foundations towards numerical modelling and computational fluid dynamics (CFD).

> **Development status:** Version 0.3.0 extends core fluid mechanics and linear wave theory to offshore hydrodynamic loading, parametric jacket modelling and engineering visualisation. The release is prepared for publication; full CFD solvers and machine-learning models remain planned capabilities.

## Installation

Install the latest published version from PyPI:

```bash
python -m pip install fluidmec
```

Once v0.3.0 is published, pin the version for reproducible environments:

```bash
python -m pip install fluidmec==0.3.0
```

Install optional plotting and animation dependencies:

```bash
python -m pip install "fluidmec[visualization]"
```

Verify your installation:

```python
import fluidmec
print(fluidmec.__version__)
```

## Quick start

```python
from fluidmec.core import reynolds_number, froude_number, hydrostatic_pressure

Re = reynolds_number(2.0, 0.5, 1e-6)
Fr = froude_number(2.0, 0.5)
p = hydrostatic_pressure(depth=10.0, density=1000.0)

print(f"Reynolds number: {Re:.0f}")
print(f"Froude number: {Fr:.3f}")
print(f"Gauge pressure: {p:.0f} Pa")
```

Expected output:

```text
Reynolds number: 1000000
Froude number: 0.903
Gauge pressure: 98100 Pa
```

## Capabilities

| Module | Available calculations |
|---|---|
| `core.constants` | Physical constants and reference fluid properties |
| `core.dimensionless` | Reynolds, Froude, Richardson, Weber, Strouhal and Keulegan–Carpenter numbers; vortex shedding frequency |
| `core.properties` | Density, dynamic and kinematic viscosity, reduced gravity, specific weight and specific gravity |
| `core.boundary_layer` | Stokes oscillatory boundary-layer thickness |
| `core.hydrostatics` | Gauge and absolute pressure, pressure head, pressure differences and stratified pressure |
| `core.hydrostatic_forces` | Plane-surface forces, centres of pressure, gate forces, moments and buoyancy |
| `core.bernoulli` | Energy heads, Bernoulli pressure and velocity, Torricelli velocity and ideal discharge |
| `core.continuity` | Mass and volume flow rates, cross-sectional geometry, continuity and Venturi discharge |
| `core.pipe_flow` | Darcy friction factors, Colebrook–White iteration, Haaland and Swamee–Jain approximations, head loss and pump power |
| `core.open_channel` | Channel geometry, Manning and Chézy equations, normal and critical depth, hydraulic jumps and flow classification |

### Wave mechanics and offshore hydrodynamics

| Module | Available calculations |
|---|---|
| `waves.parameters`, `waves.dispersion` | Wave parameters, finite-depth dispersion, wavelength and wavenumber |
| `waves.velocity`, `waves.airy`, `waves.kinematics` | Phase and group velocity, linear wave fields, particle velocities and accelerations |
| `waves.pressure`, `waves.energy`, `waves.applicability` | Wave pressure, energy transport and linear-theory applicability checks |
| `hydrodynamics.morison`, `hydrodynamics.coefficients` | Drag and inertia loads, flow-regime parameters and coefficient relationships |
| `hydrodynamics.wave_current`, `hydrodynamics.orientation` | Combined wave-current loading and three-dimensional normal-flow projections |
| `hydrodynamics.distributed`, `hydrodynamics.moments` | Distributed loads, numerical quadrature, base shear, overturning and torsion |
| `hydrodynamics.phase_loading` | Spatial phase differences, simultaneous load histories, peak refinement and directional envelopes |
| `hydrodynamics.jacket` | Parametric jacket geometry, connectivity and member-group loading |
| `visualization` | Wave fields, particle orbits, jacket geometry, force vectors, load histories, convergence plots, dashboards and animations |

## Engineering examples

### Vectorised Reynolds number calculations

```python
import numpy as np
from fluidmec.core import reynolds_number

velocity = np.array([0.5, 1.0, 2.0, 4.0])
Re = reynolds_number(velocity, length=0.1, kinematic_viscosity=1e-6)
print(Re)
# [ 50000. 100000. 200000. 400000.]
```

### Pipe flow and friction losses

```python
from fluidmec.core import reynolds_number, colebrook_friction_factor, darcy_head_loss

U, D, L = 2.0, 0.1, 50.0
Re = reynolds_number(U, D, 1e-6)
f = colebrook_friction_factor(Re, relative_roughness=0.001)
hf = darcy_head_loss(f, L, D, U)
print(f"Darcy friction factor: {f:.6f}")
print(f"Head loss: {hf:.3f} m")
```

The Colebrook–White solver is intended for turbulent pipe flow within its documented input limits. The friction factor is the Darcy factor, not the Fanning factor.

### Open-channel hydraulics

```python
from fluidmec.core import normal_depth, critical_depth

Q = 5.0       # m³/s
b = 3.0       # m
yn = normal_depth(discharge=Q, bed_width=b, slope=0.001, roughness=0.015)
yc = critical_depth(unit_discharge=Q / b)
print(f"Normal depth: {yn:.3f} m")
print(f"Critical depth: {yc:.3f} m")
```

This example assumes a rectangular prismatic channel. Normal depth is calculated for steady uniform flow.

### Hydrostatic loading

```python
from fluidmec.core import rectangular_gate_force, rectangular_gate_centre_of_pressure

force = rectangular_gate_force(width=2.0, length=3.0, density=1000.0)
depth = rectangular_gate_centre_of_pressure(width=2.0, length=3.0)
print(f"Resultant force: {force:.0f} N")
print(f"Centre of pressure: {depth:.2f} m below the surface")
# 88290 N; 2.00 m
```

The gate is vertical, with its upper edge at the free surface.

### Morison loading on a fixed circular member

```python
from fluidmec.hydrodynamics import morison_force_components

loads = morison_force_components(
    velocity=2.0,
    acceleration=0.5,
    diameter=4.0,
    drag_coefficient=1.0,
    inertia_coefficient=2.0,
    density=1025.0,
)
print(loads)  # Drag, inertia and total force per unit length (N/m)
```

The velocity and acceleration are normal to the member axis. The formulation assumes a fixed slender circular member with prescribed coefficients.

### Offshore jacket loading and visualisation

```python
import numpy as np
from fluidmec.hydrodynamics import generate_jacket, jacket_load_history
from fluidmec.visualization import plot_hydrodynamic_dashboard

jacket = generate_jacket(
    depth=40.0,
    base_width=30.0,
    base_length=30.0,
    bays=2,
    column_diameter=4.0,
    horizontal_diameter=1.5,
    brace_diameter=2.0,
)

result = jacket_load_history(
    jacket,
    time=np.linspace(0, 8, 128, endpoint=False),
    wave_height=2.0,
    period=8.0,
    current_velocity=1.0,
    wave_direction=30.0,
    points=16,
)

print(f"Peak sampled base shear: {np.max(result['base_shear']) / 1e6:.3f} MN")
print(f"Peak sampled overturning: {np.max(result['overturning']) / 1e6:.3f} MN m")
fig, axes = plot_hydrodynamic_dashboard(jacket, result)
fig.savefig("jacket_dashboard.png", dpi=200)
```

This is an illustrative hydrodynamic load calculation, not a structural design assessment. Refine spatial and temporal resolution for engineering applications.

## Mathematical foundations

Selected governing relationships implemented in Fluidmec:

| Relationship | Equation | Scope |
|---|---|---|
| Reynolds number | $Re=\frac{\lvert U\rvertL}{\nu}$ | Inertial-to-viscous force ratio |
| Froude number | $Fr=\frac{\lvert U\rvert}{\sqrt{gL}}$ | Inertial-to-gravitational effects |
| Hydrostatic gauge pressure | $p=\rho gh$ | Constant-density static fluid |
| Bernoulli equation | $\frac{p}{\rho g}+\frac{U^2}{2g}+z=\mathrm{constant}$ | Steady, incompressible, inviscid flow along a streamline |
| Mass flow rate | $\dot m=\rho UA$ | Uniform or representative section velocity and density |
| Darcy–Weisbach loss | $h_f=f\frac{L}{D}\frac{U^2}{2g}$ | Distributed pipe friction |
| Manning equation | $Q=\frac{1}{n}AR_h^{2/3}S^{1/2}$ | Steady uniform open-channel flow in SI units |
| Critical depth | $y_c=\left(\frac{q^2}{g}\right)^{1/3}$ | Rectangular channel, conventional energy coefficient of unity |

| Linear wave dispersion | $\omega^2=gk\tanh(kh)$ | Small-amplitude waves in still water |
| Morison drag | $f_D=\frac12\rho C_D D u_n\lvert u_n\rvert$ | Fixed slender circular member; normal flow |
| Morison inertia | $f_I=\rho C_M\frac{\pi D^2}{4}a_n$ | Prescribed normal fluid acceleration |
| Distributed moment | $\mathbf M=\int(\mathbf r-\mathbf r_0)\times\mathbf f\,ds$ | Moment about a specified reference point |

Consult the [API documentation](https://soham-banerjee-web.github.io/fluidmec/) for function-specific assumptions, input constraints and numerical limitations.

## Units and numerical conventions

Fluidmec uses SI units unless explicitly documented otherwise. Temperatures in the water-property correlations are expressed in degrees Celsius; gate inclination angles are expressed in degrees.

| Quantity | Unit |
|---|---|
| Length, depth, head | m |
| Velocity | m/s |
| Density | kg/m³ |
| Pressure | Pa |
| Dynamic viscosity | Pa·s |
| Kinematic viscosity | m²/s |
| Volume flow rate | m³/s |
| Mass flow rate | kg/s |
| Force | N |
| Power | W |
| Force per unit length | N/m |
| Moment | N·m |
| Wave period | s |
| Wavenumber | rad/m |

Many direct calculations accept NumPy arrays and support broadcasting. Some iterative solvers require scalar inputs. Inputs must be dimensionally consistent; automatic unit conversion is not assumed.

## Modelling assumptions and limitations

Linear wave theory uses the still-water level as the vertical origin and the seabed at negative water depth. Directional wave angles are measured in degrees from positive x towards positive y; wave phase is in radians. Combined wave-current loading superposes a prescribed steady current on linear wave kinematics, without Doppler correction or current-induced changes to dispersion. Member loads use normal velocity and acceleration, and structural resultants are formed by simultaneous signed vector summation before calculating magnitudes.

The current release does not model structural dynamics, diffraction, wake shielding, fatigue, instantaneous wetting and drying, or full CFD. Hydrodynamic coefficients must be selected for the applicable physical regime. Results require independent engineering assessment.

## Verification and software quality

### v0.3.0 release-candidate metrics

| Metric | Value |
|---|---:|
| Core public API components | 82 |
| Wave mechanics public API components | 91 |
| Hydrodynamics public API components | 85 |
| Visualisation public API components | 26 |
| Intended total public API components | 284 |
| Passing tests in reported local regression | 6,383 |
| Measured statement coverage | 99.15% |
| Minimum release coverage threshold | 95% |

These test metrics describe a reported local regression run, not a guarantee of identical results on every platform. API counts describe the intended release scope.

The development approach emphasises:

- Analytical reference calculations and conservation checks.
- Input validation and tests for invalid physical parameters.
- Scalar and vectorised regression tests.
- Numerical convergence and solver consistency checks.
- Automated cross-platform testing and reproducible builds.

Selected analytical reference cases:

| Benchmark | Reference value |
|---|---:|
| Reynolds number: U = 2 m/s, L = 0.5 m, ν = 10⁻⁶ m²/s | 1,000,000 |
| Hydrostatic gauge pressure: h = 10 m, ρ = 1000 kg/m³, g = 9.81 m/s² | 98,100 Pa |
| Bernoulli downstream pressure: p₁ = 150 kPa, U₁ = 2 m/s, U₂ = 8 m/s, equal elevations, ρ = 1000 kg/m³ | 120,000 Pa |
| Laminar Darcy friction factor: Re = 1000 | 0.064 |
| Colebrook–White factor: Re = 100,000, ε/D = 0.001 | ≈ 0.0221745 |

These are reference targets, not a claim of independent experimental validation. Consult the CI logs for current test results.

## Documentation

The [Fluidmec documentation](https://soham-banerjee-web.github.io/fluidmec/) provides installation guidance, worked examples, API references, engineering validation notes and the development roadmap. Documentation is built using MkDocs and MkDocstrings and deployed through GitHub Actions.

## Development setup

Python 3.10 or later is required. NumPy is a core dependency; Matplotlib and Pillow are optional visualisation dependencies and are needed for the complete rendering test suite.

```bash
git clone https://github.com/Soham-Banerjee-web/fluidmec.git
cd fluidmec
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install development dependencies and run checks:

```bash
python -m pip install -e ".[dev,visualization,docs]"
python -m pytest --disable-plugin-autoload -q
python scripts/verify_release.py
python -m ruff check src tests
```

Coverage and documentation:

```bash
python -m pytest --disable-plugin-autoload -p pytest_cov.plugin --cov=fluidmec --cov-report=term-missing --cov-fail-under=95
python -m pip install -e ".[docs]"
python -m mkdocs build --strict
python -m mkdocs serve
```

## Roadmap

| Version | Planned scope | Status |
|---|---|---|
| 0.1.0 | Core fluid mechanics and hydraulics | Released |
| 0.2.0 | Linear wave theory, dispersion and wave kinematics | Released |
| 0.3.0 | Offshore hydrodynamics, jacket loading and advanced visualisation | Release prepared |
| 0.4.0 | Sediment transport and settling | Planned |
| 0.5.0 | Buoyancy-driven and stratified flows | Planned |
| 0.6.0 | Numerical methods | Planned |
| 0.7.0 | Mesh and spatial discretisation tools | Planned |
| 0.8.0 | CFD solvers | Planned |
| 0.9.0 | Visualisation and machine-learning integration | Planned |
| 1.0.0 | Stable scientific API | Long-term goal |

Future version numbers and scope are provisional.

<!-- sediment-v040-start -->

## Sediment Transport and Morphodynamics

Fluidmec v0.4.0 introduces a comprehensive sediment
transport and morphodynamics package for coastal,
offshore, hydraulic and environmental engineering.

### Sediment capabilities

| Category | Capabilities |
|---|---|
| Particle properties | Geometry, density and dimensionless parameters |
| Settling velocity | Stokes, Newton and Ferguson-Church models |
| Particle drag | Drag correlations and iterative force-balance solvers |
| Incipient motion | Shields parameter and critical shear stress |
| Bedload transport | Meyer-Peter-Muller and Wong-Parker models |
| Suspended transport | Rouse number, turbulent diffusion and sediment discharge |
| Concentration profiles | Analytical Rouse profiles and sediment inventories |
| Sediment exchange | Cohesive erosion, deposition and conservative exchange |
| Morphodynamics | Conservative one-dimensional Exner finite-volume solver |
| Visualisation | Scientific plots, regime maps, dashboards and animations |

### Installation

```bash
pip install fluidmec
```

For scientific plotting and animations:

```bash
pip install "fluidmec[visualization]"
```

### Particle settling example

```python
from fluidmec.sediment import (
    ferguson_church_settling_velocity,
)

ws = ferguson_church_settling_velocity(
    diameter=0.0005,
    particle_density=2650,
    fluid_density=1000,
    kinematic_viscosity=1e-6,
)

print(f"Settling velocity: {ws:.6f} m/s")
```

### Rouse concentration profile

```python
import numpy as np

from fluidmec.sediment import rouse_concentration

z = np.linspace(0.25, 5, 301)

concentration = rouse_concentration(
    z,
    5,
    0.25,
    0.001,
    1,
)
```

### Morphodynamic simulation

```python
import numpy as np

from fluidmec.sediment import solve_exner_1d

x = np.arange(100) + 0.5

initial = 0.2 * np.sin(2 * np.pi * x / 100)

result = solve_exner_1d(
    initial,
    1,
    0.4,
    0.012,
    1000,
    100,
)
```

### Scientific visualisation

```python
from fluidmec.visualization import (
    plot_morphodynamic_surface,
)

fig, ax = plot_morphodynamic_surface(x, result)

fig.savefig("morphodynamics.png", dpi=300)
```

### Public API architecture

| Namespace | Public components |
|---|---:|
| Core fluid mechanics | 82 |
| Wave mechanics | 91 |
| Hydrodynamic loading | 85 |
| Scientific visualisation | 38 |
| Sediment transport | 94 |
| Total | 390 |

### Scientific verification

The sediment package includes analytical benchmarks,
force-balance checks, conservation tests, numerical
stability verification and grid-convergence studies.

These checks establish implementation correctness
for the tested mathematical models and assumptions.
They do not replace independent experimental or
field validation.

The current morphodynamic solver represents
one-dimensional bed evolution with a simplified
transport closure. Fluidmec is not currently a
general-purpose Navier-Stokes CFD solver.

<!-- sediment-v040-end -->

## Contributing

Contributions from engineers, researchers and software developers are welcome. Proposed engineering functions should include governing equations, physical assumptions, units, applicable regimes, references and reproducible tests.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines. Report bugs and feature requests through [GitHub Issues](https://github.com/Soham-Banerjee-web/fluidmec/issues).

## Citation

If Fluidmec supports your research, please cite the software and specify the version used. See [CITATION.cff](CITATION.cff) for citation metadata.

```bibtex
@software{banerjee_fluidmec_2026,
  author  = {Banerjee, Soham},
  title   = {Fluidmec: A Scientific Python Library for Fluid Mechanics},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/Soham-Banerjee-web/fluidmec}
}
```

## Further reading

The following standard texts provide background for the engineering concepts addressed by the library:

- White, F. M. — *Fluid Mechanics*.
- Chow, V. T. — *Open-Channel Hydraulics*.
- Colebrook, C. F. (1939) — *Turbulent Flow in Pipes, with Particular Reference to the Transition Region Between the Smooth and Rough Pipe Laws*.

- Dean, R. G. and Dalrymple, R. A. — *Water Wave Mechanics for Engineers and Scientists*.
- Morison, J. R. et al. (1950) — *The Force Exerted by Surface Waves on Piles*.

These are suggested background references, not a complete function-by-function provenance record.

## Licence

Distributed under the MIT License. See [LICENSE](LICENSE) for details.

## Engineering disclaimer

Fluidmec is early-stage scientific software provided without warranty. Users are responsible for verifying assumptions, units, numerical accuracy and applicability to their specific engineering problems. It is not certified for safety-critical design or regulatory compliance.

## Author

**Soham Banerjee** — Developer and maintainer.

Computer Science graduate and MSc Engineering Fluid Mechanics student at Imperial College London. Fluidmec is an independent project connecting scientific computing, software engineering and fluid mechanics; it is not an official Imperial College London product.

[GitHub](https://github.com/Soham-Banerjee-web) · [Fluidmec on PyPI](https://pypi.org/project/fluidmec/) · [Documentation](https://soham-banerjee-web.github.io/fluidmec/)

<!-- fluidmec-release-summary:start -->

## Release v0.5.0

| Module | Public APIs |
|---|---:|
| Core Fluid Mechanics | 82 |
| Wave Mechanics | 91 |
| Hydrodynamic Loading | 85 |
| Sediment Transport | 94 |
| Buoyancy-Driven Flows | 108 |
| Scientific Visualization | 50 |
| **Total** | **510** |

### Software verification

- 7,755 automated regression tests passed.
- 99.10% measured statement coverage.
- Analytical and numerical verification benchmarks.
- Scientific visualization and reproducible examples.

### Installation

```bash
pip install fluidmec==0.5.0
```

With visualization support:

```bash
pip install "fluidmec[visualization]==0.5.0"
```

<!-- fluidmec-release-summary:end -->
