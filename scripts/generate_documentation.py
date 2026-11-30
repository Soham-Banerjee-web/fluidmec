from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
API = DOCS / "api"
JS = DOCS / "javascripts"

DOCS.mkdir(exist_ok=True)
API.mkdir(exist_ok=True)
JS.mkdir(exist_ok=True)


def write_page(filename, content):
    path = DOCS / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")
    print(f"[CREATED] {path.relative_to(ROOT)}")


# ==================================================
# HOME PAGE
# ==================================================

write_page(
    "index.md",
    r"""
# Fluidmec

**A scientific Python library for fluid mechanics.**

Fluidmec provides reusable engineering calculations,
physical validation and numerical methods for students,
engineers and researchers.

[Get Started](installation.md){ .md-button .md-button--primary }
[API Reference](api/dimensionless.md){ .md-button }
[GitHub](https://github.com/Soham-Banerjee-web/fluidmec){ .md-button }

## Installation

```bash
pip install fluidmec
```

## Quick Example

```python
from fluidmec.core import reynolds_number

Re = reynolds_number(
    velocity=2.0,
    length=0.5,
    kinematic_viscosity=1e-6
)

print(Re)
```

Expected output:

```text
1000000.0
```

## Available Modules

<div class="grid cards" markdown>

-   :material-calculator: **Dimensionless Numbers**

    ---

    Reynolds, Froude, Richardson, Weber, Strouhal
    and Keulegan-Carpenter numbers.

    [Explore module](api/dimensionless.md)

-   :material-water: **Fluid Properties**

    ---

    Density, viscosity, reduced gravity and
    specific weight.

    [Explore module](api/properties.md)

-   :material-gauge: **Hydrostatics**

    ---

    Pressure distributions, hydrostatic forces
    and centres of pressure.

    [Explore module](api/hydrostatics.md)

-   :material-lightning-bolt: **Energy Conservation**

    ---

    Bernoulli equation, energy heads and
    ideal discharge calculations.

    [Explore module](api/bernoulli.md)

-   :material-pipe: **Pipe Flow**

    ---

    Darcy friction factors, Colebrook-White solver,
    pressure losses and pump power.

    [Explore module](api/pipe_flow.md)

-   :material-waves: **Open Channel Flow**

    ---

    Manning equation, normal depth, critical depth
    and hydraulic jumps.

    [Explore module](api/open_channel.md)

</div>

## Mathematical Foundations

### Reynolds Number

$$
Re = \frac{|U|L}{\nu}
$$

### Froude Number

$$
Fr = \frac{|U|}{\sqrt{gL}}
$$

### Hydrostatic Pressure

$$
p = p_0 + \rho gh
$$

### Bernoulli Equation

$$
\frac{p}{\rho g}+\frac{U^2}{2g}+z
=\text{constant}
$$

## Design Principles

- SI units
- NumPy vectorisation
- Physical input validation
- Reproducible calculations
- Modular architecture
- Automated testing

!!! warning "Development status"
    Fluidmec is under active development.
    Independent engineering verification is required
    before safety-critical applications.

## Author

Developed by Soham Banerjee.

The project combines computer science, scientific
computing and engineering fluid mechanics.

## Project Links

- [PyPI](https://pypi.org/project/fluidmec/)
- [GitHub](https://github.com/Soham-Banerjee-web/fluidmec)
""",
)


# ==================================================
# INSTALLATION
# ==================================================

write_page(
    "installation.md",
    """
# Installation

## Install from PyPI

```bash
pip install fluidmec
```

## Verify installation

```python
import fluidmec

print(fluidmec.__version__)
```

## Development installation

```bash
git clone https://github.com/Soham-Banerjee-web/fluidmec.git
cd fluidmec
python -m pip install -e ".[dev]"
```

## Documentation dependencies

```bash
python -m pip install -e ".[docs]"
```

## Run tests

```bash
python -m pytest --disable-plugin-autoload -q
```

## Units

Fluidmec uses SI units unless explicitly stated otherwise.

| Quantity | Unit |
|---|---|
| Length | m |
| Velocity | m/s |
| Density | kg/m³ |
| Pressure | Pa |
| Dynamic viscosity | Pa·s |
| Kinematic viscosity | m²/s |
| Force | N |
| Discharge | m³/s |
| Gravity | m/s² |
| Power | W |
""",
)


# ==================================================
# QUICK START
# ==================================================

write_page(
    "quickstart.md",
    r"""
# Quick Start

## Reynolds Number

```python
from fluidmec.core import reynolds_number

Re = reynolds_number(2.0, 0.5, 1e-6)
print(Re)
```

$$
Re = \frac{|U|L}{\nu}
$$

## Hydrostatic Pressure

```python
from fluidmec.core import hydrostatic_pressure

p = hydrostatic_pressure(
    depth=10,
    density=1000
)

print(p)
```

Expected pressure: 98100 Pa using $g=9.81$ m/s².

## Bernoulli Equation

```python
from fluidmec.core import bernoulli_pressure

p2 = bernoulli_pressure(
    pressure_1=150000,
    velocity_1=2,
    velocity_2=8,
    density=1000
)

print(p2)
```

Expected pressure: 120000 Pa for equal elevations.

## Pipe Flow

```python
from fluidmec.core import colebrook_friction_factor

f = colebrook_friction_factor(
    reynolds_number=100000,
    relative_roughness=0.001
)

print(f)
```

Expected Darcy friction factor: approximately 0.0221745.

## Open Channel Flow

```python
from fluidmec.core import critical_depth

yc = critical_depth(unit_discharge=4)

print(yc)
```

$$
y_c = \left(\frac{q^2}{g}\right)^{1/3}
$$

This expression applies to a rectangular channel.

## Vectorised Calculations

```python
import numpy as np
from fluidmec.core import reynolds_number

velocity = np.array([1.0, 2.0, 3.0])

Re = reynolds_number(
    velocity,
    length=1.0,
    kinematic_viscosity=1e-6
)

print(Re)
```

Most direct engineering calculations support NumPy arrays.
Individual numerical solvers may require scalar inputs.
""",
)


# ==================================================
# AUTOMATIC API DOCUMENTATION
# ==================================================

MODULES = {
    "constants": "Physical Constants",
    "dimensionless": "Dimensionless Numbers",
    "properties": "Fluid Properties",
    "boundary_layer": "Boundary Layers",
    "hydrostatics": "Hydrostatics",
    "hydrostatic_forces": "Hydrostatic Forces",
    "bernoulli": "Bernoulli Equation",
    "continuity": "Continuity and Mass Conservation",
    "pipe_flow": "Pipe Flow",
    "open_channel": "Open Channel Flow",
}

for module, title in MODULES.items():
    source = (
        ROOT / "src" / "fluidmec" / "core" / f"{module}.py"
    )

    if not source.is_file():
        raise FileNotFoundError(source)

    write_page(
        f"api/{module}.md",
        f"""
# {title}

## Module Reference

::: fluidmec.core.{module}
    options:
      members: true
      show_root_heading: false
      show_source: true
      filters:
        - "!^_"
""",
    )


# ==================================================
# ENGINEERING VALIDATION
# ==================================================

write_page(
    "validation.md",
    r"""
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
""",
)


# ==================================================
# ROADMAP
# ==================================================

write_page(
    "roadmap.md",
    """
# Development Roadmap

## Fluidmec v0.1.0

Initial core fluid mechanics release.

- Dimensionless numbers
- Fluid properties
- Hydrostatics
- Hydrostatic forces
- Bernoulli equation
- Continuity
- Pipe flow
- Open channel flow

## Planned Releases

| Version | Planned development |
|---|---|
| v0.2.0 | Wave mechanics |
| v0.3.0 | Hydrodynamic loading |
| v0.4.0 | Sediment transportation |
| v0.5.0 | Buoyancy-driven flows |
| v0.6.0 | Numerical methods |
| v0.7.0 | Mesh generation |
| v0.8.0 | CFD solvers |
| v0.9.0 | Visualisation and machine learning |
| v1.0.0 | Stable scientific computing release |

Future version numbers and scope are provisional.

## Long-term Vision

Develop a reusable scientific Python ecosystem
for fluid mechanics, coastal engineering,
offshore engineering and computational fluid dynamics.
""",
)


# ==================================================
# MATHJAX CONFIGURATION
# ==================================================

write_page(
    "javascripts/mathjax.js",
    r"""
window.MathJax = {
    tex: {
        inlineMath: [["\\(", "\\)"]],
        displayMath: [["\\[", "\\]"]],
        processEscapes: true
    },
    options: {
        ignoreHtmlClass: ".*|",
        processHtmlClass: "arithmatex"
    }
};
""",
)


# ==================================================
# CHANGELOG
# ==================================================

changelog = ROOT / "CHANGELOG.md"

if changelog.exists():
    shutil.copyfile(changelog, DOCS / "changelog.md")
    print("[CREATED] docs/changelog.md")
else:
    write_page(
        "changelog.md",
        "# Changelog\n\n## v0.1.0\n\nInitial release.",
    )

print("\nFluidmec documentation generation complete.")
