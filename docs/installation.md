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
