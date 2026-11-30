# Fluidmec
Experimental Python library for fluid mechanics. Not validated for engineering design.

## Setup
Create a virtual environment, activate it, then run `python -m pip install -e ".[dev]"` and `python -m pytest`.

```python
from fluidmec.core import reynolds_number
print(reynolds_number(2, 0.5, 1e-6))
```
SI units are required. Only scalar Reynolds number is implemented; other namespaces are placeholders. Package name and license are pending confirmation.


[![PyPI version](https://img.shields.io/pypi/v/fluidmec)](https://pypi.org/project/fluidmec/)
[![Python versions](https://img.shields.io/pypi/pyversions/fluidmec)](https://pypi.org/project/fluidmec/)
[![Downloads](https://pepy.tech/badge/fluidmec)](https://pepy.tech/project/fluidmec)
[![License](https://img.shields.io/pypi/l/fluidmec)](https://github.com/Soham-Banerjee-web/fluidmec/blob/main/LICENSE)
