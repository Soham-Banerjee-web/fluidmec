"""Audit public API exports for Fluidmec v0.4.0."""

import importlib
import inspect
import json
from pathlib import Path

EXPECTED = {
    "core": 82,
    "waves": 91,
    "hydrodynamics": 85,
    "visualization": 38,
    "sediment": 94,
}

inventory = []
total = 0

for namespace, expected in EXPECTED.items():
    module = importlib.import_module(f"fluidmec.{namespace}")

    exports = list(module.__all__)

    assert len(exports) == expected, (
        f"{namespace}: expected {expected}, found {len(exports)}"
    )

    assert len(exports) == len(set(exports)), f"Duplicate exports in {namespace}"

    for name in exports:
        assert hasattr(module, name), f"Missing public export: {namespace}.{name}"

        obj = getattr(module, name)

        signature = None

        if callable(obj):
            try:
                signature = str(inspect.signature(obj))
            except (TypeError, ValueError):
                pass

        inventory.append(
            {
                "namespace": namespace,
                "name": name,
                "type": type(obj).__name__,
                "signature": signature,
                "documented": bool(inspect.getdoc(obj)),
            }
        )

    total += len(exports)

    print(f"{namespace:<20} {len(exports):>4}")

assert total == 390

output = Path("outputs/lesson45")
output.mkdir(parents=True, exist_ok=True)

path = output / "public_api_inventory.json"

path.write_text(
    json.dumps(inventory, indent=2),
    encoding="utf-8",
)

print("-" * 40)
print("Total public exports:", total)
print("API inventory:", path.resolve())
print("PASS: Complete v0.4.0 API audit")
