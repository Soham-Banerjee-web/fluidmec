
import numpy as np

import fluidmec
from fluidmec import core

passed = 0
failed = 0


def check(name, actual, expected, tolerance=1e-7):
    global passed, failed

    success = np.allclose(
        actual,
        expected,
        rtol=tolerance,
        atol=1e-10,
    )

    if success:
        passed += 1
        print(f"[PASS] {name}: {actual}")
    else:
        failed += 1
        print(f"[FAIL] {name}")
        print(f"       Expected: {expected}")
        print(f"       Actual:   {actual}")


print("=" * 65)
print("FLUIDMEC RELEASE VERIFICATION")
print(f"Version: {fluidmec.__version__}")
print("=" * 65)

check(
    "Reynolds number",
    core.reynolds_number(2, 0.5, 1e-6),
    1e6,
)

check(
    "Froude number",
    core.froude_number(3, 2),
    3 / np.sqrt(9.81 * 2),
)

check(
    "Hydrostatic pressure",
    core.hydrostatic_pressure(10, 1000),
    98100,
)

check(
    "Hydrostatic force",
    core.hydrostatic_force(2, 3, 1000),
    58860,
)

check(
    "Buoyancy force",
    core.buoyancy_force(1, 1000),
    9810,
)

check(
    "Dynamic pressure",
    core.dynamic_pressure(5, 1000),
    12500,
)

check(
    "Torricelli velocity",
    core.torricelli_velocity(5),
    np.sqrt(98.1),
)

check(
    "Volumetric discharge",
    core.volumetric_flow_rate(2, 3),
    6,
)

check(
    "Laminar friction factor",
    core.laminar_friction_factor(1000),
    0.064,
)

check(
    "Colebrook friction factor",
    core.colebrook_friction_factor(1e5, 0.001),
    0.0221745359,
)

check(
    "Critical depth",
    core.critical_depth(4),
    (16 / 9.81) ** (1 / 3),
)

check(
    "Sequent depth",
    core.sequent_depth(0.5, 4),
    0.25 * (np.sqrt(129) - 1),
)

# Mass conservation
u2 = core.continuity_velocity(2, 4, 1)

check(
    "Mass conservation",
    u2 * 1,
    2 * 4,
)

# Energy conservation
p2 = core.bernoulli_pressure(
    150000, 2, 8, density=1000
)

check(
    "Bernoulli energy conservation",
    p2 + 0.5 * 1000 * 8**2,
    150000 + 0.5 * 1000 * 2**2,
)

# Hydraulic jump momentum conservation
y1 = 0.5
fr1 = 4
q = fr1 * np.sqrt(9.81 * y1) * y1
y2 = core.sequent_depth(y1, fr1)

check(
    "Momentum conservation",
    core.specific_force(y1, q),
    core.specific_force(y2, q),
)

# Numerical solver residual
f = core.colebrook_friction_factor(1e5, 0.001)

residual = (
    1 / np.sqrt(f)
    + 2 * np.log10(
        0.001 / 3.7
        + 2.51 / (1e5 * np.sqrt(f))
    )
)

check("Colebrook residual", residual, 0)

# Vectorization
check(
    "Vectorized Reynolds number",
    core.reynolds_number([1, 2, 3], 1, 1e-6),
    [1e6, 2e6, 3e6],
)

print("=" * 65)
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Total:  {passed + failed}")
print("=" * 65)

if failed:
    raise SystemExit(1)

print("ENGINEERING VERIFICATION PASSED")
