import time

import numpy as np

from fluidpy.core import reynolds_number

velocities = np.linspace(0, 10, 100_000)

# Scalar implementation

start = time.perf_counter()

scalar_results = np.array([
    reynolds_number(u, 1, 1e-6)
    for u in velocities
])

scalar_time = time.perf_counter() - start

# Vectorised implementation

start = time.perf_counter()

vector_results = reynolds_number(
    velocities, 1, 1e-6
)

vector_time = time.perf_counter() - start

# Verify numerical consistency

np.testing.assert_allclose(
    scalar_results,
    vector_results,
)

print(f"Scalar time: {scalar_time:.6f} s")
print(f"Vector time: {vector_time:.6f} s")
print(f"Speedup: {scalar_time / vector_time:.2f}x")
