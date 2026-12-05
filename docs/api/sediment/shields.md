# Shields Parameter and Incipient Sediment Motion

The Shields module provides engineering calculations
for bed shear stress, critical sediment mobility and
the initiation of non-cohesive sediment transport.

## Mathematical formulation

The Shields parameter is

$$
\theta = \frac{\tau_b}{(\rho_p-\rho)gd}
$$

The critical Shields parameter is calculated using
the Soulsby-Whitehouse correlation:

$$
\theta_{cr} =
\frac{0.30}{1+1.2D_*}
+0.055(1-e^{-0.020D_*})
$$

The mobility ratio is

$$
M = \frac{\theta}{\theta_{cr}}
$$

A mobility ratio above unity indicates that motion
is predicted under the adopted threshold model.

## Physical assumptions

- Non-cohesive sediment.
- Positive submerged particle density.
- Newtonian fluid.
- Current-induced bed shear stress.
- Constant fluid properties.
- No explicit bed slope correction.
- No hiding or exposure correction.
- No explicit wave-current interaction.
- All dimensional quantities use SI units.

## Example

```python
from fluidmec.sediment import incipient_motion_analysis

result = incipient_motion_analysis(
    bed_stress=0.4,
    diameter=0.0005,
    particle_density=2650,
    fluid_density=1000,
    kinematic_viscosity=1e-6,
)

print(result["mobility_ratio"])
print(result["motion_status"])
```

## Limitations

The critical Shields parameter represents an empirical
threshold rather than a deterministic particle trajectory.

The correlation should not be applied directly to
cohesive sediment without appropriate corrections.

Bed shear stress should represent the stress relevant
to grain motion, rather than uncorrected total stress
where significant form drag is present.

## API reference

::: fluidmec.sediment.shields
    options:
      show_root_heading: true
      show_source: true

## References

- Shields, A. (1936). Application of similarity
  principles and turbulence research to bed-load movement.
- Soulsby, R. L. and Whitehouse, R. J. S. (1997).
  Threshold of sediment motion in coastal environments.
