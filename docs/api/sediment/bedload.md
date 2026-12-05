# Bedload Sediment Transport

This module implements empirical bedload transport
correlations for non-cohesive sediment.

## Mathematical formulation

The dimensionless bedload transport parameter is

$$
\Phi_b = \frac{q_b}{\sqrt{Rgd^3}}
$$

### Meyer-Peter-Muller

$$
\Phi_b = 8[\max(\theta-0.047,0)]^{1.5}
$$

### Wong-Parker

$$
\Phi_b = 3.97[\max(\theta-0.0495,0)]^{1.5}
$$

### Dimensional transport

$$
q_b = \Phi_b\sqrt{Rgd^3}
$$

The transport rate represents solid sediment volume
per unit channel width.

## Physical assumptions

- Non-cohesive sediment.
- Positive submerged particle density.
- Bedload transport rather than suspended transport.
- Representative sediment grain diameter.
- Grain-related bed shear stress.
- Uniform transport across the channel width.
- Constant transport during cumulative calculations.
- No explicit sediment availability limitation.
- No explicit bed slope or sediment mixture correction.

## Example

```python
from fluidmec.sediment import bedload_transport_analysis

result = bedload_transport_analysis(
    bed_stress=3,
    diameter=0.002,
    particle_density=2650,
    fluid_density=1000,
    channel_width=10,
    duration=3600,
    model="mpm",
)

print(result["mass_discharge"])
print(result["cumulative_mass"])
```

## Applicability

These correlations are empirical transport-capacity
models. They should be used within their appropriate
sediment and hydraulic calibration ranges.

The fixed critical Shields parameters used by the
MPM and Wong-Parker formulations are not automatically
replaced by the Soulsby-Whitehouse threshold.

The generalised transport function permits a custom
threshold, but such a modification requires separate
scientific justification and validation.

Equivalent bulk volume is not a prediction of actual
deposition. It assumes the transported solid volume
is deposited at the specified porosity.

## API reference

::: fluidmec.sediment.bedload
    options:
      show_root_heading: true
      show_source: true

## References

- Meyer-Peter, E. and Muller, R. (1948).
  Formulas for bed-load transport.
  Proceedings of the Second IAHR Congress.

- Wong, M. and Parker, G. (2006).
  Reanalysis and correction of bed-load relation
  of Meyer-Peter and Muller using their own database.
  Journal of Hydraulic Engineering, 132(11),
  1159-1168.
