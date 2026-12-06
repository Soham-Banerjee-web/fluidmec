# Pure Plumes

Integral plume theory, entrainment, analytical similarity solutions and local Richardson numbers.

## Import

```python
from fluidmec.buoyancy import plumes
```

## Public functions

- `pure_plume_radius`
- `pure_plume_momentum_flux`
- `pure_plume_volume_flux`
- `pure_plume_velocity`
- `pure_plume_buoyancy`
- `plume_entrainment_velocity`
- `plume_volume_flux_gradient`
- `plume_momentum_flux_gradient`
- `plume_top_hat_radius`
- `plume_top_hat_velocity`
- `plume_top_hat_buoyancy`
- `plume_local_richardson_number`

## API reference

::: fluidmec.buoyancy.plumes
    options:
      show_root_heading: false
      show_source: true
      members:
        - pure_plume_radius
        - pure_plume_momentum_flux
        - pure_plume_volume_flux
        - pure_plume_velocity
        - pure_plume_buoyancy
        - plume_entrainment_velocity
        - plume_volume_flux_gradient
        - plume_momentum_flux_gradient
        - plume_top_hat_radius
        - plume_top_hat_velocity
        - plume_top_hat_buoyancy
        - plume_local_richardson_number

## Model assumptions

The analytical pure-plume solution assumes a steady, axisymmetric, top-hat integral model with constant entrainment and positive buoyancy flux in an unstratified ambient fluid.
