# Gravity Currents

Reduced gravity, front propagation, Benjamin theory, lock exchange and dimensionless parameters.

## Import

```python
from fluidmec.buoyancy import gravity_currents
```

## Public functions

- `gravity_current_reduced_gravity`
- `gravity_current_velocity_scale`
- `densimetric_froude_number`
- `gravity_current_front_velocity`
- `benjamin_froude_number`
- `benjamin_front_velocity`
- `lock_exchange_front_velocity`
- `gravity_current_front_position`
- `gravity_current_travel_time`
- `gravity_current_volume_per_width`
- `gravity_current_bulk_richardson_number`
- `gravity_current_reynolds_number`

## API reference

::: fluidmec.buoyancy.gravity_currents
    options:
      show_root_heading: false
      show_source: true
      members:
        - gravity_current_reduced_gravity
        - gravity_current_velocity_scale
        - densimetric_froude_number
        - gravity_current_front_velocity
        - benjamin_froude_number
        - benjamin_front_velocity
        - lock_exchange_front_velocity
        - gravity_current_front_position
        - gravity_current_travel_time
        - gravity_current_volume_per_width
        - gravity_current_bulk_richardson_number
        - gravity_current_reynolds_number

## Public API compatibility

The gravity-current-specific densimetric Froude number is also exported as `gravity_current_densimetric_froude_number`.
