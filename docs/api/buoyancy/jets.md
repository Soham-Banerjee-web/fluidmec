# Turbulent Jets

Nozzle properties, momentum and volume fluxes, Gaussian profiles, spreading and dilution.

## Import

```python
from fluidmec.buoyancy import jets
```

## Public functions

- `jet_nozzle_area`
- `jet_volume_flux`
- `jet_momentum_flux`
- `jet_buoyancy_flux`
- `jet_source_froude_number`
- `jet_momentum_length_scale`
- `jet_spreading_radius`
- `jet_centerline_velocity`
- `jet_gaussian_velocity`
- `jet_gaussian_volume_flux`
- `jet_gaussian_momentum_flux`
- `jet_dilution_ratio`

## API reference

::: fluidmec.buoyancy.jets
    options:
      show_root_heading: false
      show_source: true
      members:
        - jet_nozzle_area
        - jet_volume_flux
        - jet_momentum_flux
        - jet_buoyancy_flux
        - jet_source_froude_number
        - jet_momentum_length_scale
        - jet_spreading_radius
        - jet_centerline_velocity
        - jet_gaussian_velocity
        - jet_gaussian_volume_flux
        - jet_gaussian_momentum_flux
        - jet_dilution_ratio

## Model limitations

Spreading and decay coefficients are empirical and should be selected for the relevant flow.
