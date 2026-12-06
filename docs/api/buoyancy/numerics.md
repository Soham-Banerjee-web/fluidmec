# Buoyancy Numerical Methods

Euler and RK4 integration, integral plume solvers, gravity-current spreading and conservative transport.

## Import

```python
from fluidmec.buoyancy import numerics
```

## Public functions

- `buoyancy_euler_step`
- `buoyancy_rk4_step`
- `plume_integral_rhs`
- `solve_integral_plume`
- `gravity_current_slumping_distance`
- `gravity_current_inertial_position`
- `gravity_current_inertial_velocity`
- `gravity_current_mean_depth`
- `buoyancy_advection_cfl`
- `buoyancy_diffusion_number`
- `buoyancy_stable_time_step`
- `solve_buoyancy_advection_diffusion`

## API reference

::: fluidmec.buoyancy.numerics
    options:
      show_root_heading: false
      show_source: true
      members:
        - buoyancy_euler_step
        - buoyancy_rk4_step
        - plume_integral_rhs
        - solve_integral_plume
        - gravity_current_slumping_distance
        - gravity_current_inertial_position
        - gravity_current_inertial_velocity
        - gravity_current_mean_depth
        - buoyancy_advection_cfl
        - buoyancy_diffusion_number
        - buoyancy_stable_time_step
        - solve_buoyancy_advection_diffusion

## Numerical assumptions and limitations

- The integral plume solver uses fixed-grid RK4.
- The plume model requires positive volume and momentum fluxes.
- The transport solver uses periodic boundaries.
- Transport coefficients are spatially constant.
- Explicit stability requires C + 2D <= 1.
- These reduced-order models are not three-dimensional CFD solvers.
