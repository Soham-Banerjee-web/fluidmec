# Changelog

All notable changes to Fluidmec will be documented in this file.

This project follows Semantic Versioning.

## [Unreleased]

### Planned

- Linear Airy wave theory
- Wave dispersion equation solvers
- Wave kinematics
- Hydrodynamic loading
- Sediment transportation
- Buoyancy-driven flows

## [0.1.0]

### Added

- Core fluid mechanics calculations.
- Reynolds, Froude, Richardson, Weber and Strouhal numbers.
- Keulegan-Carpenter number and oscillatory frequency parameter.
- Fluid properties and physical constants.
- Stokes boundary layer thickness.
- Hydrostatic pressure and force calculations.
- Centre of pressure calculations.
- Buoyancy force calculations.
- Bernoulli equation and energy head calculations.
- Continuity and mass conservation.
- Venturi flow calculations.
- Pipe flow and Darcy friction factors.
- Colebrook, Haaland and Swamee-Jain methods.
- Open-channel geometry and hydraulic calculations.
- Manning and Chezy equations.
- Normal-depth numerical solver.
- Critical depth and hydraulic jump calculations.
- NumPy-compatible vectorised operations.
- Physical input validation.
- Automated unit tests.
- Python packaging configuration.
- Introduced the fluidmec.waves namespace.
- Implemented 13 fundamental wave mechanics functions.
- Added wave parameter conversions and depth classifications.
- Added NumPy vectorisation and broadcasting support.
- Added mathematical validation and regression tests.
- Added scientific wave parameter visualisations.
- Added API documentation with equations, SI units,
  assumptions and physical limitations.
- Added linear Airy wave theory calculations.
- Added wave phase and free-surface elevation functions.
- Added finite-depth velocity potential and stream function.
- Added period-based wave field calculations using the
  existing dispersion solver.
- Added numerically stable hyperbolic depth attenuation.
- Added explicit vertical coordinate validation.
- Added free-surface and seabed boundary condition tests.
- Added numerical validation of Laplace's equation.
- Added potential and stream-function consistency tests.
- Added vectorised spatial and temporal wave fields.
- Added high-resolution scientific wave field visualisation.
- Added optional animated Airy wave propagation GIF.
- Added mathematical documentation, SI units, coordinate
  conventions and physical applicability limitations.
  - Added mean regular-wave kinetic and potential energy.
- Added total wave energy density and energy per wavelength.
- Added finite-depth wave energy flux calculations.
- Added deep-water and shallow-water power approximations.
- Added spectral significant-wave-height energy calculations.
- Added deep-water irregular-wave power estimation.
- Added simplified wave energy converter power calculations.
- Added independent numerical kinetic energy validation.
- Added pressure-work energy flux validation.
- Added high-resolution wave energy resource visualisation.
- Added wave energy and power API documentation.
- Added the reusable fluidmec.visualization namespace.
- Added immutable regular-wave configuration objects.
- Added cached wave dispersion and derived properties.
- Added numerical velocity, acceleration and pressure fields.
- Added first-order particle orbital calculations.
- Added directional three-dimensional wave surfaces.
- Added dispersive wave group visualisation.
- Added reusable scientific plotting functions.
- Added particle orbital GIF animation support.
- Added lazy optional Matplotlib dependencies.
- Added high-resolution scientific dashboards.
- Added numerical and rendering validation tests.
- Added scientific visualisation API documentation.
### Added

- First-order horizontal and vertical wave particle velocities.
- First-order horizontal and vertical particle accelerations.
- Horizontal and vertical orbital displacement amplitudes.
- Analytical particle displacement and position calculations.
- Maximum orbital velocity and acceleration components.
- Stable depth-factor reuse from the Airy wave module.
- Vectorised spatial, temporal and multi-wave calculations.
- Physical validation of incompressibility and irrotationality.
- Numerical differentiation and boundary-condition tests.
- High-resolution wave kinematics analysis figure.
- Animated first-order particle orbital trajectories.
- Wave particle kinematics API documentation.
### Added

- Stable linear wave pressure response factors.
- Pressure response calculation from wave period.
- Hydrostatic pressure using upward-positive wave coordinates.
- Wave-induced dynamic pressure and pressure amplitudes.
- Total gauge and absolute wave pressure.
- Configurable pressure reconstruction safeguards.
- Surface elevation reconstruction from submerged pressure.
- Wave-height reconstruction from pressure amplitude.
- Wave-height reconstruction from peak-to-peak pressure.
- Gauge and absolute sensor pressure baseline extraction.
- Bernoulli and linear momentum equation validation.
- High-resolution pressure and sensor reconstruction analysis.
- Wave pressure API documentation.
### Changed

- Renamed the project from FluidPy to Fluidmec.
- Migrated the Python namespace to fluidmec.

### Development Status

Initial alpha release candidate.
