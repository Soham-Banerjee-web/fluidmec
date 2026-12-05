# Rouse Concentration Profiles

The Rouse model describes the equilibrium vertical
distribution of suspended sediment under a balance
between gravitational settling and turbulent diffusion.

## Governing equation

$$
-w_s C-\varepsilon_s\frac{dC}{dz}=0
$$

Using the parabolic sediment diffusivity model,

$$
\varepsilon_s=\beta\kappa u_*z(1-z/h)
$$

the Rouse number is

$$
P=\frac{w_s}{\beta\kappa u_*}
$$

Integrating the equilibrium equation gives

$$
C(z)=C_a
\left[
\frac{h-z}{z}\frac{a}{h-a}
\right]^P
$$

## Coordinate convention

Elevation is measured upward from the sediment bed.

The reference elevation must satisfy

$$
0<a<h
$$

Concentration profiles are evaluated over

$$
a\leq z\leq h
$$

The model does not extrapolate below the reference
elevation.

For positive Rouse numbers, the concentration approaches
zero at the free surface.

For a zero Rouse number, the concentration is uniform.

## Analytical concentration gradient

$$
\frac{dC}{dz}=-\frac{PhC}{z(h-z)}
$$

The free-surface endpoint is excluded from the
gradient calculation.

## Sediment inventory

$$
I_s=\int_a^h C(z)\,dz
$$

Mass inventory is

$$
M_s=\rho_p I_s
$$

## Layer-averaged concentration

$$
\overline{C}=\frac{I_s}{h-a}
$$

This average applies to the modelled suspension layer,
not the entire water depth.

## Suspended sediment discharge

$$
q_s=\int_a^h u(z)C(z)\,dz
$$

The concentration-weighted transport velocity is

$$
U_s=\frac{q_s}{I_s}
$$

## Multiple sediment classes

$$
C_{\mathrm{total}}(z)=\sum_i C_i(z)
$$

Each class has a prescribed reference concentration
and Rouse number.

The implementation assumes a common reference elevation
and independent dilute sediment classes.

## Numerical implementation

Concentration ratios are evaluated in logarithmic space.

Linear and geometric elevation grids are supported.

Composite trapezoidal integration is used for sediment
inventory and suspended discharge.

The analytical inventory for P = 1 is

$$
I_s=
\frac{C_a a}{h-a}
\left[h\ln(h/a)-(h-a)\right]
$$

This expression provides an independent verification
benchmark for the numerical integration.

## Example

```python
from fluidmec.sediment import (
    rouse_number,
    rouse_elevation_grid,
    rouse_concentration,
    rouse_suspended_discharge,
)

h = 5.0
a = 0.25
ca = 0.001

p = rouse_number(0.02, 0.05)

z = rouse_elevation_grid(
    h, a, 1001, "geometric"
)

cv = rouse_concentration(
    z, h, a, ca, p
)

qs = rouse_suspended_discharge(
    z, 1.2, h, a, ca, p
)

print(qs)
```

## Physical assumptions and limitations

- Steady vertical sediment equilibrium.
- Zero net vertical sediment flux.
- Prescribed reference concentration.
- Prescribed settling velocity.
- Parabolic turbulent diffusivity.
- Constant Rouse number for each sediment class.
- Dilute suspension without sediment feedback.
- No flocculation or hindered settling.
- No prediction of sediment entrainment.
- No automatic near-bed extrapolation.
- No explicit wave-induced or stratification corrections.

A prescribed uniform velocity is useful for analytical
verification but is not a complete open-channel velocity
model.

## API reference

::: fluidmec.sediment.rouse
    options:
      show_root_heading: true
      show_source: true

## Further reading

- Rouse, H. (1937). Modern conceptions of the mechanics
  of fluid turbulence. Transactions of the American
  Society of Civil Engineers.

- van Rijn, L. C. (1984). Sediment transport, Part II:
  Suspended load transport. Journal of Hydraulic Engineering.

- Soulsby, R. (1997). Dynamics of Marine Sands.
  Thomas Telford.

- Ferguson, R. I. and Church, M. (2004).
  A simple universal equation for grain settling velocity.
  Journal of Sedimentary Research, 74(6), 933-937.
