# PF_PFC_modeling
Library for implementations of Phase Field (PF) and Phase Field Crystal (PFC) simulations
The core file of the library is the PFC_classes.py file, where functions relative to different PFC models are encapsulated into different classes. Each class is provided with moethods for intializing the initial state of the density profile, as well as functions to compute the energy density, the chemical potential and other relevant quantities that can be derived from the density field.
Moreover each class is provided with an update function, which implements a semi-implicit pseudo-spectral scheme which solves the relative conservative flow evolution of the density field
## PFC_hex
This is the class for a model based on the triangular/hexhagonal symmetry, based on the energy functional:

$$ F[\psi]=\int_{\Omega}d^n x \bigg[\frac{\psi}{2}\bigg(-\epsilon + (1+\nabla^2)^2\bigg)\psi + \frac{\psi^4}{4}\bigg] $$

## PFC_square
This is the class for a model based on the square symmetry, based on the energy functional:

$$ F[\psi]=\int_{\Omega}d^n x \bigg[\frac{\psi}{2}\bigg(-\epsilon + (1+\nabla^2)^2(2+\nabla^2)^2\bigg)\psi + \frac{\psi^4}{4}\bigg] $$

## PFC_hex_v2
This is the class for a model based on the triangular/hexhagonal symmetry with an alternative form of the functional:

$$ F[\psi]=\int_{\Omega}d^n x \bigg[\frac{\psi}{2}\bigg(\lambda - k + k(1+\nabla^2)^2\bigg)\psi - \delta\frac{\psi^3}{6}+ \frac{\psi^4}{12}\bigg] $$
