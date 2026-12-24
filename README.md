# PF_PFC_modeling
Library for implementations of Phase Field (PF) and Phase Field Crystal (PFC) simulations
The core file of the library is the PFC_classes.py file, where functions relative to different PFC models are encapsulated into different classes. Each class is provided with moethods for intializing the initial state of the density profile, as well as functions to compute the energy density, the chemical potential and other relevant quantities that can be derived from the density field. All classes are equipped with functions to initialize the density field with a given modulation shape (see _showcase.py_ for info):

With square symmetry
<p>
<img align="center" width="250" height="250" src="init_showcase/cross_sq_sym.png">
<img align="center" width="250" height="250" src="init_showcase/hollow_circle_sq_sym.png">
<img align="center" width="250" height="250" src="init_showcase/square_sq_sym.png">
</p>
With triangular symmetry:
<p>
<img align="center" width="250" height="250" src="init_showcase/cross_tri_sym.png">
<img align="center" width="250" height="250" src="init_showcase/hollow_circle_tri_sym.png">
<img align="center" width="250" height="250" src="init_showcase/square_tri_sym.png">
</p>


Moreover each class is provided with an update function, which implements a semi-implicit pseudo-spectral scheme which solves the relative conservative flow evolution of the density field
## PFC_hex
This is the class for a model based on the triangular/hexhagonal symmetry, based on the energy functional:

$$ F[\psi]=\int_{\Omega}d^n x \bigg[\frac{\psi}{2}\bigg(-\epsilon + (1+\nabla^2)^2\bigg)\psi + \frac{\psi^4}{4}\bigg] $$

An example instance of the object is done with:
```python
width = 128
steps = 128
y, x = np.meshgrid(np.linspace(0, width, steps) - width/2, np.linspace(0, width, steps) - width/2)
PFC_field = PFC_hex(steps,0.6)
PFC_field.init_crystal_seed_center(-0.3, 0.5, x, y, steps, width, 0, 2*np.pi, shape = "L_p", modulate = True, R = 3, p=1)
```

## PFC_square
This is the class for a model based on the square symmetry, based on the energy functional:

$$ F[\psi]=\int_{\Omega}d^n x \bigg[\frac{\psi}{2}\bigg(-\epsilon + (1+\nabla^2)^2(2+\nabla^2)^2\bigg)\psi + \frac{\psi^4}{4}\bigg] $$

## PFC_hex_v2
This is the class for a model based on the triangular/hexhagonal symmetry with an alternative form of the functional:

$$ F[\psi]=\int_{\Omega}d^n x \bigg[\frac{\psi}{2}\bigg(\lambda - k + k(1+\nabla^2)^2\bigg)\psi - \delta\frac{\psi^3}{6}+ \frac{\psi^4}{12}\bigg] $$
