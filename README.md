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
The last line can be modified. The other options are: 
- ```python
  PFC_hex.init_stripe_seed_center #for a striped seed at the center of the alttice
  ```

- ```python
  PFC_hex.init_crystal_seed_center_extend #For a lattice divided into subcells, with one seed at each center
  ```

- ```python
  PFC_hex.init_random_crystal_seeds #For seeds located at random places
  ```

- ```python
  PFC_hex.init_random_crystal_seeds_extend #For a lattice divided into subcells, with one seed at random locations in each subcell
  ```

There are utilities functions to compute the energy density, chemical potential, microscopic stress tensor, strain tensor, torsion tensor and amplitudes.
The update function:
```python
#UPDATE FUNCTION
    #-dt: integration step
    #-mob: mobility coefficient (often written as M in the literature)
    #-q2 (numpy array): array with the possible values of q2 for the given discretization (for instance, the one obtained with np.fft.fftfreq) 
def update(self,dt,mob, q2):
        psi_hat = np.fft.fft2(self.psi)
        psi_hat = (psi_hat - mob*q2*(np.fft.fft2(self.psi**3)*dt))/(1+mob*q2*((1-q2)**2-self.epsilon)*dt)
        self.psi= np.real(np.fft.ifft2(psi_hat))
```
Implements the pseudospectral scheme:

$$ \hat{\psi}_q(t^{n+1})=\frac{\hat{\psi}_q(t^{n}) - \Delta t Mq^2F[\psi(\cdot,t^n)^3]}{1+Mq^2(-\epsilon +(1-q^2)^2)\Delta t} $$

## PFC_square
This is the class for a model based on the square symmetry, based on the energy functional:

$$ F[\psi]=\int_{\Omega}d^n x \bigg[\frac{\psi}{2}\bigg(-\epsilon + (1+\nabla^2)^2(2+\nabla^2)^2\bigg)\psi + \frac{\psi^4}{4}\bigg] $$

## PFC_hex_v2
This is the class for a model based on the triangular/hexhagonal symmetry with an alternative form of the functional:

$$ F[\psi]=\int_{\Omega}d^n x \bigg[\frac{\psi}{2}\bigg(\lambda - k + k(1+\nabla^2)^2\bigg)\psi - \delta\frac{\psi^3}{6}+ \frac{\psi^4}{12}\bigg] $$
