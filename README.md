# PF_PFC_modeling
Library for implementations of Phase Field (PF) and Phase Field Crystal (PFC) simulations
The core file of the library is the PFC_classes.py file, where functions relative to different PFC models are encapsulated into different classes. Each class is provided with moethods for intializing the initial state of the density profile, as well as functions to compute the energy density, the chemical potential and other relevant quantities that can be derived from the density field.
Moreover each class is provided with an update function, which implements a semi-implicit pseudo-spectral scheme which solves the relative conservative flow evolution of the density field. To play with simulations I developed a rudimental GUI to create the initial state and visualize important quantities. It can be activated with the simple code:
```python
from utilities.PFC_gui import *
import tkinter as tk

root = tk.Tk()
live_menu(root)
root.mainloop()
```
<p>
  <img align="center" width="250" height="250" src="images\start_screen.png">
</p>
The options, in order, are:

- size of the simulation box
- number of discretization points per axis
- integration timestep
- average value of the scalar field (see "initial conditions" on this page for more)
- value of the phenomenological temperature $\epsilon$
- mobility coeffcicent $M$
- number of integration steps in each frame
- symmetry of the crystal structure ("hex" or "square")
- apply correction to the simulation box (this is technicality, essentially this multiplies by a tiny amount the parameter "width" to delete spurious stress effects)
- size of the crystal seeds (in units of number of atoms)
- mode (for now "pseudo" is the only option, the others are to be used together with other codes not yet cited in this page)

This will open up a menu where you can set up different properties of the simulation.

## PFC_hex
This is the class for a model based on the triangular/hexhagonal symmetry, based on the energy functional:

$$ F[\psi]=\int_{\Omega}d^n x \bigg[\frac{\psi}{2}\bigg(-\epsilon + (1+\nabla^2)^2\bigg)\psi + \frac{\psi^4}{4}\bigg] $$

Given a conservative flow, the corresponding evolution for the density field is regulated by:

$$ \frac{\partial\psi}{\partial t} = M\nabla^2((-\epsilon +(1+\nabla^2)^2)\psi + \psi^3) $$

An example instance of the object is done with:
```python
import numpy as np
from utilities.PFC_classes import PFC_hex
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

There are utilities functions to compute the energy density, chemical potential, microscopic stress tensor [2], strain tensor, torsion tensor and amplitudes.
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
This is the class for a model based on the square symmetry, based on the energy functional [1]:

$$ F[\psi]=\int_{\Omega}d^n x \bigg[\frac{\psi}{2}\bigg(-\epsilon + \prod_{i=1}^N\big((Q_i^2+\nabla^2)^2 +b_i\big)\bigg)\psi - \tau\frac{\psi^3}{3}+ \frac{\psi^4}{4}\bigg] $$

Given a conservative flow, the corresponding evolution for the density field is regulated by:

$$ \frac{\partial\psi}{\partial t} = M\nabla^2\bigg[\bigg(-\epsilon +\prod_{i=1}^N\big((Q_i^2+\nabla^2)^2 +b_i\big)\bigg)\psi -\tau\psi^2 + \psi^3\bigg] $$

For instance, with $N=2$, $b_1,b_2=0$ and $Q_1=1$, $Q_2=\sqrt{2}$, the functional reproduces the square symmetry.
The initialization procedure is similar to _PFC_hex_. The available intialization functions are:

- ```python
  PFC_hex.init_crystal_seed_center #for a seed at the center of the lattice
  ```

- ```python
  PFC_hex.init_random_crystal_seeds #For seeds located at random places
  ```

The same functionalities (energy density, chemical potential, ...) are available also for this class. The update function:
```python
#UPDATE FUNCTION
    #-dt: integration step
    #-mob: mobility coefficient (often written as M in the literature)
    #-q2 (numpy array): array with the possible values of q2 for the given discretization (for instance, the one obtained with np.fft
    #   .fftfreq) 
    def update(self,dt,mob, q2):
        psi_hat = np.fft.fft2(self.psi)
        operator = self.alpha
        for i in range(0,len(self.b_vec)):
            operator*= ((self.Q_vec[i]**2-q2)**2 + self.b_vec[i])

        psi_hat = (psi_hat - mob*q2*(np.fft.fft2(-self.tau*self.psi**2 + self.psi**3)*dt))/(1+mob*q2*((operator-self.epsilon)*dt))
        self.psi= np.real(np.fft.ifft2(psi_hat))
```

Implements the pseudospectral scheme:

$$ \hat{\psi}_q(t^{n+1})=\frac{\hat{\psi}_q(t^{n}) - \Delta t Mq^2F[-\tau\psi(\cdot,t^n)^2 + \psi(\cdot,t^n)^3]}{1+Mq^2(-\epsilon + \prod_{i=1}^N\big((Q_i^2+\nabla^2)^2 +b_i\big))\Delta t} $$

## PFC_hex_v2
This is the class for a model based on the triangular/hexhagonal symmetry with an alternative form of the functional:

$$ F[\psi]=\int_{\Omega}d^n x \bigg[\frac{\psi}{2}\bigg(\lambda - k + k(1+\nabla^2)^2\bigg)\psi - \delta\frac{\psi^3}{6}+ \frac{\psi^4}{12}\bigg] $$

## Initial conditions
All classes are equipped with functions to initialize the density field with a given modulation shape (see _showcase.py_ for info):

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


## Bibliography
[1] S. K. Mkhonta, K. R. Elder, and Zhi-Feng Huang. “Exploring the Complex World of Two-Dimensional Ordering with Three Modes”.
In: Phys. Rev. Lett. 111 (2013), page 035501. doi: 10.1103/PhysRevLett.111.035501

[2] Vidar Skogvoll, Audun Skaugen, and Luiza Angheluta. “Stress in ordered systems: Ginzburg-Landau-typedensityfieldtheory”.
In: Phys.Rev.B103.22 (2021),page224107. doi: 10.1103/PhysRevB.103.224107
