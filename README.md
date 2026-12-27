# PF_PFC_modeling
Library for implementations of Phase Field (PF) and Phase Field Crystal (PFC) simulations for my MSc Thesis in Physics. The main focus of these libraries is the implementation of a semi-implicit pseudo-spectral scheme to solve the evolution equations of these models.
Given a differential equation separated into linear and non-linear terms:

$$ \frac{\partial \phi}{\partial t}=N(\phi)+L\phi $$

with $L$ some linear operator and $N$ a non-linear function. The scheme is:

$$ \hat{\phi}_q(t^{n+1})=\frac{\hat{\phi}_q(t^{n}) + \Delta t \hat{N}_q(t^{n})}{1-A(\vec{q})\Delta t} $$

where 
- $\hat{N}_q(t)=FT[N(\phi)]$ is the Fourier transform of the non-linear part of the evolution equation
- $A(\vec{q})$ is the coefficient of the transformed linear part $\hat{L}_q(t)=F[L(\phi)] =A(\vec{q})\hat{\phi}_q(t)$.

# Phase Field modeling
In this section we cover the implemented Phase Field models used to model solidification processes. The order parameter $\phi$ distinguishes between the two phases of the system (solid or liquid) with a diffuse interface. They are based on an energy functional $F[\phi]$ and a dissipative flow, given by $\frac{\partial\phi}{\partial t}=-\beta\mu$, where the chemical potential is $\mu=\frac{\delta F}{\delta \psi}$. All functions used to display PF results are in the library _final_solid.py_. 
## Mean curvature flow
The following energy functional models the simplest possible solidification process, where the evolution is governed by the curvature [3] of the interfaces between phases:

$$ F[\phi,T] = \int_{\Omega}d^nx\bigg(\frac{\varepsilon}{2}|\nabla\phi|^2+g_B(\phi,T)\bigg) $$

with $g_B(\phi,T)=\frac{18}{\varepsilon}\phi^2(1-\phi)^2$ a double well potential. One of two phases is favored so any solid domain either shrinks to the null set or fills the whole domain. This gives the non-linear and linear parts:
-  $N(\phi) = -\beta\frac{18}{\varepsilon}(4\phi^3 -6\phi^2)\Longrightarrow\hat{N}_q(t) = -\beta\frac{18}{\varepsilon}(4F[\phi(\cdot,t)^3] -6F[\phi(\cdot,t)^2]$
-  $L\phi=\beta\varepsilon \nabla^2\phi-\beta\frac{36}{\varepsilon}\phi\Longrightarrow A(\vec{q})=-\beta\varepsilon q^2 - \beta\frac{36}{\varepsilon}$ 

This is a sample evolution of a circular domain, which shrinks until it disappears due to its non-zero curvature:
<p>
  <img align="center" width="750" src="images/A_C_Basic (1).png">
</p>

## Isothermal solidification
To Introduce temperature as a parameter we change the potential to:

$$ g_B(\phi,T)=w(\phi) + \Delta\mu p(\phi) $$

with $\Delta \mu = \frac{L}{T_m}(T-T_m)$ is the difference in chemical potential between the solid and liquid phase. Using $w(\phi)=\frac{18}{\varepsilon}\phi^2(1-\phi)^2$ and an interpolating function $p(\phi)=\phi^3(10-15\phi+6\phi^2)$, the non-linear part changes to:
- $N(\phi) = -\beta\bigg[\frac{72}{\varepsilon}\phi^3 - \frac{108}{\varepsilon}\phi^2 + \frac{L}{T_m}(T-T_m)p'(\phi)\bigg]$

This is a sample evolution of a circular domain. It shrinks when melting and expands when freezing
<p>
  <img align="center" width="750" src="images/A_C_Melt_Freeze.png">
</p>

## Crystal faceting
We introduce anisoptropy as a dependence on the angle $\theta = \arctan\bigg(\frac{\partial\phi}{\partial y}/\frac{\partial\phi}{\partial x}\bigg)$ in the evolution equation of the field. For instance, we can keep the same energy functional and introduce a variable diffusion coefficient $\beta(\theta)=B(1+\alpha\sin(N\theta))$. This changes the non-linear part of the equation to:
- $N(\phi) = -B\bigg[\frac{72}{\varepsilon}\phi^3 - \frac{108}{\varepsilon}\phi^2 + \frac{L}{T_m}(T-T_m)p'(\phi)\bigg]-B\alpha\sin(N\theta(\phi))\mu(\phi)$

Another option is to keep $\beta$ constant and change directly the energy functional:

$$ F[\phi,T] = \int_{\Omega}d^2x\bigg(\frac{\varepsilon}{2}|W(\theta)\nabla\phi|^2+g_B(\phi,T)\bigg) $$

This changes the chemical potential. Variational calculus tells us that in this case:
- $L\phi=-\beta\frac{36}{\varepsilon}\phi$
- $N(\phi) = -\beta\bigg[\frac{72}{\varepsilon}\phi^3 - \frac{108}{\varepsilon}\phi^2 + \frac{L}{T_m}(T-T_m)p'(\phi)\bigg] -\beta\varepsilon\bigg(\nabla_x(WW'\nabla_y\phi) - \nabla_y(WW'\nabla_x\phi)-\vec{\nabla}\cdot(W^2\vec{\nabla}\phi)\bigg)$

This is a sample evolution of a circular domain for the non-constant mobility. It develops a polygon shaped domain, with the number of sides depending on the parameter $N$
<p>
  <img align="center" width="750" src="images/A_C_anis.png">
</p>

Evolution using the second model, with $\beta$ constant and $W(\theta)=1+\alpha\sin(N\theta)$
<p>
  <img align="center" width="750" src="images/A_C_anis_interf.png">
</p>

# Phase Field Crystal model
This model changes the energy functional to favor periodic structures [4]. The order parameter represents an atomic density, i.e.: its peaks represent the presence, or absence of a an atom. It can be used to model crystal growth, grain boundaries, defects, dislocations,...
Another difference is that it uses a conservative flow:

$$ \frac{\partial \psi}{\partial t} = M\nabla^2\mu $$

with $M$ a constant mobility coefficient. Here I present the code I wrote to simulate the PFC equations, the core file PFC_classes.py, where functions relative to different PFC models are encapsulated into different classes. Each class is provided with moethods for intializing the initial state of the density profile, as well as functions to compute the energy density, the chemical potential and other relevant quantities that can be derived from the density field.
Moreover each class is provided with an update function, which implements a semi-implicit pseudo-spectral scheme which solves the relative conservative flow evolution of the density field.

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
The field is initialized in the following way. Given a periodic seed:

$$ \psi_{\text{seed}}^i(\vec{r}) = \frac{A}{2}\sum_{n=1}^3\cos((R(\theta^i)\vec{G}_n)\cdot(\vec{r}-\vec{r}_i)) $$

where $R(\theta^i)$ is a rotation matrix for a given angle, $\vec{G}_n$ is a crystallographic vector and $\vec{r}_i$ is the location of the seed. Then the field is defined as:

$$ \psi(\vec{r},0) = \psi_0 + \sum_{i=1}^NM(|\vec{r}-\vec{r}_i|)\psi_{\text{seed}}^i(\vec{r}) $$

where $M(r)$ is a given modulation function. In practice it is often a variation of the Heaviside theta, so that the field has a periodic perturbation in a restricted area and is equal to  $\psi_0$ elsewhere. The classes PFC_hex, PFC_gen, PFC_hex_v2 are equipped with different types of modulations, a couple of examples are shown here below.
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

However, for small simulation boxes, the most straightforward is the circular one. Other shapes are useful for computations on larger domains, where dendrites arise.

## Relevant quantities
The stress tensor is defined following the treatment of [2]. It is implemented, for the hexagonal symmetry, by the function:

```python
    def micro_elasticity(self,i,j, qx, qy, q2):
        delta_part = 0
        if(i==j):
            delta_part = self.energy_density(q2)-self.mu(q2)*self.psi
        psi_hat = np.fft.fft2(self.psi)
        q_i = qx if i==0 else qy
        q_j = qx if j==0 else qy
        h_part = np.fft.ifft2(-((1-q2))*psi_hat)*np.fft.ifft2((1j*q_i)*(1j*q_j)*psi_hat) + np.fft.ifft2(((1-q2))*(1j*q_i)*psi_hat)*np.fft.ifft2(1j*q_j*psi_hat)
        return np.real(delta_part+h_part)
```
in the class PFC_hex (other classes have analogous functions to compute stress).
Essentially, thorugh variational methods, one can relate the microscopic stress tensor to the differential oprators of the energy functional. For instance, the hexagonal symmetry has a form of the energy:

$$ f = \frac{1}{2}(\mathcal{L}\psi)^2+-\epsilon\frac{\psi^2}{2}+\frac{\psi^4}{4} $$

with $L=(1+\nabla^2)$. The corresponding tensor is

$$ \tilde{\sigma}_{ij}=\delta_{ij}(f-\mu\psi) -\mathcal{L}\psi\partial_i\partial_j\psi + (\partial_i\mathcal{L}\psi)\partial_j\psi $$

with $\mu=\frac{\delta F}{\delta \psi}$ obtained from the free energy functional. The chemical potential is computed through:

```python
#Computes the chemical potential
    def mu(self, q2):
        mu_hat = ((1-q2)**2-self.epsilon)*np.fft.fft2(self.psi)+np.fft.fft2(self.psi**3)
        return np.real(np.fft.ifft2(mu_hat))
```

The amplitudes instead are an alternative formulation for the density field. Given the one-mode expansion of the scalar density

$$ \psi=\psi_0 + \sum_{\vec{G}} \eta_{\vec{G}} (x;A)e^{i \vec{G}\cdot \vec{r}} +h.c $$

The complex amplitudes can be obtained by 

$$ \eta_{\vec{G}} (x;A) \simeq \int_{u.c.}d^2 r e^{-i\vec{G}\cdot \vec{r}}\psi(\vec{r}) $$

where the integral can also be substituted by an integration over the whole space and a given kernel K(r). This is the choice we made in the code, where a gaussian kernel with standard deviation equal to one lattice parameter $a_0=2\pi$ was taken. This is implemented by the function 

```python
#Computes the complex amplitudes for the different modes. See APFC model for more info
    def get_amplitudes(self, x, y, angle, sig):
        field = torch.tensor(self.psi)
        x = torch.tensor(x)
        y = torch.tensor(y)

        ampl = []
        print(angle)
        angle = np.radians(angle)
        rot_mat = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)]
        ])
        
        for i in range(len(self.vectors)):
            vec = torch.tensor(np.dot(rot_mat,self.vectors[i]))
            dot_prod_field = - (x*vec[0] + y*vec[1])
            field_times_phase = field*torch.exp(1j*dot_prod_field)
            ampl.append(scipy.ndimage.gaussian_filter(field_times_phase,sigma=sig))
            
        return ampl
```

for the case of the hexagonal symmetry.

## Graphical interface
To play with simulations I developed a rudimental GUI to create the initial state and visualize important quantities. It can be activated with the simple code:
This will open up a menu where you can set up different properties of the simulation.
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

For instance, once the program starts, one can use the "draw mode" to set the field to the uniform value. In this mode one can click on the screen and position different seeds with different orientations.
<p>
  <img align="center" width="250" height="250" src="images\draw_mode_click.png">
  <img align="center" width="250" height="250" src="images\draw_seed_0.png">
  <img align="center" width="250" height="250" src="images\draw_seed_15.png">
</p>
The information on the seeds appears in the bottom part of the screen. The simulation can be resumed, paused, rewound and saved and different quantities can be visualized on screen:

- Energy density (button "energy")
- Microscopic stress tensor (button "stress")
- Coarse grained stress tensor (button "apply coarse")
- Power spectrum (button "psi_hat")
- scalar field $\psi$ (button "psi")

Under the first line of buttons there are four selectors, meant to:
- choose the amplitude related quantity
- choose the stress tensor component
- choose which seed (first, second,...) to use for computing ampitudes
- choose which quantity to show on the right panel
  

## Bibliography
[1] S. K. Mkhonta, K. R. Elder, and Zhi-Feng Huang. “Exploring the Complex World of Two-Dimensional Ordering with Three Modes”.
In: Phys. Rev. Lett. 111 (2013), page 035501. doi: 10.1103/PhysRevLett.111.035501

[2] Vidar Skogvoll, Audun Skaugen, and Luiza Angheluta. “Stress in ordered systems: Ginzburg-Landau-typedensityfieldtheory”.
In: Phys.Rev.B103.22 (2021),page224107. doi: 10.1103/PhysRevB.103.224107

[3] S. M. Allen and J. W. Cahn. “A microscopic theory for antiphase boundary motion and its application to antiphase domain coarsening”. In: Acta Metallurgica 27.6 (1979), pp. 1085–1095. issn: 0001-6160. doi: https://doi.org/10.1016/0001-6160(79)90196-2.

[4] K. R. Elder, M. Katakowski, M. Haataja, and M. Grant. “Modeling Elasticity in Crystal Growth”. In: Phys. Rev. Lett. 88 (24 June 2002), p. 245701. doi: 10.1103/PhysRevLett.88.24570
