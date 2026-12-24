import utilities.PFC_classes as PFC
import numpy as np
import matplotlib.pyplot as plt

#EXAMPLE OF THE INIZIALIZATION OF THE DENSITY PROFILES
#---PARAMTERES AND USEFUL VARIABLES---
width = 128
steps = 128
dx = width/steps
y, x = np.meshgrid(np.linspace(0, width, steps) - width/2, np.linspace(0, width, steps) - width/2)

#---SQUARE SYMMETRY---
# PFC_field = PFC.PFC_gen(steps,0.6,[0,0],[1,np.sqrt(2)],1,1)

#Here "mult" is set to 2*np.pi, this way the parameter R has the interpretation of a distance in terms of number of atoms

##Example of a square shaped seed
# PFC_field.init_crystal_seed_center(-0.2, [0.15,0.15], x, y, steps, width, 0, 2*np.pi, shape = "L_p", modulate = True, R = 3, p=1)

##Example of a hollow circle shaped seed
# PFC_field.init_crystal_seed_center(-0.2, [0.15,0.15], x, y, steps, width, 0, 2*np.pi, shape = "L_p_hollow", modulate = False, p=2, R_1=7, R_2=3)

##Example of a cross shaped seed
# PFC_field.init_crystal_seed_center(-0.2, [0.15,0.15], x, y, steps, width, 0, 2*np.pi, shape = "cross", modulate = True, R = 3, p=1) 


#---TRIANGULAR SYMMETRY---
PFC_field = PFC.PFC_hex(steps,0.6)

##Example of a square shaped seed
PFC_field.init_crystal_seed_center(-0.3, 0.5, x, y, steps, width, 0, 2*np.pi, shape = "L_p", modulate = True, R = 3, p=1)

##Example of a hollow circle shaped seed
# PFC_field.init_crystal_seed_center(-0.3, 0.5, x, y, steps, width, 0, 2*np.pi, shape = "L_p_hollow", modulate = False, p=2, R_1=7, R_2=3)

##Example of a cross shaped seed
# PFC_field.init_crystal_seed_center(-0.3, 0.5, x, y, steps, width, 0, 2*np.pi, shape = "cross", modulate = True, R = 3, p=1) 

fig = plt.figure()
ax = fig.add_subplot()
ax.pcolormesh(x,y,PFC_field.psi,vmin=-1,vmax=1, cmap="seismic")
fig.savefig("test.png")