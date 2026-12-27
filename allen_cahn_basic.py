import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from PIL import Image
import os
import sys
# sys.path.insert(0,"..")
import utilities.final_solid as solid
from CRANE.test_tools.visual_tools import save_png2D
import utilities.functions as ut
import matplotlib.animation as animation
'''
#set 1 
T_m=1
T=0.5
L=0
epsilon=5
beta = 10
Nt_stop = 1000
'''
'''
#set 2 
T_m=1
T=1.5
L=1
epsilon=5
beta = 10
Nt_stop = 100
'''
'''
#set 3 
T_m=1
T=0.5
L=1
epsilon=5
beta = 10
Nt_stop = 200
'''
'''
#set 4 
T_m=1
T=0.5
L=1
epsilon=5
B = 1
alpha = 0.25
N=6
Nt_stop = 400
'''
#set 5
T_m=1
T=0.5
L=1
epsilon=5
beta = 1
alpha = 0.25
N=6
Nt_stop = 4000

#number of points and domain size (square grid)
width = 300
steps= 300
dx = width/(steps)
dt=0.01
dy=dx #the same spacing is used in both directions

q = 2*np.pi*np.fft.fftfreq(width,dx)
q2 = np.zeros((steps,steps))
qx = np.zeros((steps,steps))
qy = np.zeros((steps,steps))

for i in range(steps):
    for j in range(steps):
        q2[i,j] = q[i]**2 + q[j]**2
        qx[i,j] = q[i]
        qy[i,j] = q[j]

phi = np.zeros((steps,steps))
rng = np.random.default_rng(1) #The random number generator is seeded before beginning the noisy simulation
#INITIAL CONFIGURATION 
y, x = np.meshgrid(np.linspace(-width/2, width/2, steps), np.linspace(-width/2, width/2, steps))
phi = solid.init_circle(20,x,y,0,0)
# phi = rng.uniform(0.2,0.8,np.shape(phi)) 

ut.show_state(x,y,phi,'seismic')

size = steps**2#number of lattice points

n_frames = 50
n_snaps = 10
dir_evo = "allen_cahn_basic_anis_6_300"
if(not(os.path.exists(dir_evo))):
    os.mkdir(dir_evo)
count = 0
energy = []
interface_energy = []
time = []
t=0

frames = [phi]
fig_ani = plt.figure()
ax_ani = fig_ani.add_subplot()
colmap = mpl.colormaps['seismic']
graph = ax_ani.pcolormesh(x,y,phi,cmap=colmap,vmin=0,vmax=1)
fig_ani.colorbar(graph,ax=ax_ani)

while(count<=Nt_stop):
    if((count)%(Nt_stop/n_frames)==0):
        print(phi.max(),phi.min())
        frames.append(phi)
        time.append(t)
    if((count)%(Nt_stop/n_snaps)==0):
        # save_png2D(x,y,phi,dir_evo,count,[0,1])
        save_png2D(x,y,phi,dir_evo,count,[-0.04,1.04])
        
    # phi = solid.update_PSEUDO(phi,dt,epsilon,L,T,T_m,beta,q2)
    # phi = solid.update_PSEUDO_interfacial_anisotropy(phi,dt,epsilon,L,T,T_m,beta,alpha,N,qx,qy)
    phi = solid.update_PSEUDO_anisotropy(phi,dt,epsilon,L,T,T_m,beta,alpha,N,qx,qy,q2)
    count+=1
    t+=dt

def update(frame):
    graph.set_array(frames[frame])
    ax_ani.set_title("t={:.2f}".format(time[frame]))
    return (graph)

ani = animation.FuncAnimation(fig=fig_ani, func=update, frames=len(frames)-1, interval=10)
ani.save(dir_evo + "/ani.gif")
