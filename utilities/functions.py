import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

#Function initializing half the domain at 0 and the other half at 1:
#-length: number of points for each direction
#-pos: position of the flat interface
def init_half(length,pos):
    ret = np.zeros((length,length))
    for i in range(0,length):
        for j in range(0,length):
            if(j<pos):
                ret[i,j] = 0
            else:
                ret[i,j] = 1
    return ret

#Function initializing a circle-shaped domain:
#-length: number of points for each direction
#-radius: radius of the circle
#-X_cen: x-coordinate of the center
#-Y_cen: y-coordinate of the center
def init_circle(length,radius,X_cen, Y_cen):
    ret = np.zeros((length,length))
    for i in range(0,length):
        for j in range(0,length):
            if((i-X_cen)**2+(j-Y_cen)**2<=radius**2):
                ret[i,j]=1
            else:
                ret[i,j]=0
    return ret
    
def init_stripe_seed(x,y,x0,y0):
    rad=(x-x0)**2
    mod = lambda r: np.where(r!=0,np.tanh(1/r),1)
    return np.real(np.exp(1j*(x-x0)))*mod(rad)
    
def init_circle_seed(x,y,x0,y0):
    rad=(x-x0)**2 + (y-y0)**2
    mod = lambda r: np.where(r!=0,np.tanh(1/(0.1*r)),1)
    return np.real(np.exp(1j*(x-x0)))*mod(rad)

def init_crystal_seed(x,y,x0,y0,vectors,angle,mult):
    theta_rad = np.radians(angle) 
    rot_mat = np.array([
        [np.cos(theta_rad), -np.sin(theta_rad)],
        [np.sin(theta_rad), np.cos(theta_rad)]
    ])
    rad=(x-x0)**2 + (y-y0)**2
    mod = lambda r: np.where(r!=0,np.tanh(1/(mult*r)),1)
    ret = 0
    for vector in vectors:
        vector = np.dot(rot_mat,np.array(vector))
        ret += np.cos(vector[0]*(x-x0) + vector[1]*(y-y0))
    return ret*mod(rad)

def init_crystal_seed_center(psi_basis,psi_T,vectors,steps,width,angle,mult,x,y):
    psi_unif = psi_basis * np.ones((steps,steps))
    return psi_unif + 2*psi_T* init_crystal_seed(x,y,width/2,width/2,vectors,angle,mult)
    
def init_random_crystal_seeds(psi_basis,psi_T,n_seeds,vectors,steps,width,x,y):
    psi_unif = psi_basis * np.ones((steps,steps))
    
    for seed in range(0,n_seeds):
        #For each seed generates the coordinates of its center and a given angle. This last is used to rotate the seed
        rand_coord = np.random.rand(2)*width
        rand_angle = np.random.rand(1)*360
        rand_mult = 1
        psi = psi_unif + 2*psi_T* init_crystal_seed(x,y,int(rand_coord[0]),int(rand_coord[1]),vectors,rand_angle[0],rand_mult)
        psi_unif = psi
        
    return psi
    
def init_square_crystal(psi_basis,A_s,B_s,x,y,x0,y0,vectors1,vectors2,steps,angle,mult):
    psi_unif = psi_basis * np.ones((steps,steps))
    first_reciprocal = init_crystal_seed(x,y,x0,y0,vectors1,angle,mult)
    second_reciprocal = init_crystal_seed(x,y,x0,y0,vectors2,angle,mult)
    return psi_unif + 2*A_s*first_reciprocal+2*B_s*second_reciprocal

def init_random_square_crystal_seeds(psi_basis,A_s,B_s,n_seeds,x,y,vectors1,vectors2,width,steps):
    psi_unif = psi_basis * np.ones((steps,steps))
    for seed in range(0,n_seeds):
        #For each seed generates the coordinates of its center and a given angle. This last is used to rotate the seed
        rand_coord = np.random.rand(2)*width
        rand_angle = np.random.rand(1)*360
        rand_mult = 0.1
        first_reciprocal = init_crystal_seed(x,y,int(rand_coord[0]),int(rand_coord[1]),vectors1,rand_angle[0],rand_mult)
        second_reciprocal = init_crystal_seed(x,y,int(rand_coord[0]),int(rand_coord[1]),vectors2,rand_angle[0],rand_mult)
        psi = psi_unif + 2*A_s*first_reciprocal+2*B_s*second_reciprocal
        psi_unif = psi
        
    return psi

#Function initializing different circle-shaped domains (with random radii and positions)
#-length: number of points for each direction
#-num: number of circles
#-r_low: lower limit value of the radius
#-r_top: lower upper value of the radius
def init_circles(length,num,r_low,r_top):
    ret = np.zeros((length,length))
    for el in range(0,num):
        ret += init_circle(length,np.random.randint(r_low,r_top),np.random.randint(0,length),np.random.randint(0,length))
    return np.clip(ret,0,1)

#Loads a pre-existing state
def load_state(path):
    return np.load(path)

#derivative of a given field at a given site along x (PBC)
#-func: field to derivate
#i,j: site to compute the derivative
#dx: discretization 
def der_x(func,i,j,dx):
    if(i>=(len(func)-1)):
        i=i-len(func)
    return (func[i+1][j]-func[i-1][j])/(2*dx)

#derivative of a given field at a given site along y (PBC)
#-func: field to derivate
#i,j: site to compute the derivative
#dy: discretization 
def der_y(func,i,j,dy):
    if(j>=(len(func)-1)):
        j=j-len(func)
    return (func[i][j+1]-func[i][j-1])/(2*dy)

#derivative of a given field along x (PBC)
#-func: field to derivate
#dx: discretization 
def der_x_field(func,dx):
    ret = np.zeros_like(func)
    shape = np.shape(ret)
    for i in range(0,shape[0]):
        for j in range(0,shape[1]):
            ret[i][j] = der_x(func,i,j,dx)
    return ret

#derivative of a given field along y (PBC)
#-func: field to derivate
#dy: discretization 
def der_y_field(func,dy):
    ret = np.zeros_like(func)
    shape = np.shape(ret)
    for i in range(0,shape[0]):
        for j in range(0,shape[1]):
            ret[i][j] = der_y(func,i,j,dy)
    return ret


#gradient of a given field (PBC)
#-func: field to derivate
#dx, dy: discretizations 
def gradient(func,dx,dy):
    return np.array([der_x_field(func,dx),der_y_field(func,dy)])

#This function computes the discrete laplacian element (i-th row, j-th coloumn) of a given field z=f(x,y), given func which is 
# the "function" that we want to take the laplacian of 
#-mode: either "PBC" or "DIRI_0" (the dirichlet boundary is still work in progress)
def laplacian(i,j,func, mode,dx,dy):
    #Compute according to periodic boundary conditions
    if(mode =="PBC"):
        if(i>=(len(func)-1)):
            i=i-len(func)
        if(j>=(len(func[i])-1)):
            j=j-len(func[i])
        
        return (func[i+1][j]+func[i-1][j]+func[i][j+1]+func[i][j-1]-4*func[i][j])/(dx*dy)
    elif(mode == "DIRI_0"):
        func_copy = np.pad(func,((1,1),(1,1)),mode="constant",constant_values=0)
        return (func_copy[i+1][j]+func_copy[i-1][j]+func_copy[i][j+1]+func_copy[i][j-1]-4*func_copy[i][j])/(dx*dy)

# this function computes the laplacian of a given field. The input is the field z=f(x,y) and the output is the laplacian
#  of the field.
#-mode: either "PBC" or "DIRI_0" (the dirichlet boundary is still work in progress)
def whole_laplacian(func,mode,dx,dy):
    ret = np.zeros_like(func)
    shape = np.shape(ret)
    for i in range(0,shape[0]):
        for j in range(0,shape[1]):
            ret[i][j] = laplacian(i,j,func,mode,dx,dy)
    return ret

#function to display the current state of the simulation
def show_state(x,y,phi,map,min=0,max=1):
    fig = plt.figure()
    ax = fig.add_subplot()
    colmap = mpl.colormaps[map]
    graph = ax.pcolormesh(x,y,phi,cmap=colmap,vmin=min,vmax=max)
    fig.colorbar(graph,ax=ax)
    plt.show()
