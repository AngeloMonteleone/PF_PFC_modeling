import numpy as np

#Function initializing a circle-shaped domain:
#-length: number of points for each direction
#-radius: radius of the circle
#-X_cen: x-coordinate of the center
#-Y_cen: y-coordinate of the center
def init_circle(radius,x,y,X_cen,Y_cen, p=2, modulate = True):
    rad = (abs(x-X_cen)**p + abs(y-Y_cen)**p)**(1.0/p) - radius
    mod = lambda signed_dist: np.where(signed_dist<0,0.5*(1-np.tanh(signed_dist)) if modulate else 1,0)
    return mod(rad)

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

#SECTION 1: FUNCTIONS FOR THE BULK POTENTIAL
def w(phi,epsilon):
    return (18/epsilon)*(phi**2)*((1-phi)**2)

def w_prime(phi,epsilon):
    return (18/epsilon)*(2*phi+4*phi**3-6*phi**2)

def p(phi):#check credo vada aggiunto 18/epsilon davanti qua
    return (phi**3)*(10-15*phi+6*phi**2)

def p_prime(phi,epsilon):
    return 30*w(phi,epsilon)

def g(phi,epsilon,L,T,T_m):
    return w(phi,epsilon)+p(phi)*L*(T-T_m)/T_m

def g_prime(phi,epsilon,L,T,T_m):
    return w_prime(phi,epsilon)+p_prime(phi,epsilon)*L*(T-T_m)/T_m

#Non-linear part of the allen-cahn model, to be used in pseudo spectral scheme
def non_linear(phi,epsilon,L,T,T_m,beta):
    return -beta*((72/epsilon)*(phi**3)-(108/epsilon)*(phi**2)+L*(T-T_m)*p_prime(phi,epsilon)/T_m)

def mu_PSEUDO(phi,epsilon,L,T,T_m,q2):
    phi_hat = np.fft.fft2(phi)
    return np.real(np.fft.ifft2(epsilon*q2*phi_hat)) + g_prime(phi,epsilon,L,T,T_m)

def update_PSEUDO(phi,dt,epsilon,L,T,T_m,beta,q2):
    phi_hat = np.fft.fft2(phi)
    phi_hat = (phi_hat+dt*np.fft.fft2(non_linear(phi,epsilon,L,T,T_m,beta)))/(1+q2*beta*epsilon*dt+beta*36*dt/epsilon)
    return np.real(np.fft.ifft2(phi_hat))

#(ACTUALLY USED)Non-linear part of the allen-cahn model in the case of a non constant mobility, used to model an anisotropic growth
#To the usual non linear part (computed with beta = B), a new non-linear term is added, corresponding to the 
#angle dependent part (which is itself non-linear) times the chemical potential. In this version the laplacian in the
#chemical potential and the derivatives used to compute the angle are computed using spectral methods
#note the absence of the parameter beta
def non_linear_anisotropy_pseudo(phi_hat,epsilon,L,T,T_m,B,alpha,N,qx,qy,q2):
    phi = np.real(np.fft.ifft2(phi_hat))
    phi_x_hat = 1j*qx*phi_hat
    phi_y_hat = 1j*qy*phi_hat
    theta = np.arctan2(np.real(np.fft.ifft2(phi_y_hat)),np.real(np.fft.ifft2(phi_x_hat)))
    #could use the function mu_PSEUDO here
    nabla2phi = np.real(np.fft.ifft2(-q2*phi_hat))
    mu = -epsilon*nabla2phi + w_prime(phi,epsilon) + L*(T-T_m)*p_prime(phi,epsilon)/T_m

    return non_linear(phi,epsilon,L,T,T_m,B)-B*alpha*np.sin(N*theta)*mu

#Non-linear part of the allen-cahn model in the case of constant mobility (the parameter beta is here present), but
#with anisotropy directly included in the interface energy. This "removes" a laplacian from the linear part, which contains
#just the term (36/epsilon)phi, and substituted with a complicated non linear term NL, which is computet here.
#The resst of the non linear part is the same as before
def non_linear_interfacial_anisotropy_pseudo(phi_hat,epsilon,L,T,T_m,beta,alpha,N,qx,qy):
    phi = np.real(np.fft.ifft2(phi_hat))
    phi_x_hat = 1j*qx*phi_hat
    phi_y_hat = 1j*qy*phi_hat
    phi_x = np.real(np.fft.ifft2(phi_x_hat))
    phi_y = np.real(np.fft.ifft2(phi_y_hat))
    theta = np.arctan2(np.real(np.fft.ifft2(phi_y_hat)),np.real(np.fft.ifft2(phi_x_hat)))
    
    W = 1+alpha*np.sin(N*theta)
    W_der = alpha*N*np.cos(N*theta)
    W_squared = W**2

    W_W_der_phi_y_hat = np.fft.fft2(W*W_der*phi_y)
    W_W_der_phi_x_hat = np.fft.fft2(W*W_der*phi_x)
    W_squared_phi_x_hat = np.fft.fft2(W_squared*phi_x)
    W_squared_phi_y_hat = np.fft.fft2(W_squared*phi_y)
    
    NL = 1j*qx*W_W_der_phi_y_hat - 1j*qy*W_W_der_phi_x_hat - 1j*qx*W_squared_phi_x_hat - 1j*qy*W_squared_phi_y_hat
    return -beta*np.real(np.fft.ifft2(NL)) + non_linear(phi,epsilon,L,T,T_m,beta)#controlla se hai dimenticato epsilon di fronte al primo pezzo

#implements pseudo-spectral scheme with anisotropy (the non-linear anisotropy term uses spectral method in this version)
def update_PSEUDO_anisotropy(phi,dt,epsilon,L,T,T_m,B,alpha,N,qx,qy,q2):
    phi_hat = np.fft.fft2(phi)
    phi_hat = (phi_hat+dt*np.fft.fft2(non_linear_anisotropy_pseudo(phi_hat,epsilon,L,T,T_m,B,alpha,N,qx,qy,q2)))/(1+q2*1*epsilon*dt+1*36*dt/epsilon)
    return np.real(np.fft.ifft2(phi_hat))

#implements pseudo-spectral scheme with anisotropy directly in the interface energy.
#Note the absence of the laplacian term in the linear part
def update_PSEUDO_interfacial_anisotropy(phi,dt,epsilon,L,T,T_m,beta,alpha,N,qx,qy):
    phi_hat = np.fft.fft2(phi)
    phi_hat = (phi_hat+dt*np.fft.fft2(non_linear_interfacial_anisotropy_pseudo(phi_hat,epsilon,L,T,T_m,beta,alpha,N,qx,qy)))/(1+beta*36*dt/epsilon)
    return np.real(np.fft.ifft2(phi_hat))