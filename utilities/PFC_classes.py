import numpy as np
import sys
import torch
import torch.nn.functional as F
from numba import njit
import utilities.PFC as PFC

class PFC_common():
    def __init__(self,steps):
        self.psi = np.zeros((steps,steps))

    def init_crystal_seed(self,x,y,x0,y0,vectors,angle,mult,mode = "Maik"):
        theta_rad = np.radians(angle) 
        rot_mat = np.array([
            [np.cos(theta_rad), -np.sin(theta_rad)],
            [np.sin(theta_rad), np.cos(theta_rad)]
        ])

        if(mode =="Maik"):
            radius = 5*mult
            eps = mult**2
            rad = np.sqrt((x-x0)**2 + (y-y0)**2) - radius
            mod = lambda signed_dist: np.where(signed_dist<0,0.5*(1-np.tanh(signed_dist/eps)),0)
        else:
            rad=(x-x0)**2 + (y-y0)**2
            mod = lambda r: np.where(r!=0,np.tanh(1/(mult*(r**2))),1)#MULT MODULA PIU O MENO AVANTI, MENTRE L'ESPONENTE DA' LA RAPIDITA' DEL DECADIMENTO

        ret = 0
        for vector in vectors:
            vector = np.dot(rot_mat,np.array(vector))
            ret += np.cos(vector[0]*(x-x0) + vector[1]*(y-y0))
        return ret*mod(rad)

    def psi_cutoff(self, cut, q2):
        test = np.fft.fft2(self.psi)
        K_cut = cut*np.max(q2)
        mask = q2>K_cut
        test[mask] = 0
        return np.real(np.fft.ifft2(test))

class PFC_square(PFC_common):
    def __init__(self, steps, epsilon, b_vec, Q_vec, tau, alpha):
        super().__init__(steps)
        self.epsilon = epsilon
        self.vectors1 = [[0,1],[1,0]]
        self.vectors2 = [[1,1],[1,-1]]
        self.b_vec = b_vec
        self.Q_vec = Q_vec
        if(len(self.b_vec)!=len(self.Q_vec)):
            print("error")
            sys.exit(0)
        self.tau = tau
        self.alpha = alpha

    def set_uniform(self):
        self.psi = -0.3 * np.ones_like(self.psi)

    def set_profile(self,profile):
        self.psi = profile

    def init_crystal_seed_center(self, psi_basis, mod, x, y, steps, width, angle, mult):
        A_s = mod[0]
        B_s = mod[1]
        psi_unif = psi_basis * np.ones((steps,steps))
        first_reciprocal = self.init_crystal_seed(x,y,width/2,width/2,self.vectors1,angle,mult)
        second_reciprocal = self.init_crystal_seed(x,y,width/2,width/2,self.vectors2,angle,mult)
        self.psi = psi_unif + 2*A_s*first_reciprocal+2*B_s*second_reciprocal

    def init_random_crystal_seeds(self, psi_basis, mod, x, y, steps, width, n_seeds,mult):
        A_s = mod[0]
        B_s = mod[1]
        psi_unif = psi_basis * np.ones((steps,steps))
        angles = []
        positions = []

        for seed in range(0,n_seeds):
            #For each seed generates the coordinates of its center and a given angle. This last is used to rotate the seed
            rand_coord = np.random.rand(2)*width
            rand_angle = np.random.rand(1)*360
            #rand_mult = 0.1
            angles.append(rand_angle[0])
            positions.append([int(rand_coord[0]),int(rand_coord[1])])
            first_reciprocal = self.init_crystal_seed(x,y,int(rand_coord[0]),int(rand_coord[1]),self.vectors1,rand_angle[0],mult)
            second_reciprocal = self.init_crystal_seed(x,y,int(rand_coord[0]),int(rand_coord[1]),self.vectors2,rand_angle[0],mult)
            psi = psi_unif + 2*A_s*first_reciprocal+2*B_s*second_reciprocal
            psi_unif = psi
            
        self.psi = psi
        return angles, positions

    #Da comparare con le altre per vedere se è corretta
    def energy_density(self,q2):
        psi_hat = np.fft.fft2(self.psi)
        operator = self.alpha
        for i in range(0,len(self.b_vec)):
            operator*= ((self.Q_vec[i]**2-q2)**2 + self.b_vec[i])
        energy = 0.5*np.fft.fft2(self.psi*np.fft.ifft2((-self.epsilon + operator)*psi_hat)) - (1.0/3.0)*self.tau*np.fft.fft2(self.psi**3) + 0.25 * np.fft.fft2(self.psi**4)
        return np.real(np.fft.ifft2(energy))
    
    def mu(self, q2):
        psi_hat = np.fft.fft2(self.psi)
        operator = self.alpha
        for i in range(0,len(self.b_vec)):
            operator*= ((self.Q_vec[i]**2-q2)**2 + self.b_vec[i])
        mu_hat = (-self.epsilon +operator)*psi_hat - self.tau*np.fft.fft2(self.psi**2) + np.fft.fft2(self.psi**3)
        return np.real(np.fft.ifft2(mu_hat))
    
    def micro_elasticity(self, i, j, qx, qy, q2):
        delta_part = 0

        if(i==j):
            delta_part = self.energy_density(q2)-self.mu(q2)*self.psi
        psi_hat = np.fft.fft2(self.psi)
        q_i = qx if i==0 else qy
        q_j = qx if j==0 else qy
        
        L0 = self.Q_vec[0]**2-q2
        L1 = self.Q_vec[1]**2-q2
        R0 = self.b_vec[0]
        R1 = self.b_vec[1]
        L0_on_psi = L0*psi_hat
        L1_on_psi = L1*psi_hat
        L0L1_on_psi = L1*L0_on_psi
        f2 = (3*L0L1_on_psi+R0*L1_on_psi+R1*L0_on_psi)

        M2_ij = np.fft.ifft2(-f2)*np.fft.ifft2((1j*q_i)*(1j*q_j)*psi_hat) + np.fft.ifft2((1j*q_i)*f2)*np.fft.ifft2((1j*q_j)*psi_hat)
        M4_ij_1 = -np.fft.ifft2(L0L1_on_psi)*np.fft.ifft2((1j*q_i)*(1j*q_j)*(-q2)*psi_hat)
        M4_ij_2 = (2.0/3.0)*(np.fft.ifft2((1j*qx)*L0L1_on_psi)*np.fft.ifft2((1j*q_i)*(1j*q_j)*(1j*qx)*psi_hat) + np.fft.ifft2((1j*qy)*L0L1_on_psi)*np.fft.ifft2((1j*q_i)*(1j*q_j)*(1j*qy)*psi_hat)) + (1.0/3.0)*np.fft.ifft2((1j*q_i)*L0L1_on_psi)*np.fft.ifft2((1j*q_j)*(-q2)*psi_hat)
        M4_ij_3 = -(2.0/3.0)*(np.fft.ifft2((1j*q_i)*(1j*qx)*L0L1_on_psi)*np.fft.ifft2((1j*q_j)*(1j*qx)*psi_hat) + np.fft.ifft2((1j*q_i)*(1j*qy)*L0L1_on_psi)*np.fft.ifft2((1j*q_j)*(1j*qy)*psi_hat)) - (1.0/3.0)*np.fft.ifft2((-q2)*L0L1_on_psi)*np.fft.ifft2((1j*q_j)*(1j*q_i)*psi_hat)
        M4_ij_4 = np.fft.ifft2((1j*q_i)*(-q2)*L0L1_on_psi)*np.fft.ifft2((1j*q_j)*psi_hat)
        
        h_part = M2_ij + M4_ij_1 + M4_ij_2 + M4_ij_3 + M4_ij_4
        return np.real(delta_part + h_part)
    
    def get_amplitudes(self, x, y, steps, kernel,angle):
        field = torch.tensor(self.psi)
        x = torch.tensor(x)
        y = torch.tensor(y)
        
        rot_mat = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)]
        ])

        ampl1 = []
        ampl2 = []
        for i in range(len(self.vectors1)):
            vec1 = torch.tensor(np.dot(rot_mat,self.vectors1[i]))
            vec2 = torch.tensor(np.dot(rot_mat,self.vectors2[i]))
            dot_prod_field1 = - (x*vec1[0] + y*vec1[1])
            dot_prod_field2 = - (x*vec2[0] + y*vec2[1])
            field_times_phase1 = field*torch.exp(1j*dot_prod_field1)
            field_times_phase2 = field*torch.exp(1j*dot_prod_field2)
        
            field_times_phase1 = field_times_phase1.reshape(1,1,steps,steps)
            field_times_phase2 = field_times_phase2.reshape(1,1,steps,steps)
            ampl1.append(F.conv2d(field_times_phase1,kernel,padding="same").squeeze(0).squeeze(0).numpy())
            ampl2.append(F.conv2d(field_times_phase2,kernel,padding="same").squeeze(0).squeeze(0).numpy())
            
        return [*ampl1,*ampl2]
    
    def get_strain(self,phase_derivatives):
        du = [[phase_derivatives[1][0],phase_derivatives[1][1]],
            [phase_derivatives[0][0],phase_derivatives[0][1]]]
        
        return [[du[0][0],0.5*(du[0][1] + du[1][0])],
                [0.5*(du[0][1] + du[1][0]),du[1][1]]]

    def get_torsion(self,phase_derivatives):
        du = [[phase_derivatives[1][0],phase_derivatives[1][1]],
            [phase_derivatives[0][0],phase_derivatives[0][1]]]
        
        return [[np.zeros_like(du[0][0]),0.5*(du[0][1] - du[1][0])],
                [0.5*(du[1][0] - du[0][1]),np.zeros_like(du[1][1])]]
    
    def update(self,dt,mob, q2):
        psi_hat = np.fft.fft2(self.psi)
        psi_hat = (psi_hat - mob*q2*(np.fft.fft2(self.psi**3)*dt))/(1+mob*q2*((1-q2)**2-self.epsilon)*dt)
        self.psi= np.real(np.fft.ifft2(psi_hat))

class PFC_hex(PFC_common):
    def __init__(self, steps, epsilon):
        super().__init__(steps)
        self.epsilon = epsilon
        self.vectors = [[0,1],[np.sqrt(3)/2.0,-0.5],[-np.sqrt(3)/2.0,-0.5]]

    def set_uniform(self):
        self.psi = -0.3 * np.ones_like(self.psi)

    def set_profile(self,profile):
        self.psi = profile

    def init_profile(self, psi_basis, psi_T, x, y, steps, positions, angles, mult):
        self.psi = psi_basis * np.ones((steps,steps))
        for i in range(len(positions)):
            self.psi += 0.5*psi_T* self.init_crystal_seed(x,y,positions[i][0],positions[i][1],self.vectors,angles[i],mult)
            #self.psi += 2*psi_T* self.init_crystal_seed(x,y,positions[i][0],positions[i][1],self.vectors,angles[i],mult)

    def init_crystal_seed_center(self, psi_basis, psi_T, x, y, steps, width, angle, mult, mode = "centeredGrid"):
        psi_unif = psi_basis * np.ones((steps,steps))
        if(mode=="centeredGrid"):
            self.psi = psi_unif + 0.5*psi_T* self.init_crystal_seed(x,y,0,0,self.vectors,angle,mult)
        else:
            self.psi = psi_unif + 0.5*psi_T* self.init_crystal_seed(x,y,width/2,width/2,self.vectors,angle,mult)

    def init_random_crystal_seeds(self, psi_basis, psi_T, x, y, steps, width,n_seeds,mult, mode = "centeredGrid"):
        psi_unif = psi_basis * np.ones((steps,steps))
        angles = []
        positions = []

        for seed in range(0,n_seeds):
            #For each seed generates the coordinates of its center and a given angle. This last is used to rotate the seed
            if(mode == "centeredGrid"):
                rand_coord = np.random.rand(2)*width - width/2
            else:
                rand_coord = np.random.rand(2)*width

            rand_angle = np.random.rand(1)*360
            angles.append(rand_angle[0])
            positions.append([int(rand_coord[0]),int(rand_coord[1])])
            #rand_mult = 1
            psi = psi_unif + 0.5*psi_T* self.init_crystal_seed(x,y,int(rand_coord[0]),int(rand_coord[1]),self.vectors,rand_angle[0],mult)
            psi_unif = psi
            
        self.psi = psi
        return angles, positions

    def energy_density(self, q2):
        psi_hat = np.fft.fft2(self.psi)
        operator_on_psi = np.real(np.fft.ifft2(((1-q2)**2)*psi_hat))
        return 0.5*(-self.epsilon)*self.psi**2 + 0.5*self.psi*operator_on_psi + 0.25*self.psi**4
    
    def mu(self, q2):
        mu_hat = ((1-q2)**2-self.epsilon)*np.fft.fft2(self.psi)+np.fft.fft2(self.psi**3)
        return np.real(np.fft.ifft2(mu_hat))
    
    def micro_elasticity(self,i,j, qx, qy, q2):
        delta_part = 0
        if(i==j):
            delta_part = self.energy_density(q2)-self.mu(q2)*self.psi
        psi_hat = np.fft.fft2(self.psi)
        q_i = qx if i==0 else qy
        q_j = qx if j==0 else qy
        h_part = np.fft.ifft2(-((1-q2))*psi_hat)*np.fft.ifft2((1j*q_i)*(1j*q_j)*psi_hat) + np.fft.ifft2(((1-q2))*(1j*q_i)*psi_hat)*np.fft.ifft2(1j*q_j*psi_hat)
        return np.real(delta_part+h_part)
    
    def get_amplitudes(self, x, y, steps, kernel, angle):
        field = torch.tensor(self.psi)
        x = torch.tensor(x)
        y = torch.tensor(y)

        ampl = []

        rot_mat = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)]
        ])
        
        for i in range(len(self.vectors)):
            vec = torch.tensor(np.dot(rot_mat,self.vectors[i]))
            dot_prod_field = - (x*vec[0] + y*vec[1])
            field_times_phase = field*torch.exp(1j*dot_prod_field)
            field_times_phase = field_times_phase.reshape(1,1,steps,steps)
            ampl.append(F.conv2d(field_times_phase,kernel,padding="same").squeeze(0).squeeze(0).numpy())
            #ampl.append(PFC.convolute_PSEUDO(field_times_phase,kernel))
            
        return ampl
    
    def get_amplitudes_conv(self, x, y, steps, conv, angle):
        field = torch.tensor(self.psi)
        x = torch.tensor(x)
        y = torch.tensor(y)

        ampl = []

        rot_mat = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)]
        ])
        
        for i in range(len(self.vectors)):
            vec = torch.tensor(np.dot(rot_mat,self.vectors[i]))
            dot_prod_field = - (x*vec[0] + y*vec[1])
            field_times_phase = field*torch.exp(1j*dot_prod_field)
            field_times_phase = field_times_phase.reshape(1,1,steps,steps)
            ampl.append(conv(field_times_phase).squeeze().detach().numpy())
            
        return ampl
    
    def get_strain(self,phase_derivatives):
        du = [[(1/np.sqrt(3))*(phase_derivatives[2][0]-phase_derivatives[1][0]),(1/np.sqrt(3))*(phase_derivatives[2][1]-phase_derivatives[1][1])],
            [phase_derivatives[0][0],phase_derivatives[0][1]]]
        return [[du[0][0],0.5*(du[0][1] + du[1][0])],
                [0.5*(du[0][1] + du[1][0]),du[1][1]]]

    def get_torsion(self,phase_derivatives):
        du = [[(1/np.sqrt(3))*(phase_derivatives[2][0]-phase_derivatives[1][0]),(1/np.sqrt(3))*(phase_derivatives[2][1]-phase_derivatives[1][1])],
            [phase_derivatives[0][0],phase_derivatives[0][1]]]
        return [[np.zeros_like(du[0][0]),0.5*(du[0][1] - du[1][0])],
                [0.5*(du[1][0] - du[0][1]),np.zeros_like(du[1][1])]]

    def FFT_filter(self,cut_off):
        psi_hat_mod = np.abs(np.fft.fft2(self.psi))
        # minimum = np.min(psi_hat)
        maximum = np.max(psi_hat_mod)
        mask = psi_hat_mod>(cut_off*maximum)
        return mask

    def update(self,dt,mob, q2):
        psi_hat = np.fft.fft2(self.psi)
        psi_hat = (psi_hat - mob*q2*(np.fft.fft2(self.psi**3)*dt))/(1+mob*q2*((1-q2)**2-self.epsilon)*dt)
        self.psi= np.real(np.fft.ifft2(psi_hat))

@njit
def update_njit(dt,mob, q2, psi, k, lamb, delta):
        psi_hat = np.fft.fft2(psi)
        non_linear_hat = - delta*np.fft.fft2(psi**2)/2.0+np.fft.fft2(psi**3)/3.0
        psi_hat = (psi_hat - mob*q2*non_linear_hat*dt)/(1-dt*mob*(-lamb*q2+2*k*q2**2-k*q2**3))
        return np.real(np.fft.ifft2(psi_hat))
@njit
def energy_density_njit(q2,psi,k,lamb,delta):
        psi_hat = np.fft.fft2(psi)
        operator_on_psi = np.real(np.fft.ifft2(((1-q2)**2)*psi_hat))
        return 0.5*(lamb-k)*psi**2 + 0.5*k*psi*operator_on_psi + (1.0/12.0)*psi**4 - (1.0/6.0)*delta*psi**3

class PFC_hex_v2(PFC_hex):
    def __init__(self, steps, lamb, k, delta):
        super().__init__(steps,None)
        self.lamb = lamb
        self.k = k
        self.delta = delta

    def energy_density_(self, q2):
        psi_hat = np.fft.fft2(self.psi)
        operator_on_psi = np.real(np.fft.ifft2(((1-q2)**2)*psi_hat))
        return 0.5*(self.lamb-self.k)*self.psi**2 + 0.5*self.k*self.psi*operator_on_psi + (1.0/12.0)*self.psi**4 - (1.0/6.0)*self.delta*self.psi**3

    def energy_density(self,q2):
        return energy_density_njit(q2,self.psi,self.k,self.lamb,self.delta)

    def mu(self, q2):
        mu_hat = (self.lamb-2*self.k*q2+self.k*q2**2)*np.fft.fft2(self.psi)+np.fft.fft2(self.psi**3)/3.0 -self.delta*np.fft.fft2(self.psi**2)/2.0
        return np.real(np.fft.ifft2(mu_hat))

    def update_(self,dt,mob, q2):
        psi_hat = np.fft.fft2(self.psi)
        non_linear_hat = - self.delta*np.fft.fft2(self.psi**2)/2.0+np.fft.fft2(self.psi**3)/3.0
        psi_hat = (psi_hat - mob*q2*non_linear_hat*dt)/(1-dt*mob*(-self.lamb*q2+2*self.k*q2**2-self.k*q2**3))
        self.psi= np.real(np.fft.ifft2(psi_hat))

    def update(self,dt,mob, q2):
        self.psi = update_njit(dt,mob,q2,self.psi,self.k,self.lamb,self.delta)
