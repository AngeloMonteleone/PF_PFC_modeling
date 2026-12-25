import numpy as np
import sys
import torch
import torch.nn.functional as F
import scipy
import utilities.PFC as PFC
from matplotlib.path import Path
'''
[1] S. K. Mkhonta, K. R. Elder, and Zhi-Feng Huang. “Exploring the Complex World of Two-Dimensional Ordering with Three Modes”.
In: Phys. Rev. Lett. 111 (2013), page 035501. doi: 10.1103/PhysRevLett.111.035501
[2] Vidar Skogvoll, Audun Skaugen, and Luiza Angheluta. “Stress in ordered systems: Ginzburg-Landau-typedensityfieldtheory”.
In: Phys.Rev.B103.22 (2021),page224107. doi: 10.1103/PhysRevB.103.224107
'''
#PSEUDO-SPECTRAL CODES FOR THE PHASE FIELD CRYSTAL MODEL: A MODEL FOR STUDYING PERIODIC STRUCTURES, DEFECTS AND BOUNDARY EFFECTS
#CLASSES YOU MAY WANT TO USE:
#-PFC_gen: for the implementation of generalized 2D symmetries
#-PFC_hex: for the implementation of the 2D triangular symmetry
#-PFC_hex_v2: for the implementation of the generalized 2D triangular symmetry

#This function returns a polygonal mask. Arguments are the x and y coordinates of the lattice and the list of (ordered) vertices
#the polygon is made of. This is useful to define an initial state with a given shape to studya the evolution of the morphology of
#its boundaries 
def poly_mask(x,y,x0,y0,vertices):
    for vertex in vertices:
        vertex[0]+=x0
        vertex[1]+=y0
    points = np.vstack((x.ravel(),y.ravel())).T
    path = Path(vertices)
    return np.array(path.contains_points(points).reshape(x.shape))

#Parent class with common functionalities to all the following classes, such as the definition of the initial state
class PFC_common():
    def __init__(self,steps):
        #self.psi is the attribute storing the 2D density field on a lattice
        self.psi = np.zeros((steps,steps))

    #Function to initialize the striped seed:
    #-x,y: lattice coordinates
    #-x0,y0: seed location
    #R: seed width
    def init_stripe_seed(self,x,y,x0,y0,mult,R, modulate = True):
        radius = R * mult
        
        if(modulate):
            eps = mult**2
            rad = abs(y-y0) - radius
            #Modulation from the solution for a DIFFUSED INTERFACE
            mod = lambda signed_dist: 0.5*(1-np.tanh(signed_dist/eps))

        return np.cos((y-y0))*mod(rad)

    #Function to initialize the striped seed:
    #-x,y: lattice coordinates
    #-x0,y0: seed location
    #-vectors: array of vectors with 2 components, representing the crystallographic vectors defining the periodic structure
    #-angle (float): orientation of the seed
    #-shape (string): select the shape of the seed
    #-modulate (int-boolean): decide whether to modulate or not using the solution for a DIFFUSED INTERFACE
    #R (positive float): SEED RADIUS, in the case of a circular seed
    #R_1,R_2 (positive floats): OUTER AND INNER RADII, when the shape is an hollow circle
    #p (positive float): EXPONENT to use in the L^p norm.
    def init_crystal_seed(self,x,y,x0,y0,vectors,angle,mult,shape = "hexagon", modulate = True, R = 5, p = 1, R_1 = 10, R_2 = 5):
        print("\t used p: {}".format(p))
        print("\t used R: {}".format(R))
        print("\t used R_1: {}".format(R_1))
        print("\t used R_2: {}".format(R_2))
        print("\t used angle: {}".format(angle))
        theta_rad = np.radians(angle)
        rot_mat = np.array([
            [np.cos(theta_rad), -np.sin(theta_rad)],
            [np.sin(theta_rad), np.cos(theta_rad)]
        ])

        #CIRCLE WITH L^p NORM
        if(shape =="L_p"):
            radius = R*mult
            eps = mult**2
            rad = (abs(x-x0)**p + abs(y-y0)**p)**(1.0/p) - radius
            mod = lambda signed_dist: np.where(signed_dist<0,0.5*(1-np.tanh(signed_dist/eps)) if modulate else 1,0)
            mask = mod(rad)
        #HOLLOW CIRCLE WITH L^p NORM
        elif(shape =="L_p_hollow"):
            radius_1 = R_1*mult
            radius_2 = R_2*mult
            eps = mult**2
            rad1 = (abs(x-x0)**p + abs(y-y0)**p)**(1.0/p) - radius_1
            rad2 = (abs(x-x0)**p + abs(y-y0)**p)**(1.0/p) - radius_2
            get_mask = lambda signed_dist: np.where(signed_dist<0,1,0)
            mask1 = get_mask(rad1)
            mask2 = get_mask(rad2)
            mask = mask1 ^ mask2
            if(modulate):
                mod = lambda signed_dist: 0.5*(1-np.tanh(signed_dist/eps))
                mask = mask * mod(rad1) * mod(rad2)
        #EQUILATERAL TRIANGLE
        elif(shape =="eq_tri"):
            radius = R*mult
            m = - 1/np.tan(np.pi/6.0)
            line = lambda x: m*x+radius
            x_tri = (-2*m*radius)/(m**2 + 1)
            y_tri = line(x_tri)
            vert = [list(np.dot(rot_mat,np.array(vertex))) for vertex in [[0,radius], [x_tri,y_tri], [-x_tri,y_tri]]]
            mask = poly_mask(x,y,x0,y0,vertices = vert)
            if(modulate):
                eps = mult**2
                rad = (abs(x-x0)**2 + abs(y-y0)**2)**(1.0/2) - radius
                mod = lambda signed_dist: 0.5*(1-np.tanh(signed_dist/eps))
                mask = mask * mod(rad)
        #HOLLOW SQUARE
        elif(shape =="hollow_square"):
            a=R_1*mult
            b=R_2*mult
            vert = [list(np.dot(rot_mat,np.array(vertex))) for vertex in [[-a,-a],[a,-a],[a,a],[-a,a]]]
            mask1 = poly_mask(x,y,x0,y0,vertices = vert)
            vert = [list(np.dot(rot_mat,np.array(vertex))) for vertex in [[-b,-b],[b,-b],[b,b],[-b,b]]]
            mask2 = poly_mask(x,y,x0,y0,vertices = vert)
            mask = mask1 ^ mask2
        #HEXAGON
        elif(shape =="hexagon"):
            radius = R*mult
            a = np.sqrt(3)*radius/2.0
            b = radius/2.0
            vert = [list(np.dot(rot_mat,np.array(vertex))) for vertex in [[-b,-a],[b,-a],[np.sqrt(a**2+b**2),0],[b,a],[-b,a],[-np.sqrt(a**2+b**2),0]]]
            mask = poly_mask(x,y,x0,y0,vertices = vert)
            if(modulate):
                eps = mult**2
                rad = (abs(x-x0)**2 + abs(y-y0)**2)**(1.0/2) - radius
                mod = lambda signed_dist: 0.5*(1-np.tanh(signed_dist/eps))
                mask = mask * mod(rad)
        #L SHAPED SEED
        elif(shape=="L"):
            a = R*mult
            vert = [list(np.dot(rot_mat,np.array(vertex))) for vertex in [[-a,-a],[a,-a],[a,-a*0.5],[-a*0.5,-a*0.5], [-a*0.5,2*a], [-a,2*a]]]
            mask = poly_mask(x,y,x0,y0,vertices = vert)
        #RECTANGLE
        elif(shape=="rect"):
            a = R*mult
            vert = [list(np.dot(rot_mat,np.array(vertex))) for vertex in [[-2*a,-a/3.0],[-2*a,a/3.0],[2*a,a/3.0],[2*a,-a/3.0]]]
            mask = poly_mask(x,y,x0,y0,vertices = vert)
        #CROSS (+ SHAPE)
        elif(shape=="cross"):
            a = R*mult
            vert = [list(np.dot(rot_mat,np.array(vertex))) for vertex in [[-2*a,-a/3.0],[-a/3.0,-a/3.0],[-a/3.0,-2*a],[a/3.0,-2*a],[a/3.0,-a/3.0],[2*a,-a/3.0],[2*a,a/3.0],[a/3.0,a/3.0],[a/3.0,2*a],[-a/3.0,2*a],[-a/3.0,a/3.0],[-2*a,a/3.0]]]
            mask = poly_mask(x,y,x0,y0,vertices = vert)
        else:
            radius = R*mult
            eps = mult**2
            rad = (abs(x-x0)**2 + abs(y-y0)**2)**(1.0/2) - radius
            mod = lambda signed_dist: 0.5*(1-np.tanh(signed_dist/eps))
            mask = mod(rad)
            # rad=(x-x0)**2 + (y-y0)**2
            # mod = lambda r: np.where(r!=0,np.tanh(1/(mult*(r**2))),1)#MULT MODULA PIU O MENO AVANTI, MENTRE L'ESPONENTE DA' LA RAPIDITA' DEL DECADIMENTO
            # mask = mod(rad)

        ret = 0
        for vector in vectors:
            vector = np.dot(rot_mat,np.array(vector))
            ret += np.cos(vector[0]*(x-x0) + vector[1]*(y-y0))
        return ret*mask

    #Assigns a given density profile to the psi attribute
    #profile (2D numpy array): 
    def set_profile(self,profile):
        self.psi = profile

    #Applies a cut-off in Fourier space and then converts back to configuration space
    #-cut (float in (0,1)): fraction of the modes to be cut off
    #-q2 (numpy array): array with the possible values of q2 for the given discretization (for instance, the one obtained with np.fft
    #   .fftfreq)
    def psi_cutoff_analysis(self, cut, q2):
        test = np.fft.fft2(self.psi)
        K_cut = cut*np.max(q2)
        mask = q2>K_cut
        test[mask] = 0
        return np.fft.ifft2(test)

# generalized 2D symmetries
class PFC_gen(PFC_common):
    #steps (int): number of collocation points to use for each axis
    #epsilon (float): value of the phenomenological temperature
    #b_vec, tau, alpha (floats): parameters of the generalized model, see [1], must have the same dimension of Q_vec
    #Q_vec (floats): set of PRINCIPAL WAVEVECTORS, defining the crystal structure. For instance the traingle has Q_1=1, 
    #the square Q_1=1 and Q_2 = sqrt(2)
    #This class has two sets of CRYSTALLOGRAPHIC VECTORS, corresponding to those defining the square symmetry 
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

    #Initialize a uniform field (using the float value psi_basis)
    def set_uniform(self,psi_basis):
        self.psi = psi_basis * np.ones_like(self.psi)

    #Initialize a crystal seed at the senter of the lattice:
    #-psi_basis: average value of the density field
    #The other parameters, besides for x0,y0 are the same of PFC_common.init_crystal_seed
    def init_crystal_seed_center(self, psi_basis, mod, x, y, steps, width, angle, mult, shape = "hexagon", modulate = True, R = 5, p = 1, R_1 = 10, R_2 = 5):
        A_s = mod[0]
        B_s = mod[1]
        psi_unif = psi_basis * np.ones((steps,steps))
        first_reciprocal = self.init_crystal_seed(x,y,0,0,self.vectors1,angle,mult,shape,modulate,R,p,R_1,R_2)
        second_reciprocal = self.init_crystal_seed(x,y,0,0,self.vectors2,angle,mult,shape,modulate,R,p,R_1,R_2)
        self.psi = psi_unif + 2*A_s*first_reciprocal+2*B_s*second_reciprocal

    #Initialize a crystal seed at the random locations in the lattice:
    #-psi_basis: average value of the density field
    #-n_seeds: number of seeds to use
    #The other parameters, besides for x0,y0 and angles are the same of PFC_common.init_crystal_seed 
    def init_random_crystal_seeds(self, psi_basis, mod, x, y, steps, width, n_seeds,mult, shape = "hexagon", modulate = True, R = 5, p = 1, R_1 = 10, R_2 = 5):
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
            first_reciprocal = self.init_crystal_seed(x,y,int(rand_coord[0]),int(rand_coord[1]),self.vectors1,rand_angle[0],mult,shape,modulate,R,p,R_1,R_2)
            second_reciprocal = self.init_crystal_seed(x,y,int(rand_coord[0]),int(rand_coord[1]),self.vectors2,rand_angle[0],mult,shape,modulate,R,p,R_1,R_2)
            psi = psi_unif + 2*A_s*first_reciprocal+2*B_s*second_reciprocal
            psi_unif = psi
            
        self.psi = psi
        return angles, positions

    #Computes the energy density of the field (spectral method)
    def energy_density(self,q2):
        psi_hat = np.fft.fft2(self.psi)
        operator = self.alpha
        for i in range(0,len(self.b_vec)):
            operator*= ((self.Q_vec[i]**2-q2)**2 + self.b_vec[i])
        energy = 0.5*np.fft.fft2(self.psi*np.fft.ifft2((-self.epsilon + operator)*psi_hat)) - (1.0/3.0)*self.tau*np.fft.fft2(self.psi**3) + 0.25 * np.fft.fft2(self.psi**4)
        return np.real(np.fft.ifft2(energy))
    
    #Computes the chemical potential of the field (spectral method)
    def mu(self, q2):
        psi_hat = np.fft.fft2(self.psi)
        operator = self.alpha
        for i in range(0,len(self.b_vec)):
            operator*= ((self.Q_vec[i]**2-q2)**2 + self.b_vec[i])
        mu_hat = (-self.epsilon +operator)*psi_hat - self.tau*np.fft.fft2(self.psi**2) + np.fft.fft2(self.psi**3)
        return np.real(np.fft.ifft2(mu_hat))
    
    #Computes the microscopic stress tensor of the field sigma_ij (spectral method). See [2] for analytic treatment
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
    
    #Computes the complex amplitudes for the different modes. See APFC model for more info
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
    
    #Gets the strain tensor
    def get_strain(self,phase_derivatives):
        du = [[phase_derivatives[1][0],phase_derivatives[1][1]],
            [phase_derivatives[0][0],phase_derivatives[0][1]]]
        
        return [[du[0][0],0.5*(du[0][1] + du[1][0])],
                [0.5*(du[0][1] + du[1][0]),du[1][1]]]

    #gets the torsion tensor
    def get_torsion(self,phase_derivatives):
        du = [[phase_derivatives[1][0],phase_derivatives[1][1]],
            [phase_derivatives[0][0],phase_derivatives[0][1]]]
        
        return [[np.zeros_like(du[0][0]),0.5*(du[0][1] - du[1][0])],
                [0.5*(du[1][0] - du[0][1]),np.zeros_like(du[1][1])]]
    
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
        

#triangular symmetri
class PFC_hex(PFC_common):
    #This class just needs the number of collocation points and phenomenological temperature as init parameters
    def __init__(self, steps, epsilon):
        super().__init__(steps)
        self.epsilon = epsilon
        self.vectors = [[0,1],[np.sqrt(3)/2.0,-0.5],[-np.sqrt(3)/2.0,-0.5]]

    #Function to initialize the profile seed:
    #-psi_basis: average value of the density field
    #-psi_T: amplitude of the periodic deviation from the average
    #-x,y: lattice coordinates
    #-steps: number of collocation points
    #-positions: seed location, e.g.: [[0,0],[12,23],[-10,55]]
    #-angles: seed orientations in degrees °, e.g.: [12,46,129]
    #The other parameters are the same ofPFC_common.init_crystal_seed 
    def init_profile(self, psi_basis, psi_T, x, y, steps, positions, angles, mult,shape = "hexagon", modulate = True, R = 5, gridmode = "centeredGrid", R_1 = 10, R_2=6.5, p=1):
        self.psi = psi_basis * np.ones((steps,steps))
        for i in range(len(positions)):
            self.psi += 0.5*psi_T* self.init_crystal_seed(x,y,positions[i][0],positions[i][1],self.vectors,angles[i],mult, shape = shape, modulate = modulate, R=R, R_1=R_1, R_2=R_2, p=p)
    
    #Initialize a crystal seed at the center of the lattice:
    #-psi_basis: average value of the density field
    #-psi_T: amplitude of the periodic deviation from the average
    #The other parameters are the same of PFC_common.init_crystal_seed
    def init_crystal_seed_center(self, psi_basis, psi_T, x, y, steps, width, angle, mult ,shape = "hexagon", modulate = True, R = 5, gridmode = "centeredGrid", R_1 = 10, R_2=6.5, p=1):
        psi_unif = psi_basis * np.ones((steps,steps))
        if(gridmode=="centeredGrid"):
            self.psi = psi_unif + 0.5*psi_T* self.init_crystal_seed(x,y,0,0,self.vectors,angle,mult, shape = shape, modulate = modulate, R=R, R_1=R_1, R_2=R_2, p=p)
        else:
            self.psi = psi_unif + 0.5*psi_T* self.init_crystal_seed(x,y,width/2,width/2,self.vectors,angle,mult, shape = shape, modulate = modulate, R=R, R_1=R_1, R_2=R_2)

    #Initialize a stripe seed at the center of the lattice:
    #-psi_basis: average value of the density field
    #-psi_T: amplitude of the periodic deviation from the average
    #The other parameters are the same of PFC_common.init_crystal_seed
    def init_stripe_seed_center(self, psi_basis, psi_T, x, y, steps, width, mult, R):
        psi_unif = psi_basis * np.ones((steps,steps))
        if(gridmode=="centeredGrid"):
            self.psi = psi_unif + 0.5*psi_T* self.init_stripe_seed(x, y, 0, 0, mult, R)
        else:
            self.psi = psi_unif + 0.5*psi_T* self.init_stripe_seed(x, y, width/2, width/2, mult, R)

    #Modification of previous functions, which creates a cell divided into 4 or 9 subcells (can be extended to 16,25,...) and puts a seed
    #in the center each subcell
    def init_crystal_seed_center_extend(self, psi_basis, psi_T, x, y, steps, width, angle, mult ,shape = "hexagon", modulate = True, R = 5, gridmode = "centeredGrid", R_1 = 10, R_2=6.5, p=1, n_cells=1):
        psi_unif = psi_basis * np.ones((steps,steps))
        if(not(n_cells in [1,4,9])):
            self.init_crystal_seed_center(psi_basis, psi_T, x, y, steps, width, angle, mult ,shape = shape, modulate = modulate, R = R, gridmode = gridmode, R_1 = R_1, R_2=R_2, p=p)
        if(gridmode=="centeredGrid"):
            if(n_cells==4):
                centers = [[-width/4,-width/4],[width/4,-width/4],[-width/4,width/4],[width/4,width/4]]
            if(n_cells==9):
                centers = [[-width/3,-width/3],[-width/3,0],[-width/3,width/3],[width/3,-width/3],[width/3,0],[width/3,width/3],[0,-width/3],[0,0],[0,width/3]]
            self.psi = psi_unif
            for cen in centers:
                self.psi += 0.5*psi_T* self.init_crystal_seed(x,y,cen[0],cen[1],self.vectors,angle,mult, shape = shape, modulate = modulate, R=R, R_1=R_1, R_2=R_2, p=p)
        else:
            raise NotImplementedError("Not implemented")
    
    #Initialize the density profile with the sseds at random locations
    def init_random_crystal_seeds(self, psi_basis, psi_T, x, y, steps, width, n_seeds, mult, shape = "hexagon", modulate = True, R = 5, gridmode = "centeredGrid", R_1 = 10, R_2=6.5, p=1):
        psi_unif = psi_basis * np.ones((steps,steps))
        angles = []
        positions = []

        for seed in range(0,n_seeds):
            #For each seed generates the coordinates of its center and a given angle. This last is used to rotate the seed
            if(gridmode == "centeredGrid"):
                rand_coord = np.random.rand(2)*width - width/2
            else:
                rand_coord = np.random.rand(2)*width

            rand_angle = np.random.rand(1)*360
            angles.append(rand_angle[0])
            positions.append([int(rand_coord[0]),int(rand_coord[1])])
            #rand_mult = 1
            psi = psi_unif + 0.5*psi_T* self.init_crystal_seed(x,y,int(rand_coord[0]),int(rand_coord[1]),self.vectors,rand_angle[0], mult, shape = shape, modulate = modulate, R=R, R_1 = R_1, R_2=R_2, p=p)
            psi_unif = psi

        self.psi = psi
        return angles, positions

    #Modification of previous functions, which creates a cell divided into 4 or 9 subcells (can be extended to 16,25,...) and puts a seed
    #at a random location and angle in each subcell
    def init_random_crystal_seeds_extend(self, psi_basis, psi_T, x, y, steps, width, n_seeds, mult, shape = "hexagon", modulate = True, R = 5, gridmode = "centeredGrid", R_1 = 10, R_2=6.5, p=1, n_cells=1):
        psi_unif = psi_basis * np.ones((steps,steps))
        angles = []
        positions = []

        if(not(n_cells in [1,4,9])):
            self.init_random_crystal_seeds(psi_basis, psi_T, x, y, steps, width, angle, mult ,shape = shape, modulate = modulate, R = R, gridmode = gridmode, R_1=R_1, R_2=R_2, p=p)
        for seed in range(0,n_seeds):
            #For each seed generates the coordinates of its center and a given angle. This last is used to rotate the seed
            if(n_cells == 4):
                if(gridmode == "centeredGrid"):
                    rand_coord_0 = [np.random.rand(1)*(-width/2),np.random.rand(1)*(-width/2)]
                    rand_coord_1 = [np.random.rand(1)*(-width/2),np.random.rand(1)*(width/2)]
                    rand_coord_2 = [np.random.rand(1)*(width/2),np.random.rand(1)*(-width/2)]
                    rand_coord_3 = [np.random.rand(1)*(width/2),np.random.rand(1)*(width/2)]
                    rand_coords = [rand_coord_0,rand_coord_1,rand_coord_2,rand_coord_3]
                else:
                    raise NotImplementedError("Not implemented")

                rand_angles = np.random.rand(4)*360
                for angle in rand_angles:
                    angles.append(angle)
                for rand_coord in rand_coords:
                    positions.append([int(rand_coord[0]),int(rand_coord[1])])
                #rand_mult = 1
                for i in range(n_cells):
                    self.psi = psi_unif + 0.5*psi_T* self.init_crystal_seed(x,y,int(rand_coords[i][0]),int(rand_coords[i][1]),self.vectors,rand_angles[i],mult, shape = shape, modulate = modulate, R=R, R_1=R_1, R_2=R_2, p=p)
                    print(self.psi)
                    psi_unif = self.psi

        return angles, positions

    #Computes the energy density
    def energy_density(self, q2):
        psi_hat = np.fft.fft2(self.psi)
        operator_on_psi = np.real(np.fft.ifft2(((1-q2)**2)*psi_hat))
        return 0.5*(-self.epsilon)*self.psi**2 + 0.5*self.psi*operator_on_psi + 0.25*self.psi**4
    
    #Computes the chemical potential
    def mu(self, q2):
        mu_hat = ((1-q2)**2-self.epsilon)*np.fft.fft2(self.psi)+np.fft.fft2(self.psi**3)
        return np.real(np.fft.ifft2(mu_hat))
    
    #Computes the microscopic stress tensor of the field sigma_ij (spectral method). See [2] for analytic treatment
    def micro_elasticity(self,i,j, qx, qy, q2):
        delta_part = 0
        if(i==j):
            delta_part = self.energy_density(q2)-self.mu(q2)*self.psi
        psi_hat = np.fft.fft2(self.psi)
        q_i = qx if i==0 else qy
        q_j = qx if j==0 else qy
        h_part = np.fft.ifft2(-((1-q2))*psi_hat)*np.fft.ifft2((1j*q_i)*(1j*q_j)*psi_hat) + np.fft.ifft2(((1-q2))*(1j*q_i)*psi_hat)*np.fft.ifft2(1j*q_j*psi_hat)
        return np.real(delta_part+h_part)
    
    #Computes the complex amplitudes for the different modes. See APFC model for more info
    def get_amplitudes(self, x, y, steps, angle, sig):
        field = torch.tensor(self.psi)
        x = torch.tensor(x)
        y = torch.tensor(y)

        ampl = []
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
            #field_times_phase = field_times_phase.reshape(1,1,steps,steps)
            #ampl.append(F.conv2d(field_times_phase,kernel,padding="same").squeeze(0).squeeze(0).numpy())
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

    #UPDATE FUNCTION
    #-dt: integration step
    #-mob: mobility coefficient (often written as M in the literature)
    #-q2 (numpy array): array with the possible values of q2 for the given discretization (for instance, the one obtained with np.fft
    #   .fftfreq) 
    def update(self,dt,mob, q2):
        psi_hat = np.fft.fft2(self.psi)
        psi_hat = (psi_hat - mob*q2*(np.fft.fft2(self.psi**3)*dt))/(1+mob*q2*((1-q2)**2-self.epsilon)*dt)
        self.psi= np.real(np.fft.ifft2(psi_hat))

# @njit
# def update_njit(dt,mob, q2, psi, k, lamb, delta):
#         psi_hat = np.fft.fft2(psi)
#         non_linear_hat = - delta*np.fft.fft2(psi**2)/2.0+np.fft.fft2(psi**3)/3.0
#         psi_hat = (psi_hat - mob*q2*non_linear_hat*dt)/(1-dt*mob*(-lamb*q2+2*k*q2**2-k*q2**3))
#         return np.real(np.fft.ifft2(psi_hat))
# @njit
# def energy_density_njit(q2,psi,k,lamb,delta):
#         psi_hat = np.fft.fft2(psi)
#         operator_on_psi = np.real(np.fft.ifft2(((1-q2)**2)*psi_hat))
#         return 0.5*(lamb-k)*psi**2 + 0.5*k*psi*operator_on_psi + (1.0/12.0)*psi**4 - (1.0/6.0)*delta*psi**3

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
