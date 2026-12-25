import tkinter as tk
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.animation as animation
import utilities.PFC as PFC
from utilities.PFC_classes import PFC_hex, PFC_gen

a0 = 7
G_th = 0.5

class common_structure():
    def __init__(self, window, width, steps, timestep,psi_basis, epsilon, beta, repeat, symmetry,correct):
        self.width = width
        if(correct):
            self.width = 1.002*width
        self.steps = steps
        self.epsilon = epsilon
        self.psi_basis = psi_basis
        self.beta = beta
        self.repeat = repeat
        self.dt = timestep

        self.y, self.x = np.meshgrid(np.linspace(-self.width/2, self.width/2, self.steps), np.linspace(-self.width/2, self.width/2, self.steps))

        self.dx = self.width/(self.steps)
        self.dy = self.dx

        if(symmetry == "hex"):
            self.reciprocal_vectors = [[[0,1],[-0.5*np.sqrt(3),-0.5],[0.5*np.sqrt(3),-0.5]]]
            self.mod = -(4.0/5.0)*(self.psi_basis+(1.0/3.0)*np.sqrt(15*self.epsilon-36*(self.psi_basis**2)))
            self.psi_obj = PFC_hex(steps,epsilon)
            #self.mod=-1
            #self.psi_obj = PFC_hex_v2(steps,0.6,0.46,1)
            self.amplitude_options = ["Re(A_1)","Im(A_1)","Re(A_2)","Im(A_2)","Re(A_3)","Im(A_3)","|A_1|","|A_2|","|A_3|", "Constraint 2x", "Constraint 2y", "u_x", "u_y", "e_00", "e_01", "e_10", "e_11","w_01","w_10"]
            self.amplitude = [np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))]
            self.amplitude_imlogs = [np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))]
            self.derivative_tensor = [[np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))],[np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))]]
        else:
            self.reciprocal_vectors = [[[0,1],[1,0]],[[1,1],[1,-1]]]
            #self.mod = [0.1,0.1]
            self.psi_obj = PFC_gen(steps,epsilon,[0,0],[1,np.sqrt(2)],0,1)
            self.amplitude_options = ["Re(A_1)","Im(A_1)","Re(A_2)","Im(A_2)","Re(B_1)","Im(B_1)","Re(B_2)","Im(B_2)","|B_1|","|B_2|","|A_1|","|A_2|", "u_x", "u_y", "e_00", "e_01", "e_10", "e_11","w_01","w_10"]
            self.amplitude = [np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))]
            self.amplitude_imlogs = [np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))]
            self.derivative_tensor = [[np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))],[np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))]]

        self.unit_cell_length = a0
        self.kernel = np.exp((-(self.x-width/2)**2-(self.y-width/2)**2)/(2*a0**2))/(2*np.pi*a0**2)

        kernel_width = 3*a0
        y_kernel, x_kernel = np.meshgrid(np.linspace(0, kernel_width, kernel_width), np.linspace(0, kernel_width, kernel_width))
        x_kernel = torch.tensor(x_kernel,dtype=torch.complex128)
        y_kernel = torch.tensor(y_kernel,dtype=torch.complex128)
        kernel = (1/(2*np.pi*self.unit_cell_length**2))*torch.exp((-(x_kernel-kernel_width/2)**2-(y_kernel-kernel_width/2)**2)/(2*self.unit_cell_length**2)).reshape((1,1,kernel_width,kernel_width))
        self.amplitude_kernel = kernel / torch.sum(kernel)

        self.MSE = torch.nn.MSELoss()
        self.MAE = torch.nn.L1Loss()

        self.conv = torch.nn.Conv2d(1,1,kernel_width,1,padding=kernel_width//2,padding_mode="circular", bias=False)
        self.conv.weight.data = self.amplitude_kernel

        self.psi = np.zeros((steps,steps))
        self.psi_init = np.zeros((steps,steps))
        self.energy = np.zeros((steps,steps))
        self.stress = np.zeros((steps,steps))
        #self.stress_coarse = np.zeros((steps,steps))
        self.displ_x = np.zeros((steps,steps))
        self.displ_y = np.zeros((steps,steps))
        self.strain_tensor = [[np.zeros((steps,steps)),np.zeros((steps,steps))],[np.zeros((steps,steps)),np.zeros((steps,steps))]]
        self.torsion_tensor = [[np.zeros((steps,steps)),np.zeros((steps,steps))],[np.zeros((steps,steps)),np.zeros((steps,steps))]]
        self.field_to_show = np.zeros((steps,steps))

        self.t = 0
        self.frame = 0
        self.energies = []
        self.energies_der = []
        self.max = []
        self.min = []
        self.time = []
        self.angles = []
        self.positions = []

        self.show_energy = False
        self.show_psi = True
        self.show_psi_hat = False
        self.show_stress = False
        self.show_coarse = False
        self.show_amplitude_test = False

        self.rewinding = False
        self.phase = 1

        self.amplitude_choice = tk.StringVar(value="Re(A_1)")
        self.stress_choice = tk.StringVar(value="00")
        self.stress_options = ["00","01","10","11"]
        self.angle_choice = tk.StringVar(value='')
        self.angle_options = ['']

        self.window = window
        self.running = False
        # self.draw_on = False

        q = 2*np.pi*np.fft.fftfreq(steps,self.dx)
        self.qx = np.zeros((steps,steps))
        self.qy = np.zeros((steps,steps))
        self.q2 = np.zeros((steps,steps))

        for i in range(steps):
            for j in range(steps):
                self.qx[i,j] = q[i]
                self.qy[i,j] = q[j]
                self.q2[i,j] = q[i]**2 + q[j]**2

        self.controls = tk.Frame(window) #Crea un box per contenere i vari controlli
        self.controls.pack(fill=tk.X)

        self.amplitude_menu = tk.OptionMenu(self.window,self.amplitude_choice,*self.amplitude_options)
        self.amplitude_menu.pack()
        self.stress_menu = tk.OptionMenu(self.window,self.stress_choice,*self.stress_options)
        self.stress_menu.pack()
        self.angle_menu = tk.OptionMenu(self.window,self.angle_choice,*self.angle_options)
        self.angle_menu.pack()

        tk.Button(
            self.controls,
            command=self.pause,
            text="Pause"
        ).pack(side=tk.LEFT)

        self.resume_button = tk.Button(
            self.controls,
            command=self.resume,
            text="Resume"
        )
        self.resume_button.pack(side=tk.LEFT)

        tk.Button(
            self.controls,
            command=self.switch_to_energy,
            text="Energy"
        ).pack(side=tk.LEFT)

        tk.Button(
            self.controls,
            command=self.switch_to_stress,
            text="Stress"
        ).pack(side=tk.LEFT)

        tk.Button(
            self.controls,
            command=self.switch_to_stress_coarse,
            text="Coarse/Non-coarse"
        ).pack(side=tk.LEFT)

        tk.Button(
            self.controls,
            command=self.switch_to_psi,
            text="Psi"
        ).pack(side=tk.LEFT)

        tk.Button(
            self.controls,
            command=self.switch_to_psi_hat,
            text="Psi_hat"
        ).pack(side=tk.LEFT)

        tk.Button(
            self.controls,
            command=self.switch_to_amplitude_test,
            text="amplitude"
        ).pack(side=tk.LEFT)

        self.rewind_button = tk.Button(
            self.controls,
            command=self.rewind,
            text="rewind"
        )

    def pause(self):
        self.running = False
        self.rewind_button.pack()

    def resume(self):
        # self.angle_choice.set('')
        #Here we update the list of angles, so that it can be used for computing the amplitudes with respect to the wanted angle
        self.rewind_button.pack_forget()
        if(not(self.rewinding)):
            self.psi_init = self.psi.copy()
        if(not(self.show_amplitude_test)):
            self.angle_menu['menu'].delete(0, 'end')

            # Insert list of new options (tk._setit hooks them up to var)
            for choice in self.angle_options:
                self.angle_menu['menu'].add_command(label=choice, command=tk._setit(self.angle_choice, choice))

            self.angle_choice.set(self.angle_options[0])
        self.running = True
        self.draw_on = False

    def rewind(self):
        self.rewinding = True
        self.psi = self.psi_init.copy()
        self.rewind_button.pack_forget()
        self.resume_button.pack(side=tk.LEFT)
        self.graph.set_array(self.psi)
        self.psi_obj.set_profile(self.psi)
        self.time = []
        self.energies = []
        self.max = []
        self.min = []
        self.t = 0
        self.frame = 0
        self.plot.set_data([],[])

    def switch_to_stress(self):
        self.show_stress = True
        #self.show_coarse = False
        self.show_psi = False
        self.show_energy = False
        self.show_amplitude_test = False
        self.show_psi_hat = False

    def switch_to_stress_coarse(self):
        self.show_coarse = not(self.show_coarse)

    def switch_to_psi(self):
        self.show_stress = False
        #self.show_coarse = False
        self.show_psi = True
        self.show_energy = False
        self.show_amplitude_test = False
        self.show_psi_hat = False

    def switch_to_energy(self):
        self.show_stress = False
        #self.show_coarse = False
        self.show_psi = False
        self.show_energy = True
        self.show_amplitude_test = False
        self.show_psi_hat = False

    def switch_to_amplitude_test(self):
        self.show_stress = False
        #self.show_coarse = False
        self.show_psi = False
        self.show_energy = False
        self.show_amplitude_test = True
        self.show_psi_hat = False

    def switch_to_psi_hat(self):
        self.show_stress = False
        #self.show_coarse = False
        self.show_psi = False
        self.show_energy = False
        self.show_amplitude_test = False
        self.show_psi_hat = True

    def show_data(self):
        if(len(self.time)):
            self.ax_plot.set_xlim(self.time[0],self.time[-1])
        choice = self.right_plot_choice.get()
        if(choice=="Energy"):
            self.plot.set_data(self.time,self.energies)
            self.ax_plot.set_title("Mean energy")
            if(len(self.energies)>=1):
                self.ax_plot.set_ylim(min(self.energies),max(self.energies))
        elif(choice=="Max"):
            self.plot.set_data(self.time,self.max)
            self.ax_plot.set_title("Max of psi")
            if(len(self.max)>=1):
                self.ax_plot.set_ylim(min(self.max),max(self.max))
        elif(choice=="Min"):
            self.plot.set_data(self.time,self.min)
            self.ax_plot.set_title("Min of psi")
            if(len(self.max)>=1):
                self.ax_plot.set_ylim(min(self.min),max(self.min))

        if(self.show_psi):
            #self.graph.set_array(self.psi)
            self.field_to_show = self.psi
            self.graph.set_clim(vmin=-1,vmax=1)
        elif(self.show_psi_hat):
            test = np.abs(np.fft.fft2(self.psi))
            arr = np.log10(test/np.max(test))
            #self.graph.set_array(arr)
            self.field_to_show = arr
            self.graph.set_clim(vmin=-10,vmax=0)
        elif(self.show_energy):
            self.field_to_show = self.energy
            #self.graph.set_array(self.energy)
            self.graph.set_clim(vmin=-1,vmax=1)
        elif(self.show_stress):
            self.field_to_show = self.stress
            self.graph.set_clim(vmin=-1,vmax=1)
        elif(self.show_amplitude_test):
            string = self.amplitude_choice.get()
            if(string=="Re(A_1)"):
                self.field_to_show = np.real(self.amplitude[0])
            elif(string=="Im(A_1)"):
                self.field_to_show = np.imag(self.amplitude[0])
            elif(string=="Re(A_2)"):
                self.field_to_show = np.real(self.amplitude[1])
            elif(string=="Im(A_2)"):
                self.field_to_show = np.imag(self.amplitude[1])
            elif(string=="Re(A_3)" or string=="Re(B_1)"):
                self.field_to_show = np.real(self.amplitude[2])
            elif(string=="Im(A_3)"or string=="Im(B_1)"):
                self.field_to_show = np.imag(self.amplitude[2])
            elif(string=="Re(B_2)"):
                self.field_to_show = np.real(self.amplitude[3])
            elif(string=="Im(B_2)"):
                self.field_to_show = np.imag(self.amplitude[3])
            elif(string=="|A_1|"):
                self.field_to_show = np.abs(self.amplitude[0])
            elif(string=="|A_2|"):
                self.field_to_show = np.abs(self.amplitude[1])
            elif(string=="|A_3|" or string == "|B_1|"):
                self.field_to_show = np.abs(self.amplitude[2])
            elif(string == "|B_2|"):
                self.field_to_show = np.abs(self.amplitude[3])
            # elif(string=="Constraint 1"):
            #     self.field_to_show = self.amplitude_imlogs[0] + self.amplitude_imlogs[1] + self.amplitude_imlogs[2])
            elif(string=="Constraint 2x"):
                self.field_to_show = self.derivative_tensor[0][0] + self.derivative_tensor[1][0] + self.derivative_tensor[2][0]
            elif(string=="Constraint 2y"):
                self.field_to_show = self.derivative_tensor[0][1] + self.derivative_tensor[1][1] + self.derivative_tensor[2][1]
            elif(string=="Constraint sq1.1x"):
                self.field_to_show = self.derivative_tensor[0][1] + self.derivative_tensor[1][1] + self.derivative_tensor[2][1]
            elif(string=="u_x"):
                self.field_to_show = self.displ_x
            elif(string=="u_y"):
                self.field_to_show = self.displ_y
            elif(string=="e_00"):
                self.field_to_show = self.strain_tensor[0][0]
            elif(string=="e_01"):
                self.field_to_show = self.strain_tensor[0][1]
            elif(string=="e_10"):
                self.field_to_show = self.strain_tensor[1][0]
            elif(string=="e_11"):
                self.field_to_show = self.strain_tensor[1][1]
            elif(string=="w_01"):
                self.field_to_show = self.torsion_tensor[0][1]
            elif(string=="w_10"):
                self.field_to_show = self.torsion_tensor[1][0]

            if(string in ["e_00","e_10","e_01","e_11","w_01","w_10"]):
                self.graph.set_clim(vmin=-5,vmax=5)
            else:
                self.graph.set_clim(vmin=-1,vmax=1)

        if(self.show_coarse):
            self.graph.set_array(PFC.convolute_PSEUDO(self.field_to_show,self.kernel))
        else:
            self.graph.set_array(self.field_to_show)

        if(self.show_stress and self.show_coarse):
            if(self.stress_choice.get() in ["01","10"]):
                self.graph.set_clim(vmin=-0.1,vmax=0.1)
            else:
                self.graph.set_clim(vmin=-1,vmax=1)

class live_animation(common_structure):
    def __init__(self, window, width, steps, timestep,psi_basis, epsilon, beta, repeat, symmetry,correct, mult, mode,R, model=None):
        super().__init__(window, width, steps, timestep, psi_basis, epsilon, beta, repeat, symmetry,correct)
        self.repeat = repeat
        self.window = window
        self.running = False
        self.draw_on = False
        self.mult = mult
        self.frame_data = []

        self.R=R

        self.mode = mode
        self.model = model

        self.right_plot_choice = tk.StringVar(value="Energy")
        self.right_plot_options = ["Energy","Max","Min"]
        self.right_plot_menu = tk.OptionMenu(self.window,self.right_plot_choice,*self.right_plot_options)
        self.right_plot_menu.pack()

        self.fig, self.axes = plt.subplots(1,2)
        self.ax = self.axes[0]
        self.ax_plot = self.axes[1]
        self.colmap = mpl.colormaps['seismic']
        self.graph = self.ax.pcolormesh(self.x,self.y,self.psi,cmap=self.colmap,vmin=-1,vmax=1)
        self.plot, = self.ax_plot.plot(0,0)
        self.ax_plot.grid()
        self.fig.colorbar(self.graph,ax=self.ax)
        self.cursor_info = self.ax.text(0.02, 1.12, '', transform=self.ax.transAxes, fontsize=10,
               bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

        self.canvas = FigureCanvasTkAgg(self.fig, master=window)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)

        self.textbox = tk.Text(self.window,height=6,width=70)
        tk.Label(self.window,text="Seed information").pack(side=tk.TOP)
        self.textbox.pack(side=tk.TOP)

        tk.Button(
            self.controls,
            command=self.set_state,
            text="Set state"
        ).pack(side=tk.LEFT)

        tk.Button(
            self.controls,
            command=self.close,
            text="Close"
        ).pack(side=tk.LEFT)

        tk.Button(
            self.controls,
            command=self.save,
            text="Save"
        ).pack(side=tk.LEFT)

        tk.Button(
            self.controls,
            command=self.draw_mode,
            text="Draw mode"
        ).pack(side=tk.LEFT)

        self.rewind_button = tk.Button(
            self.controls,
            command=self.rewind,
            text="rewind"
        )

        self.canvas.mpl_connect(
            "button_press_event",
            self.on_click
        )

        self.canvas.mpl_connect('motion_notify_event', self.over)

        self.anim = animation.FuncAnimation(
            self.fig,
            self.update,
            interval=50,
            blit=False
        )

    def close(self):
        self.running = False
        self.anim.event_source.stop()
        plt.close(self.fig)
        self.window.destroy()

    def save(self):
        self.running = False
        popup = tk.Toplevel(self.window)
        option = tk.StringVar(popup,"1")
        tk.Radiobutton(popup, text="Initial frame", variable = option, value = "1").pack()
        tk.Radiobutton(popup, text="All frames", variable = option, value = "2").pack()
        tk.Radiobutton(popup, text="Final frame", variable = option, value = "3").pack()

        if(not(os.path.exists("saved"))):
            os.mkdir("saved")

        def close_popup():
            if(option.get()=="1"):
                np.save("saved/frame_0.npy",self.frame_data[0])
            elif(option.get()=="2"):
                for i in range(len(self.frame_data)):
                    np.save("saved/frame_{}.npy".format(i),self.frame_data[i])
            elif(option.get()=="3"):
                np.save("saved/frame_{}.npy".format(len(self.frame_data)-1),self.frame_data[-1])

            popup.destroy()

        tk.Button(popup,command=close_popup,text="Enter").pack()

    def draw_mode(self):
        self.rewinding = False
        self.psi = self.psi_basis * np.ones_like(self.psi)
        self.textbox.delete("1.0", tk.END)
        self.angle_options = []
        self.angles = []
        self.positions = []
        self.psi_obj.set_profile(self.psi)
        # self.stress = micro_elasticity(self.psi,self.qx,self.qy,self.q2,self.epsilon,0,1)
        self.stress = self.psi_obj.micro_elasticity(0,1,self.qx,self.qy,self.q2)
        # self.energy = PFC.PFC_energy_density_PSEUDO(self.psi,self.epsilon,self.q2)
        self.energy = self.psi_obj.energy_density(self.q2)
        self.show_data()
        self.running = False
        self.draw_on = True

    def over(self,event):
        mx, my = event.xdata,event.ydata
        if(mx is None or my is None):
            self.cursor_info.set_text('')
            return
        self.cursor_info.set_text("field({},{}) = {:.2E}".format(int(mx),int(my),self.graph.get_array()[int(mx),int(my)]))

    def on_click(self,event):
        if(event.xdata is None or event.ydata is None):
            return
        if(self.draw_on):
            bg = self.psi.copy()
            for reciprocal_vectors in self.reciprocal_vectors:
                self.psi += 0.5*self.mod*self.psi_obj.init_crystal_seed(self.x,self.y,event.xdata,event.ydata,reciprocal_vectors,0,self.mult,shape="L_p",p = 2,R=self.R)
                # bg = self.psi.copy()

            self.show_data()

            popup = tk.Toplevel(self.window)
            angle = tk.DoubleVar(popup)

            def close_popup():
                popup.destroy()
                self.angles.append(angle.get())
                self.positions.append([int(event.xdata),int(event.ydata)])
                for reciprocal_vectors in self.reciprocal_vectors:
                    nonlocal bg
                    self.psi = bg + 0.5*self.mod*self.psi_obj.init_crystal_seed(self.x,self.y,event.xdata,event.ydata,reciprocal_vectors,angle.get(),self.mult,shape="L_p",p = 2,R=self.R)
                    bg = self.psi.copy()
                self.psi_obj.set_profile(self.psi)
                self.show_data()
                self.angle_options.append(str(len(self.angles)-1))
                self.textbox.insert(tk.END,"Seed #{}: theta={:.2f}, (x,y)=({},{})\n".format(len(self.angles),self.angles[-1],self.positions[-1][0],self.positions[-1][1]))

            tk.Entry(popup,width=20,textvariable=angle).pack()
            tk.Button(popup,command=close_popup,text="Enter").pack()

    def set_state(self):
        self.rewinding = False
        if(not(self.running)):
            self.textbox.delete("1.0", tk.END)
            self.angle_options = []
            self.angles, self.positions = self.psi_obj.init_random_crystal_seeds(self.psi_basis,self.mod,self.x,self.y,self.steps,self.width,5,self.mult)
            for i in range(len(self.angles)):
                self.angle_options.append(str(i))
                self.textbox.insert(tk.END,"Seed #{}: theta={:.2f}, (x,y)=({},{})\n".format(i+1,self.angles[i],self.positions[i][0],self.positions[i][1]))
            # self.psi_obj.init_random_crystal_seeds(-0.3,[0.1,0.1],self.x,self.y,self.steps,self.width,5)
            self.psi = self.psi_obj.psi
            # self.psi = ut.init_random_square_crystal_seeds(-0.25,0.1,0.1,1,self.x,self.y,[[0,1],[1,0]],[[1,1],[1,-1]],self.width,self.steps)
            self.stress = self.psi_obj.micro_elasticity(0,1,self.qx,self.qy,self.q2)
            self.energy = self.psi_obj.energy_density(self.q2)
            self.stress_coarse = PFC.convolute_PSEUDO(self.stress,self.kernel)
            self.show_data()
        else:
            pass

    def update(self,_):
        if(not(self.running)):
            return
        for i in range(self.repeat):
            self.t+=self.dt
            if(self.mode=="pseudo"):
                self.psi_obj.update(self.dt,self.beta,self.q2)
            else:
                with torch.no_grad():
                    feature = torch.tensor(self.psi_obj.psi).unsqueeze(0).unsqueeze(0).unsqueeze(0).float()
                    #print("feature shape: {}".format(feature.shape))
                    pred = self.model(feature,future=(1))
                    #print("pred shape: {}".format(pred.shape))
                    self.psi_obj.set_profile(pred[0,1,0,:,:].numpy())

        self.psi = self.psi_obj.psi
        self.energy = self.psi_obj.energy_density(self.q2)
        self.energies.append(np.mean(self.energy))
        self.frame_data.append(self.psi)

        if(len(self.energies)>1 and not(self.rewinding)):
            self.energies_der.append(abs(self.energies[-1]-self.energies[-2])/self.dt)

        self.max.append(np.max(self.psi))
        self.min.append(np.min(self.psi))
        self.time.append(self.t)

        if(self.show_stress):
            string = self.stress_choice.get()
            if(string=="00"):
                self.stress = self.psi_obj.micro_elasticity(0,0,self.qx,self.qy,self.q2)
            elif(string=="01"):
                self.stress = self.psi_obj.micro_elasticity(0,1,self.qx,self.qy,self.q2)
            elif(string=="10"):
                self.stress = self.psi_obj.micro_elasticity(1,0,self.qx,self.qy,self.q2)
            elif(string=="11"):
                self.stress = self.psi_obj.micro_elasticity(1,1,self.qx,self.qy,self.q2)
        elif(self.show_amplitude_test):
            self.amplitude = self.psi_obj.get_amplitudes(self.x, self.y, self.steps, self.amplitude_kernel, self.angles[int(self.angle_choice.get())])
            self.derivative_tensor = PFC.get_phase_derivatives(self.amplitude,[self.qx,self.qy])
            self.strain_tensor = self.psi_obj.get_strain(self.derivative_tensor)
            self.torsion_tensor = self.psi_obj.get_torsion(self.derivative_tensor)

        self.show_data()
        self.frame += 1
        self.ax.set_title("frame {}".format(self.frame))

        if(self.rewinding):
            # print(len(self.energies_der))
            if(self.frame==len(self.energies_der)):
                self.running = False
                self.rewind_button.pack()
            else:
                der_max = np.max(self.energies_der)
                # print(self.energies_der[self.frame]/der_max)
                if(self.energies_der[self.frame]/der_max>G_th):
                    # print("phase 1")
                    if(self.phase == 2):
                        self.phase = 1
                        self.ax_plot.axvline(x = self.t,color="red",linestyle = ':',linewidth=1)
                else:
                    # print("phase 2")
                    if(self.phase == 1):
                        print("test")
                        self.phase = 2
                        self.ax_plot.axvline(x = self.t,color="green",linestyle = ':',linewidth=1)

        return self.graph,self.plot
'''
class display_animation(common_structure):
    def __init__(self, window, width, steps, timestep, psi_basis, epsilon, beta, repeat, symmetry,correct, ani_content, testset_content):
        super().__init__(window, width, steps, timestep, psi_basis, epsilon, beta, repeat, symmetry,correct)
        self.ani_content = ani_content
        self.psi_obj.set_profile(self.ani_content[0])
        self.psi = self.psi_obj.psi

        self.testset_content = testset_content

        self.right_plot_choice = tk.StringVar(value="Energy")
        self.right_plot_options = ["Energy","Max","Min","losses"]
        self.right_plot_menu = tk.OptionMenu(self.window,self.right_plot_choice,*self.right_plot_options)
        self.right_plot_menu.pack()

        if(symmetry=="hex"):
            self.psi_obj_testset = PFC_hex(steps,epsilon)
            self.amplitude_testset = [np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))]
            self.amplitude_imlogs_testset = [np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))]
            self.derivative_tensor_testset = [[np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))],[np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))]]
        else:
            self.psi_obj_testset = PFC_gen(steps,epsilon,self.psi_obj.b_vec,self.psi_obj.Q_vec,0,1)
            self.amplitude_testset = [np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))]
            self.amplitude_imlogs_testset = [np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))]
            self.derivative_tensor_testset = [[np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))],[np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps)),np.zeros((steps,steps))]]

        self.field_to_show_testset =np.zeros((steps,steps))
        self.psi_obj_testset.set_profile(self.testset_content[0])
        self.psi_testset = self.psi_obj_testset.psi

        self.energies_testset = []
        self.energies_der_testset = []
        self.max_testset = []
        self.min_testset = []
        self.MSE_data = []
        self.MAE_data = []
        self.angles_testset = []    #to be implemented
        self.positions_testset = [] #to be implemented

        self.fig, self.axes = plt.subplots(1,4)
        self.ax = self.axes[0]
        self.ax_testset = self.axes[1]
        self.ax_compare = self.axes[2]
        self.ax_plot = self.axes[3]
        self.ax_plot_testset = self.ax_plot.twinx()
        self.colmap = mpl.colormaps['seismic']
        self.graph = self.ax.pcolormesh(self.x,self.y,self.psi,cmap=self.colmap,vmin=-1,vmax=1)
        self.graph_testset = self.ax_testset.pcolormesh(self.x,self.y,self.psi_testset,cmap=self.colmap,vmin=-1,vmax=1)
        self.ax_testset.set_title("testset")
        self.graph_compare = self.ax_compare.pcolormesh(self.x,self.y,self.psi-self.psi_testset,cmap=self.colmap,vmin=-1,vmax=1)
        self.ax_compare.set_title("comparison")
        self.plot, = self.ax_plot.plot(0,0)
        self.plot_testset, = self.ax_plot_testset.plot(0,0)
        self.ax_plot.grid()
        self.fig.colorbar(self.graph,ax=self.ax)
        self.cursor_info = self.ax.text(0.02, 1.12, '', transform=self.ax.transAxes, fontsize=10,
               bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

        self.canvas = FigureCanvasTkAgg(self.fig, master=window)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)

        self.anim = animation.FuncAnimation(
            self.fig,
            self.update,
            interval=50,
            blit=False,
            frames=len(self.ani_content)
        )

        tk.Button(
            self.controls,
            command=self.close,
            text="Close"
        ).pack(side=tk.LEFT)

        self.canvas.mpl_connect('motion_notify_event', self.over)

    def close(self):
        self.running = False
        self.anim.event_source.stop()
        plt.close(self.fig)
        self.window.destroy()

    def rewind(self):
        self.rewinding = True
        self.psi = self.ani_content[0]
        self.psi_testset = self.testset_content[0]
        self.rewind_button.pack_forget()
        self.resume_button.pack(side=tk.LEFT)
        self.graph.set_array(self.psi)
        self.graph_testset.set_array(self.psi_testset)
        self.psi_obj.set_profile(self.psi)
        self.psi_obj_testset.set_profile(self.psi_testset)

        self.time = []
        self.energies = []
        self.max = []
        self.min = []
        self.energies_testset = []
        self.max_testset = []
        self.min_testset = []
        self.MSE_data = []
        self.MAE_data = []

        self.t = 0
        self.frame = 0
        self.plot.set_data([],[])
        self.plot_testset.set_data([],[])

    def over(self,event):
        mx, my = event.xdata,event.ydata
        if(mx is None or my is None):
            self.cursor_info.set_text('')
            return
        self.cursor_info.set_text("field({},{}) = {:.2E}".format(int(mx),int(my),self.graph.get_array()[int(mx),int(my)]))

    def show_data_testset(self):
        choice = self.right_plot_choice.get()
        self.plot_testset.set_color("green")
        if(choice=="Energy"):
            self.plot_testset.set_data(self.time,self.energies_testset)
            if(len(self.energies_testset)>=1):
                min_y = min([min(self.energies_testset),min(self.energies)])
                max_y = max([max(self.energies_testset),max(self.energies)])
                self.ax_plot.set_ylim(min_y,max_y)
                self.ax_plot_testset.set_ylim(min_y,max_y)
        elif(choice=="Max"):
            self.plot_testset.set_data(self.time,self.max_testset)
            if(len(self.max_testset)>=1):
                min_y = min([min(self.max_testset),min(self.max)])
                max_y = max([max(self.max_testset),max(self.max)])
                self.ax_plot.set_ylim(min_y,max_y)
                self.ax_plot_testset.set_ylim(min_y,max_y)
        elif(choice=="Min"):
            self.plot_testset.set_data(self.time,self.min_testset)
            if(len(self.max_testset)>=1):
                min_y = min([min(self.min_testset),min(self.min)])
                max_y = max([max(self.min_testset),max(self.min)])
                self.ax_plot.set_ylim(min_y,max_y)
                self.ax_plot_testset.set_ylim(min_y,max_y)
        elif(choice=="losses"):
            self.ax_plot.set_title("MSE vs MAE loss")
            self.plot.set_data(self.time,self.MSE_data)
            self.plot_testset.set_data(self.time,self.MAE_data)
            if(len(self.MSE_data)>=1):
                min_y = min([min(self.MSE_data),min(self.MAE_data)])
                max_y = max([max(self.MSE_data),max(self.MAE_data)])
                self.ax_plot.set_ylim(min_y,max_y)
                self.ax_plot_testset.set_ylim(min_y,max_y)

        if(self.show_psi):
            self.field_to_show_testset = self.psi_testset
            self.graph_testset.set_clim(vmin=-1,vmax=1)
        elif(self.show_psi_hat):
            test = np.abs(np.fft.fft2(self.psi_testset))
            arr = np.log10(test/np.max(test))
            self.field_to_show_testset = arr
            self.graph_testset.set_clim(vmin=-10,vmax=0)
        elif(self.show_energy):
            self.field_to_show_testset = self.energy_testset
            self.graph_testset.set_clim(vmin=-1,vmax=1)
        elif(self.show_stress):
            self.field_to_show_testset = self.stress_testset
            self.graph_testset.set_clim(vmin=-1,vmax=1)
        elif(self.show_amplitude_test):
            string = self.amplitude_choice.get()
            if(string=="Re(A_1)"):
                self.field_to_show_testset = np.real(self.amplitude_testset[0])
            elif(string=="Im(A_1)"):
                self.field_to_show_testset = np.imag(self.amplitude_testset[0])
            elif(string=="Re(A_2)"):
                self.field_to_show_testset = np.real(self.amplitude_testset[1])
            elif(string=="Im(A_2)"):
                self.field_to_show_testset = np.imag(self.amplitude_testset[1])
            elif(string=="Re(A_3)" or string=="Re(B_1)"):
                self.field_to_show_testset = np.real(self.amplitude_testset[2])
            elif(string=="Im(A_3)"or string=="Im(B_1)"):
                self.field_to_show_testset = np.imag(self.amplitude_testset[2])
            elif(string=="Re(B_2)"):
                self.field_to_show_testset = np.real(self.amplitude_testset[3])
            elif(string=="Im(B_2)"):
                self.field_to_show_testset = np.imag(self.amplitude_testset[3])
            elif(string=="|A_1|"):
                self.field_to_show_testset = np.abs(self.amplitude_testset[0])
            elif(string=="|A_2|"):
                self.field_to_show_testset = np.abs(self.amplitude_testset[1])
            elif(string=="|A_3|" or string == "|B_1|"):
                self.field_to_show_testset = np.abs(self.amplitude_testset[2])
            elif(string == "|B_2|"):
                self.field_to_show_testset = np.abs(self.amplitude_testset[3])
            # elif(string=="Constraint 1"):
            #     self.field_to_show_testset = self.amplitude_imlogs[0] + self.amplitude_imlogs[1] + self.amplitude_imlogs[2])
            elif(string=="Constraint 2x"):
                self.field_to_show_testset = self.derivative_tensor_testset[0][0] + self.derivative_tensor_testset[1][0] + self.derivative_tensor_testset[2][0]
            elif(string=="Constraint 2y"):
                self.field_to_show_testset = self.derivative_tensor_testset[0][1] + self.derivative_tensor_testset[1][1] + self.derivative_tensor_testset[2][1]
            elif(string=="Constraint sq1.1x"):
                self.field_to_show_testset = self.derivative_tensor_testset[0][1] + self.derivative_tensor_testset[1][1] + self.derivative_tensor_testset[2][1]
            elif(string=="u_x"):
                self.field_to_show_testset = self.displ_x_testset#da togliere
            elif(string=="u_y"):
                self.field_to_show_testset = self.displ_y_testset#da togliere
            elif(string=="e_00"):
                self.field_to_show_testset = self.strain_tensor_testset[0][0]
            elif(string=="e_01"):
                self.field_to_show_testset = self.strain_tensor_testset[0][1]
            elif(string=="e_10"):
                self.field_to_show_testset = self.strain_tensor_testset[1][0]
            elif(string=="e_11"):
                self.field_to_show_testset = self.strain_tensor_testset[1][1]
            elif(string=="w_01"):
                self.field_to_show_testset = self.torsion_tensor_testset[0][1]
            elif(string=="w_10"):
                self.field_to_show_testset = self.torsion_tensor_testset[1][0]
            if(string in ["e_00","e_10","e_01","e_11","w_01","w_10"]):
                self.graph_testset.set_clim(vmin=-5,vmax=5)
            else:
                self.graph_testset.set_clim(vmin=-1,vmax=1)

        if(self.show_coarse):
            self.graph_testset.set_array(PFC.convolute_PSEUDO(self.field_to_show_testset,self.kernel))
        else:
            self.graph_testset.set_array(self.field_to_show_testset)

        if(self.show_stress and self.show_coarse):
            if(self.stress_choice.get() in ["01","10"]):
                self.graph_testset.set_clim(vmin=-0.1,vmax=0.1)
            else:
                self.graph_testset.set_clim(vmin=-1,vmax=1)

    def update(self,_):
        if(not(self.running) or self.frame == len(self.ani_content)):
            return

        self.t+=self.repeat*self.dt
        self.psi_obj.set_profile(self.ani_content[self.frame])
        self.psi = self.psi_obj.psi
        self.psi_obj_testset.set_profile(self.testset_content[self.frame])
        self.psi_testset = self.psi_obj_testset.psi

        self.energy = self.psi_obj.energy_density(self.q2)
        self.energies.append(np.mean(self.energy))
        self.energy_testset = self.psi_obj_testset.energy_density(self.q2)
        self.energies_testset.append(np.mean(self.energy_testset))

        if(len(self.energies)>1 and not(self.rewinding)):
            self.energies_der.append(abs(self.energies[-1]-self.energies[-2])/self.dt)
            self.energies_der_testset.append(abs(self.energies_testset[-1]-self.energies_testset[-2])/self.dt)

        self.max.append(np.max(self.psi))
        self.min.append(np.min(self.psi))
        self.max_testset.append(np.max(self.psi_testset))
        self.min_testset.append(np.min(self.psi_testset))
        tensor_NN = torch.tensor(self.graph.get_array())
        tensor_real = torch.tensor(self.graph_testset.get_array())
        self.MSE_data.append(self.MSE(tensor_NN,tensor_real).numpy())
        self.MAE_data.append(self.MAE(tensor_NN,tensor_real).numpy())
        #print(self.MSE_data[-1])
        self.time.append(self.t)

        if(self.show_stress):
            string = self.stress_choice.get()
            if(string=="00"):
                self.stress = self.psi_obj.micro_elasticity(0,0,self.qx,self.qy,self.q2)
                self.stress_testset = self.psi_obj_testset.micro_elasticity(0,0,self.qx,self.qy,self.q2)
            elif(string=="01"):
                self.stress = self.psi_obj.micro_elasticity(0,1,self.qx,self.qy,self.q2)
                self.stress_testset = self.psi_obj_testset.micro_elasticity(0,1,self.qx,self.qy,self.q2)
            elif(string=="10"):
                self.stress = self.psi_obj.micro_elasticity(1,0,self.qx,self.qy,self.q2)
                self.stress_testset = self.psi_obj_testset.micro_elasticity(1,0,self.qx,self.qy,self.q2)
            elif(string=="11"):
                self.stress = self.psi_obj.micro_elasticity(1,1,self.qx,self.qy,self.q2)
                self.stress_testset = self.psi_obj_testset.micro_elasticity(1,1,self.qx,self.qy,self.q2)
        elif(self.show_amplitude_test):
            #Quando avrò le info sui seed anche per le simulazioni posso rimettere questa linea, nel frattempo metto l'angolo a 0
            # self.amplitude = self.psi_obj.get_amplitudes(self.x, self.y, self.width, self.amplitude_kernel, self.angles[int(self.angle_choice.get())])
            self.amplitude = self.psi_obj.get_amplitudes(self.x, self.y, self.steps, self.amplitude_kernel, 0)
            self.derivative_tensor = PFC.get_phase_derivatives(self.amplitude,[self.qx,self.qy])
            self.strain_tensor = self.psi_obj.get_strain(self.derivative_tensor)
            self.torsion_tensor = self.psi_obj.get_torsion(self.derivative_tensor)
            # self.amplitude_testset = self.psi_obj_testset.get_amplitudes(self.x, self.y, self.width, self.amplitude_kernel, self.angles[int(self.angle_choice.get())])
            self.amplitude_testset = self.psi_obj_testset.get_amplitudes(self.x, self.y, self.steps, self.amplitude_kernel, 0)
            self.derivative_tensor_testset = PFC.get_phase_derivatives(self.amplitude_testset,[self.qx,self.qy])
            self.strain_tensor_testset = self.psi_obj_testset.get_strain(self.derivative_tensor_testset)
            self.torsion_tensor_testset = self.psi_obj_testset.get_torsion(self.derivative_tensor_testset)

        self.show_data()
        self.show_data_testset()
        comp_array = self.graph.get_array()-self.graph_testset.get_array()
        self.graph_compare.set_array(comp_array)
        vmin, vmax = self.graph.get_clim()
        self.graph_compare.set_clim(vmin=vmin,vmax=vmax)
        self.frame += 1
        if(self.frame == len(self.ani_content)):
            self.running = False
            self.rewind_button.pack()
            self.resume_button.pack_forget()

        self.ax.set_title("frame {}".format(self.frame))

        if(self.rewinding):
            # print(len(self.energies_der))
            if(self.frame==len(self.energies_der)):
                self.running = False
                self.rewind_button.pack()
                self.resume_button.pack_forget()
            else:
                der_max = np.max(self.energies_der)
                # print(self.energies_der[self.frame]/der_max)
                if(self.energies_der[self.frame]/der_max>G_th):
                    # print("phase 1")
                    if(self.phase == 2):
                        self.phase = 1
                        self.ax_plot.axvline(x = self.t,color="red",linestyle = ':',linewidth=1)
                else:
                    # print("phase 2")
                    if(self.phase == 1):
                        print("test")
                        self.phase = 2
                        self.ax_plot.axvline(x = self.t,color="green",linestyle = ':',linewidth=1)

        return self.graph,self.graph_testset,self.graph_compare,self.plot,self.plot_testset
'''

class common_menu():
    def __init__(self,root_window):
        self.window = root_window
        self.subwindows = []
        self.width_var = tk.IntVar()
        self.width_var.set(175)
        self.steps_var = tk.IntVar()
        self.steps_var.set(176)
        self.dt_var = tk.DoubleVar()
        self.dt_var.set(0.05)
        self.base_state_var = tk.DoubleVar()
        self.base_state_var.set(-0.3)
        self.eps_var = tk.DoubleVar()
        self.eps_var.set(0.6)
        self.mob_var = tk.DoubleVar()
        self.mob_var.set(1)
        self.repeat_var = tk.IntVar()
        self.repeat_var.set(10)
        self.symm_var = tk.StringVar()
        self.symm_var.set("hex")
        self.correct_var = tk.IntVar()
        self.correct_var.set(0)
        self.window.grid_columnconfigure((0,1),weight=1)

        tk.Label(self.window,text="width").grid(row=0,column=0)
        tk.Entry(self.window,width=20,textvariable=self.width_var).grid(row=0,column=1)
        tk.Label(self.window,text="steps").grid(row=1,column=0)
        tk.Entry(self.window,width=20,textvariable=self.steps_var).grid(row=1,column=1)
        tk.Label(self.window,text="dt").grid(row=2,column=0)
        tk.Entry(self.window,width=20,textvariable=self.dt_var).grid(row=2,column=1)
        tk.Label(self.window,text="base state").grid(row=3,column=0)
        tk.Entry(self.window,width=20,textvariable=self.base_state_var).grid(row=3,column=1)
        tk.Label(self.window,text="epsilon").grid(row=4,column=0)
        tk.Entry(self.window,width=20,textvariable=self.eps_var).grid(row=4,column=1)
        tk.Label(self.window,text="mobility").grid(row=5,column=0)
        tk.Entry(self.window,width=20,textvariable=self.mob_var).grid(row=5,column=1)
        tk.Label(self.window,text="repeat integration").grid(row=6,column=0)
        tk.Entry(self.window,width=20,textvariable=self.repeat_var).grid(row=6,column=1)
        tk.Label(self.window,text="symmetry").grid(row=7,column=0)
        tk.Entry(self.window,width=20,textvariable=self.symm_var).grid(row=7,column=1)
        tk.Label(self.window,text="correct box").grid(row=8,column=0)
        tk.Entry(self.window,width=20,textvariable=self.correct_var).grid(row=8,column=1)
'''
class display_menu(common_menu):
    def __init__(self,root_window, path, path_testset):
        super().__init__(root_window)
        self.window = root_window
        self.path = path
        self.path_testset = path_testset
        self.evo_choice = tk.StringVar(value="evo_0")
        contents = os.listdir(self.path)
        dirs = [d for d in contents if os.path.isdir(os.path.join(self.path,d))]

        # print("Directory contents:", dirs)

        self.evo_menu = tk.OptionMenu(self.window,self.evo_choice,*dirs)
        self.evo_menu.grid()
        controls = tk.Frame(self.window) #Crea un box per contenere i vari controlli
        controls.grid()

        tk.Button(controls,
                  command=self.start,
                  text="start").grid()

        self.window.protocol("WM_DELETE_WINDOW",self.on_closing)

    def on_closing(self):
        for subwindow in self.subwindows:
            subwindow.destroy()
        self.window.destroy()

    def start(self):
        contents = []
        for f in os.listdir(self.path + "/" + self.evo_choice.get()):
            if(f.startswith("frame")):
                contents.append(f)
        contents_testset = []
        for f in os.listdir(self.path_testset + "/" + self.evo_choice.get()):
            if(f.startswith("frame")):
                contents_testset.append(f)

        contents = sorted(contents, key=lambda x: int(x[6:-4]))
        contents_testset = sorted(contents_testset, key=lambda x: int(x[6:-4]))
        # print(contents)
        #print(contents)
        frames = []
        for frame_path in contents:
            #print(frame_path)
            frames.append(np.load(self.path + "/" + self.evo_choice.get() + "/" + frame_path))
        frames_testset = []
        for frame_path in contents_testset:
            #print(frame_path)
            frames_testset.append(np.load(self.path_testset + "/" + self.evo_choice.get() + "/" + frame_path))

        self.subwindow = tk.Toplevel(self.window)
        self.subwindows.append(self.subwindow)
        display_animation(self.subwindow,self.width_var.get(),self.steps_var.get(),self.dt_var.get(),self.base_state_var.get(),self.eps_var.get(),self.mob_var.get(),self.repeat_var.get(),self.symm_var.get(),self.correct_var.get(),frames,frames_testset)
        #self.window.destroy()
'''

class live_menu(common_menu):
    def __init__(self,root_window):
        super().__init__(root_window)
        
        self.mode_var = tk.StringVar()
        self.mode_var.set("pseudo")
        self.modulation_size = tk.DoubleVar()
        self.modulation_size.set(3)
        '''
        #Alternative mode to be used together with CRANE (https://github.com/dlanzo/CRANE)
        self.model_var = tk.StringVar()
        self.model_var.set("HPC128_bigger")
        '''        
        tk.Label(self.window,text="modulation size").grid(row=9,column=0)
        tk.Entry(self.window,width=20,textvariable=self.modulation_size).grid(row=9,column=1)        
        tk.Label(self.window,text="mode").grid(row=10,column=0)
        tk.Entry(self.window,width=20,textvariable=self.mode_var).grid(row=10,column=1)
        '''
        #Alternative mode to be used together with CRANE (https://github.com/dlanzo/CRANE)
        tk.Label(self.window,text="model name").grid(row=11,column=0)
        tk.Entry(self.window,width=20,textvariable=self.model_var).grid(row=11,column=1)
        '''
        tk.Button(self.window,command=self.start,text="run").grid()

        self.window.protocol("WM_DELETE_WINDOW",self.on_closing)

    def on_closing(self):
        for subwindow in self.subwindows:
            subwindow.destroy()
        self.window.destroy()

    def start(self):
        self.popup = tk.Toplevel(self.window)
        self.subwindows.append(self.popup)
        model = None
        #Alternative mode to be used together with CRANE (https://github.com/dlanzo/CRANE)
        '''
        if(self.mode_var.get()!="pseudo"):
            from src.classes import ConvGRU
            from test_tools.ML_tools import compare_losses
            path = "train_logs/" + self.model_var.get()

            #SCRIPT FOR PERFORMING TESTS ON THE OUTPUT MODELS OF CRANE: this script "test_script_evo.py", must be inside the CRANE folder. proivded a given file it outputs at the end the mean loss over the whole test-set
            #Choose the model class used for evolution prediction
            model_class = ConvGRU
            #Get the optimal model
            model = compare_losses(path,model_class,"results_train_valid.txt","cpu")
            model.make_div_filters(torch.zeros(1,device="cpu"))
            model.eval()#IMPORTANT: The model must be set to evaluation mode
        '''
        live_animation(self.popup,self.width_var.get(),self.steps_var.get(),self.dt_var.get(),self.base_state_var.get(),self.eps_var.get(),self.mob_var.get(),self.repeat_var.get(),self.symm_var.get(),self.correct_var.get(),2*np.pi,self.mode_var.get(),self.modulation_size.get(),model=model)
        #self.window.destroy()
