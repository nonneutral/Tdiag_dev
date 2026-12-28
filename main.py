#%%read data
#return ROI'd sipm data vs. (smoothed) monitor and temperature estimate
from read_data import read_and_ROI
[mon,sipm,T_est]=read_and_ROI(80)

#%% read plasma and trap properties
Ne

initial_voltages=np.array([0,-50,-10,-50,0])
electrode_borders=[0.025,0.050,0.100,0.125]
Llim=0.035
Rlim=0.100
current_voltages=np.array(initial_voltages) + (final_voltages-initial_voltages)*rampfrac
sol1=find_solution(NVal=8.0e6,T_e=1960,fE=1.0e5,mur2=0.00165,B=1.6,
                   electrodeConfig=(current_voltages,electrode_borders),
                   left=Llim,right=Rlim,zpoints=40,rpoints=20,rfact=3.0,plotting=True)

#%% generate coeffs and equilibrium solution
from base_solver import getFiniteSolution

#%%
initial_voltages=np.array([0,-50,-10,-50,0])
final_voltages=np.array([0,-15,-10,-50,0])
electrode_borders=[0.025,0.050,0.100,0.125]
Llim=0.035
Rlim=0.100
rampfrac=0.9
current_voltages=np.array(initial_voltages) + (final_voltages-initial_voltages)*rampfrac
sol1=find_solution(NVal=8.0e6,T_e=1960,fE=1.0e5,mur2=0.00165,B=1.6,
                   electrodeConfig=(current_voltages,electrode_borders),
                   left=Llim,right=Rlim,zpoints=40,rpoints=20,rfact=3.0,plotting=True)