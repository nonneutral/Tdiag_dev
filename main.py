import numpy as np

#%%read data
#return ROI'd sipm data vs. (smoothed) monitor and temperature estimate
from read_data import read_and_ROI
[mon,sipm,T_est]=read_and_ROI(80)

#%% read plasma and trap properties
#things that belong in input file, eventually
Ne=8.0e6 #number of electrons
fE=1.0e5 #plasma rotation frequency
rp=0.00165 #plasma radius (guess)
Bfield=1.6 #magnetic field
initial_voltages=np.array([0,-50,-10,-50,0])
electrode_borders=[0.025,0.050,0.100,0.125]
Llim=0.035
Rlim=0.100
nz=40
nr=20
rfact=3.0

#%% generate coeffs and equilibrium solution
#so far just run solver
#next iterations will be faster if i find the overhead
#i thought it was in function defs. now not sure
from solver_funcs import getFiniteSolution,finiteChargeCylinder,find_solution
sol1=find_solution(NVal=Ne,T_e=T_est,fE=fE,mur2=rp,B=Bfield,
                   electrodeConfig=(initial_voltages,electrode_borders),
                   left=Llim,right=Rlim,zpoints=nz,rpoints=nr,rfact=rfact,plotting=False)

#%% check that import worked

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