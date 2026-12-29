import numpy as np

#%%read data
#return ROI'd sipm data vs. (smoothed) monitor and temperature estimate
from read_data import read_and_ROI
[mon,sipm,T_est]=read_and_ROI(80)

#%% read plasma and trap properties
#things that belong in input file, eventually
Ne=15.0e6 #number of electrons
fE=1.0e5 #plasma rotation frequency
rp=0.00165 #plasma radius (guess)
Bfield=1.6 #magnetic field
initial_voltages=np.array([0,-20,-10,-50,0])
electrode_borders=[0.025,0.050,0.100,0.125]
Llim=0.035
Rlim=0.100
nz=40
nr=20
rfact=3.0
q_e=1.60217662e-19
kb=1.38064852e-23
T_e=T_est*q_e/kb #convert from eV to kelvin, for solver

#%% generate coeffs and equilibrium solution
from solver_funcs import build_voltage_maps,solve
maps=build_voltage_maps(mur2=rp,
                   electrode_borders=electrode_borders,
                   left=Llim,right=Rlim,zpoints=nz,rpoints=nr,rfact=rfact)
sol1=solve(NVal=Ne,T_e=T_e,fE=fE,B=Bfield,
           excitations=initial_voltages,
           ngrid=np.zeros((nr,nz)),
           overhead=maps,plotting=True)

#%% test if solution is faster starting from old ngrid
oldngrid=sol1[0]
sol2=solve(NVal=Ne,T_e=T_e,fE=fE,B=Bfield,
           excitations=initial_voltages,
           ngrid=oldngrid,
           overhead=maps,plotting=True)