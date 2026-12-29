#%%read data, estimate T, clip
filenum=80
from read_data import read_and_ROI
[mon,sipm,T_est]=read_and_ROI(filenum)

#%% read plasma and trap properties
#things that belong in input file, eventually
import numpy as np
Ne=3.0e5 #number of electrons
fE=0.3e5 #plasma rotation frequency
rp=0.0008 #plasma radius (guess)
Bfield=2.0 #magnetic field
initial_voltages=np.array([0.0,-63.0,-50.0,-130.0,0.0]) #dec. 13 Tdiag fewe_v4 pots
electrode_borders=[0.025,0.050,0.100,0.125]
Llim=0.048
Rlim=0.085
nz=40
nr=20
rfact=3.0
q_e=1.60217662e-19
kb=1.38064852e-23
T_e=T_est*q_e/kb #convert from eV to kelvin, for solver

#%% generate coeffs and equilibrium solution
from solver_funcs import build_voltage_maps,solve
nowvolts=initial_voltages
rampelectrode=1
nowvolts[rampelectrode]=mon[0]
maps=build_voltage_maps(mur2=rp,
                   electrode_borders=electrode_borders,
                   left=Llim,right=Rlim,zpoints=nz,rpoints=nr,rfact=rfact)
sol1=solve(NVal=Ne,T_e=T_e,fE=fE,B=Bfield,
           excitations=nowvolts,
           ngrid=np.zeros((nr,nz)),
           overhead=maps,plotting=True)

#%% test if solution is faster starting from old ngrid
oldngrid=sol1[0]
sol2=solve(NVal=Ne,T_e=T_e,fE=fE,B=Bfield,
           excitations=nowvolts,
           ngrid=oldngrid,
           overhead=maps,plotting=True)