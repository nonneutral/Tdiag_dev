#%%read data, estimate T, clip
from read_data import read_and_ROI
[mon,sipm,T_est]=read_and_ROI(filenum=80,delay=50e-6)

#%% read plasma and trap properties
#things that belong in input file, eventually
import numpy as np
Ne=3.0e5 #number of electrons
fE=0.25e5 #plasma rotation frequency
rp=0.0008 #plasma radius (guess)
Bfield=2.0 #magnetic field
initial_voltages=np.array([0.0,-63.0,-50.0,-130.0,0.0]) #dec. 13 Tdiag fewe_v4 pots
electrode_borders=[0.025,0.050,0.100,0.125]
Llim=0.048
Rlim=0.085
nz=50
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
sol=solve(NVal=Ne,T_e=T_e,fE=fE,B=Bfield,
           excitations=nowvolts,
           ngrid=np.zeros((nr,nz)),
           shellsums=np.zeros(nr),lastshellsums=np.zeros(nr),locknr=False,
           overhead=maps,plotting=True)

#%%generate escape curve for one T
sampsize=np.floor(len(mon)/100) #downsample mon into 100 pieces
lastdrop=np.repeat(100*T_e,nr) #effectively infinite
startsums=sol[6] #N(r) at t=0
for t in range(0,100): #t goes forward like time
    oldngrid    =sol[0] #n(r,z)
    pots        =sol[3] #φ(r,z), aka 'voltageGuess'
    shellsums   =sol[6] #N(r), should sum to N
    nowvolts[rampelectrode]=mon[int(sampsize*t)]
    sol=solve(NVal=Ne,T_e=T_e,fE=fE,B=Bfield,
                excitations=nowvolts,
                ngrid=oldngrid,
                shellsums=shellsums,startsums=startsums,locknr=True,
                overhead=maps,plotting=True)









