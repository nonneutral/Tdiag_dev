#%%read data, estimate T, clip
from read_data import read_and_ROI
[mon,sipm,T_est,yoff]=read_and_ROI(filenum=80,delay=200e-6,plotting=False)

#%% read plasma and trap properties
#things that belong in input file, eventually
import numpy as np
Ne=2.0e5 #number of electrons
fE=0.20e5 #plasma rotation frequency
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

#%% generate coeffs
from solver_funcs import build_voltage_maps,solve
nowvolts=initial_voltages
rampelectrode=1
nowvolts[rampelectrode]=mon[0]
maps=build_voltage_maps(mur2=rp,
                   electrode_borders=electrode_borders,
                   left=Llim,right=Rlim,zpoints=nz,rpoints=nr,rfact=rfact)
#%% equilibrium solution
sol=solve(NVal=Ne,T_e=T_e,fE=fE,B=Bfield,
           excitations=nowvolts,
           ngrid=np.zeros((nr,nz)),
           shellsums=np.zeros(nr),startsums=np.zeros(nr),locknr=False,
           overhead=maps,plotting=False,printresult=False)

#%%generate escape curve for one T

nt=100
T_guess=0.024
sampsize=np.floor(len(mon)/nt) #downsample mon into 100 pieces
monsub=mon[np.int64(sampsize*range(0,nt))]
lastdrop=np.repeat(20*T_e,nr) #20-10=10 nepers before the signal crossed threshold (ROI starts xfac=10*T before)
startsums=sol[6] #N(r) at t=0
shellsums=np.copy(startsums)
Ustep=T_guess/3
loste=np.zeros(nt)
for t in range(0,nt): #t goes forward like time
    oldngrid    =sol[0] #n(r,z)
    pot         =sol[3] #φ(r,z), aka 'voltageGuess'
    freepot     =sol[4] #φ(r,z), aka 'free_space_solution'
    if t>0:
        for r in range(0,nr):
            idxmax=np.argmin(np.diff(np.sign(np.diff(freepot[0,:])))) 
                #use trap pot max to estimate plasma center
                #np.diff etc. to get true two-sided maximum, not an extreme value at the edge
            midmax=np.max(pot[r])
            leftmin=np.min(pot[r][0:idxmax])
            rightmin=np.min(pot[r][idxmax:(pot.shape[1])])
            drop=midmax-np.max([leftmin,rightmin])
            Uvals1=np.arange(drop,lastdrop[r],Ustep)
            Uvals2=np.arange(0,lastdrop[r],Ustep)
            int1=np.sum([np.exp(-Uvals1/T_guess)])
            int2=np.sum([np.exp(-Uvals2/T_guess)])
            lastdrop[r]=drop
            loste[t]+=np.sum(shellsums[r]*int1/int2) #number of e- for Tdiag
            shellsums[r]*=(1-int1/int2) #shellsums reduced by escaping e-
        print(loste[t])
    if(bool(np.sum(loste)/Ne>0.2)):
        break
    nowvolts[rampelectrode]=monsub[t] #ramp the potential
    sol=solve(NVal=Ne,T_e=T_guess*q_e/kb,fE=fE,B=Bfield,   #solve in new potential with reduced shellsums
                excitations=nowvolts,
                ngrid=oldngrid,
                shellsums=shellsums,startsums=startsums,locknr=True,
                overhead=maps,plotting=False,printresult=False)
#%%
import matplotlib.pyplot as plt
sipm[sipm<=0]=np.min(sipm[sipm>0]) #replace values for log()
loste[loste<=0]=np.min(loste[loste>0]) #remove negative values
plt.plot(mon,np.log10(sipm*10),label='data')
plt.plot(monsub,np.log10(loste+yoff*10),label="calculation")
plt.ylabel("log10(lost e-)")
plt.xlabel("u8 excitation (V)")
plt.legend()
plt.show()

idxlow=20
idxhigh=60
Treconstruct=(monsub[idxlow]-monsub[idxhigh]) / np.log(loste[idxlow]/loste[idxhigh])
print(f'guess={T_guess:0.3f} eV')
print(f'reconstruct={Treconstruct:0.3f} eV')

np.pow((181430.0/196402.0),10)





