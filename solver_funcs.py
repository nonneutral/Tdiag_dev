# Solver for plasma of known number of electrons (NVal), temperature (T_e), and rotation frequency (fE)
# separated the (generalizable) overhead from the plasma- and excitation-specific calculations

import numpy as np
import matplotlib.pyplot as plt
from scipy import special
from pylab import rcParams

rcParams['figure.figsize'] = 10, 6

rw=.017 #radius of inner wall of cylindrical electrodes, in meters
q_e=1.60217662e-19
m_e=9.1093837e-31
kb=1.38064852e-23
e0=8.854187817e-12#farads per meter
Mmax=1
Nmax=20000
zeros=[special.jn_zeros(m,Nmax) for m in range(Mmax)]


def getFiniteSolution(cnms,length,inf,preclimit=1e-13,N=Nmax,M=Mmax):
    def solution(z,r):        
        pre=-np.sign(z-length/2)/2-np.sign(-length/2-z)/2
        c1=np.sign(-length/2-z)
        c2=np.sign(z-length/2)
        c4=c2
        c3=c1           
        total=pre*inf(r)
        if cnms[0][0]==0:
            return total
                
        for m in range(M):
            for n in range(N):
                if m==0:
                    new=( 
                        special.j0(zeros[m][n]*r/rw)*cnms[m][n]
                        *(.5*(c1*np.exp(c3*zeros[m][n]*(length/2+z)/rw)+c2*np.exp(c4*zeros[m][n]*(length/2-z)/rw)))
                        )
                else:
                    new=( 
                        special.jn(m,zeros[m][n]*r/rw)*cnms[m][n]
                        *(pre+.5*(c1*np.exp(c3*zeros[m][n]*(length/2+z)/rw)+c2*np.exp(c4*zeros[m][n]*(length/2-z)/rw)))
                        )
                total+=new
                if np.all(abs(new)/(abs(new)+abs(total))<preclimit):
                    return total
        return total
    return solution


def finiteChargeCylinder(cpl,rp,rw,length):
    coeffs=(
        (cpl/(np.pi*e0*(rw*special.j1(zeros[0]))**2))
        *(
        ((np.log(rp/rw)-.5)*(rp*rw*special.j1(zeros[0]*rp/rw)/zeros[0]))
        +((rw*rw*2*special.jn(2,zeros[0]*rp/rw)-rp*rw*zeros[0]*special.jn(3,zeros[0]*rp/rw))/(2*zeros[0]*zeros[0]))
        +(rw*(-rp*zeros[0]*special.j1(zeros[0]*rp/rw)*np.log(rp/rw)-rw*special.j0(zeros[0]*rp/rw))/(zeros[0]*zeros[0]))
        )
        )
    def inf(r):
        r_l_rp=(np.sign(rp-r)+1)/2
        return ( 
            r_l_rp       *(cpl/(2*np.pi*e0)) *(np.log(rp/rw)+(r*r-rp*rp) /(2*rp*rp))
            + (1-r_l_rp) *(cpl/(2*np.pi*e0)) *(np.log(np.maximum(r,rp)   /rw))
            )
    return getFiniteSolution([coeffs],length,inf)


def build_voltage_maps(mur2,electrode_borders,left,right,zpoints,rpoints,rfact):    
    nr=rpoints
    nz=zpoints
    ri=np.array([[max(0,rind-.5) for zind in range(nz)] for rind in range(nr)])
    ro=np.array([[max(0,rind+.5) for zind in range(nz)] for rind in range(nr)])
    mursq=(1./3.)*(ro*ro*ro-ri*ri*ri)/(ro-ri)
    leftbound=left
    rightbound=right
    rbound=mur2*rfact
    position_map_r=np.zeros((nr,nz))
    position_map_z=np.zeros((nr,nz))
    for rind in range(nr):
        for zind in range(nz):
            position_map_z[rind,zind]=leftbound+(rightbound-leftbound)*(zind+.5)/(nz)
            position_map_r[rind,zind]=rbound*rind/nr  

    inner_outer_pair_lambdas = [(lambda x,y:0,
                                 finiteChargeCylinder(np.pi*(rbound*(.5)/nr)**2,rbound*.5/nr,rw,(rightbound-leftbound)/nz))
                                ]+[
                                    (finiteChargeCylinder(np.pi*(rbound*(rind-.5)/nr)**2,rbound*(rind-.5)/nr,rw,(rightbound-leftbound)/nz),
                                     finiteChargeCylinder(np.pi*(rbound*(rind+.5)/nr)**2,rbound*(rind+.5)/nr,rw,(rightbound-leftbound)/nz)) 
                                    for rind in range(1,nr)]
    radial_finite_charge_cylinders = lambda r,z,rind: inner_outer_pair_lambdas[rind][1](r,z)-inner_outer_pair_lambdas[rind][0](r,z)
    
    voltage_maps=[]
    backward_voltage_maps=[]
    for rind in range(nr):
        voltage_maps.append(radial_finite_charge_cylinders(position_map_z-np.min(position_map_z),position_map_r,rind))
        backward_voltage_maps.append(np.flip(voltage_maps[-1],1))

    def get1VElectrodeSolution(left,right):
        cs=2/(zeros[0]*special.j1(zeros[0]))
        symmetricsolution=getFiniteSolution([cs],right-left,lambda r:1)
        return lambda r,z: symmetricsolution(z-(left+right)/2,r)

    electrodes1V=[get1VElectrodeSolution(electrode_borders[i-1],electrode_borders[i])(position_map_r,position_map_z)
                for i in range(1,len(electrode_borders))] 
    return( 
        voltage_maps,backward_voltage_maps,
        electrodes1V,
        mursq,nr,nz,rbound,rightbound,leftbound,
        position_map_r,position_map_z)
   
    
def solve(NVal,T_e,fE,B,excitations,ngrid,shellsums,startsums,locknr,overhead,plotting,printresult):
    (
     voltage_maps,backward_voltage_maps,
     electrodes1V,
     mursq,nr,nz,rbound,rightbound,leftbound,
     position_map_r,position_map_z
    )    =overhead 
    omega_c=q_e*B/m_e
    omega_r=fE*2*np.pi 
    tiny=1e-9
    
    def omega(r): #reduce the rotation locally by the fraction of charge remaining in each cylinder
        if locknr:
            return (shellsums[r]/(startsums[r]+tiny))*omega_r
        else:
            return omega_r
    
    free_space_solution=np.zeros((nr,nz))
    electrodes=[excitations[i]*electrodes1V[i-1]
                  for i in range(1,len(excitations)-1)] 
    for electrode in electrodes:
        free_space_solution+=electrode

    def get_voltage_from_charge_distr(charges,cutoff=1e-20):
        total=np.zeros((nr,nz))
        for rind in range(nr):
            for zind in range(nz):
                if abs(charges[rind,zind])>cutoff:
                    if zind!=0:
                        total[:,zind:]+=voltage_maps[rind][:,:-zind]*charges[rind,zind]
                    else:
                        total+=voltage_maps[rind]*charges[rind,zind]
                        continue
                    total[:,:zind]+=backward_voltage_maps[rind][:,-zind-1:-1]*charges[rind,zind]  
        return total
    
    phieff=np.array([[.5*m_e*omega(rind)*(omega_c-omega(rind))*(rbound*rind/nr)**2 
                       for zind in range(nz)] for rind in range(nr)]) 
    volume_elements=np.array([[np.pi*((rbound*(rind+.5)/nr)**2-(rbound*max(0,rind-.5)/nr)**2)
                               *(rightbound-leftbound)/nz 
                                for zind in range(nz)] for rind in range(nr)])

    def zmask(pot,freepot): #mask off z outside the main confinement region
        mask=np.copy(pot)*0
        for r in range(0,pot.shape[0]-1):
            idxmax=np.argmin(np.diff(np.sign(np.diff(freepot[0,:])))) 
                #use trap pot max to estimate plasma center
                #np.diff etc. to get true two-sided maximum, not an extreme value at the edge
            idxleft=np.argmin(pot[r][0:idxmax])+1
            idxright=np.argmin(pot[r][idxmax:(pot.shape[1])])+idxmax-1
            mask[r]=[0 for i in range(0,idxleft)]+[1 for i in range(idxleft,idxright)]+[0 for i in range(idxright,pot.shape[1])]
        mask=mask.astype(bool)
        return mask
            
    # ngrid=np.zeros((nr,nz))
    n0=2*m_e*e0*omega_r*(omega_c-omega_r)/(q_e*q_e)
    debye_length=np.sqrt((e0*kb*T_e)/(q_e*q_e*n0))
    a=rbound
    b=(rightbound-leftbound)
    lambdac=-1/(((np.pi/(2*b))**2+(zeros[0][0]/a)**2)*debye_length*debye_length)
    #print('what is lambda c',lambdac)
    epsapprox=1/(2-lambdac)
    epsilon=epsapprox
    magic=60
    
    for i in range(np.int64(1e6)):
        voltageGuess=np.copy(free_space_solution)
        voltageGuess+=get_voltage_from_charge_distr(q_e*ngrid)
        exponential=-(voltageGuess*(-q_e)+phieff)/(kb*T_e)
        mx=np.max(exponential)
        nnew=np.zeros((nr,nz))
        mask=zmask(voltageGuess,free_space_solution) & (exponential>mx-magic)
        nnew[mask]=np.exp(exponential-mx)[mask]        
        if locknr:  #N(r) doesn't change, only n(r,z)
            total=np.sum(nnew*volume_elements)
            nnew*=NVal/total
            ztotals=np.sum(nnew*volume_elements,1)+tiny #1D array of length nr
            nnew*=(shellsums/ztotals)[:,np.newaxis]
        else:
            total=np.sum(nnew*volume_elements)
            nnew*=NVal/total
        ngrid=ngrid*(1-epsilon)+epsilon*nnew
        err=np.sum(np.abs((ngrid-nnew)*volume_elements))

        if  i%100==0:
            if plotting:
                # print(f'iteration = {i:0.1e}',
                #       f'\t original N = {np.sum(startsums)}'
                #       f'\t update N = {np.sum(nnew*volume_elements)}'
                #       )
                #       f'\t fraction of gridpoints with charge = {np.sum(ngrid!=0)/np.sum(ngrid>=-1):0.2f}',
                #       f'\t misplaced electrons = {err:0.1e}'
                #       )
                plt.title("on-axis potential")
                plt.plot(position_map_z[0,:],free_space_solution[0,:],label="solver electrode potential")
                plt.plot(position_map_z[0,:],voltageGuess[0,:],label="charge-corrected potential")
                plt.ylabel("potential (V)")
                plt.xlabel("position (m)")
                plt.legend()
                plt.show()
            #if err<np.sum(NVal):
                #epsilon=epsapprox*np.sum(ngrid>=np.max(ngrid)/2)/np.sum(ngrid>=-1)
        if err<NVal/50:
            if plotting:
                plt.title("on-axis potential")
                plt.plot(position_map_z[0,:],free_space_solution[0,:],label="solver electrode potential")
                plt.plot(position_map_z[0,:],voltageGuess[0,:],label="charge-corrected potential")
                plt.ylabel("potential (V)")
                plt.xlabel("position (m)")
                plt.legend()
                plt.show()
            break

    NS=ngrid*volume_elements
    shellsums=np.sum(NS,axis=1)
    rmean=np.sqrt(np.sum(mursq*NS)/(np.sum(NS)))*rbound/nr
    phi=np.max(free_space_solution[0,:])-np.max(voltageGuess[0,:])
    if(printresult):
        print('N, T, φ, ρ, r_0, λ_D')
        print(f'{NVal:0.3e}\t{T_e:0.3e}\t{phi:0.3e}\t{n0:0.3e}\t{rmean:0.3e}\t{debye_length:0.3e}')

    if plotting:  
        plt.figure(figsize=(6,4))
        plt.imshow(ngrid,cmap='gnuplot')
        plt.title("density")
        plt.colorbar()
        plt.show()

        plt.figure(figsize=(6,4))
        plt.imshow(voltageGuess,cmap='gnuplot')
        plt.title("potential")
        plt.colorbar()
        plt.show()

    return ngrid,position_map_z,position_map_r,voltageGuess,free_space_solution,rmean,shellsums