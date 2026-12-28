#the comment '#error ...' tags lines where the code could break

#%% import data file
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
datapath='../Tdiag_data/Dec13'
files=os.listdir(datapath)
filename=datapath+'/'+files[210]
newdata=pd.read_csv(filename, header=None, sep=",").values
sipm=-1*newdata[:,0]
monoff=0
mongain=15
mon=monoff+mongain*newdata[:,1]
#show data
plt.plot(mon,sipm,label="raw data")
plt.ylabel("-SiPM (V)")
plt.xlabel("u8 excitation (V)")
plt.show()

#%% find noise floor
#break data into subsets
#keep shrinking the subset size until the 2 smallest stdevs are w/in 10%
nsubs=3 #start at 3 to avoid the case where the peak is cut in half
for i in range(10): #error if too few data points
    subsize=int(len(sipm)/nsubs)
    tup=[]
    for i in range(nsubs):
        nowsipm=sipm[i*subsize:(i+1)*subsize]
        off=np.mean(nowsipm)
        sd=np.std(nowsipm-off)
        tup.append([sd,off])
    tup.sort()
    if tup[1][0]<tup[0][0]*1.1:
        break
    nsubs*=2
stdev=np.mean([tup[0][0],tup[1][0]])
yoff=np.mean([tup[0][1],tup[1][1]])

#%% estimate T and clip the data
#rough estimate of conversion factor alpha = on-axis potential / excitation
L_trode=0.025
r_trode=0.017
alpha=1-np.exp(-L_trode/r_trode)
#find start of signal +/- 1 stdev
stdfac=20
idx1s=np.where( (sipm>yoff+(stdfac-1)*stdev) & (sipm<yoff+(stdfac+1)*stdev) )
mon1=np.median(mon[idx1s])
#go up by 1 neper +/- 1 stdev
idx2s=np.where( (sipm>yoff+(stdfac-1)*stdev*np.exp(1)) & (sipm<yoff+(stdfac+1)*stdev*np.exp(1)) )
mon2=np.median(mon[idx2s])
#calculate T (in eV)
T_est=np.abs(mon2-mon1)*alpha
#clip the data
xfac=10 #number of nepers to stretch the window
maxfac=0.99 #how close to max before break
xmax=np.where(sipm>maxfac*np.max(sipm))[0][0]
xspan=np.median(idx2s)-np.median(idx1s)
xleft=int(np.max([0,np.median(idx1s)-xfac*xspan]))
xright=int(np.min([len(sipm)-1,np.median(idx2s)+xfac*xspan,xmax]))
wmon=mon[xleft:xright]
wsipm=sipm[xleft:xright]
#show data
plt.plot(wmon,wsipm,label="clipped")
plt.ylabel("-SiPM (V)")
plt.xlabel("u8 excitation (V)")
plt.show()