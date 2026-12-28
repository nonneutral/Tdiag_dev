#the comment '#error ...' tags lines where the code could break

#%% import data file

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
datapath='../Tdiag_data/Dec13'
files=os.listdir(datapath)
filename=datapath+'/'+files[100]
newdata=pd.read_csv(filename, header=None, sep=",").values
sipm=-1*newdata[:,0]
monoff=0
mongain=15
mon=monoff+mongain*newdata[:,1]

plt.plot(mon,sipm,label="solver electrode potential")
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
        tup.append([sd, off])
    tup.sort()
    if tup[1][0]<tup[0][0]*1.1:
        break
    nsubs*=2
stdev=np.mean([tup[0][0], tup[1][0]])
yoff=np.mean([tup[0][1], tup[1][1]])

#%% estimate T and clip the data
#find start of signal
stdfac=10
idx0=np.min(np.where(sipm>yoff+stdfac*stdev))