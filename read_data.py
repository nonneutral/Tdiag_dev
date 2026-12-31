#the comment '#error ...' tags lines where the code could break
    
def read_and_ROI(filenum=20,delay=50e-6,plotting=True): 
    
    #%% import data file
    import os
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    datapath='../Tdiag_data/Dec13' #https://elog2.mbi.oeaw.ac.at/PLASMA/828
    files=os.listdir(datapath)
    filename=datapath+'/'+files[filenum]
    newdata=pd.read_csv(filename, header=None, sep=",").values
    sipm=-1*newdata[:,0]
    monoff=0
    mongain=15
    samplerate=5e6 #5 MS/s
    mon=monoff+mongain*newdata[:,1]
    mondelay=delay*samplerate
    premon=np.repeat(mon[0],mondelay)
    mon=np.concatenate((premon,mon))
    # #show data
    # plt.plot(mon,sipm,label="raw data")
    # plt.ylabel("-SiPM (V)")
    # plt.xlabel("u8 excitation (V)")
    # plt.show()
    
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
    
    #%% smooth the monitor signal
    from scipy.interpolate import UnivariateSpline
    
    x=np.arange(len(mon))
    spl=UnivariateSpline(x,mon,s=10)
    smon=spl(x)
    # plt.plot(x,mon,label="monitor")
    # plt.plot(x,smon,label='spline')
    # plt.ylabel("u8 excitation (V)")
    # plt.xlabel("sample")
    # plt.legend()
    # plt.show()
    
    #%% smooth the sipm signal
    from scipy.interpolate import UnivariateSpline
    
    x=np.arange(len(sipm))
    spl=UnivariateSpline(x,sipm,s=10)
    ssipm=spl(x)
    # plt.plot(x,sipm,label="sipm")
    # plt.plot(x,ssipm,label='spline')
    # plt.ylabel("-SiPM (V)")
    # plt.xlabel("sample")
    # plt.legend()
    # plt.show()
    
    #%% estimate T and clip the data
    #rough estimate of conversion factor alpha = on-axis potential / excitation
    L_trode=0.025
    r_trode=0.017
    alpha=1-np.exp(-L_trode/r_trode)
    #find start of signal +/- 1 stdev
    stdfac=10
    idx1=int(np.min(np.where(ssipm>yoff+stdfac*stdev)))
    mon1=smon[idx1]
    #go up by 1 neper +/- 1 stdev
    idx2=int(np.min(np.where(ssipm>yoff+stdfac*stdev*np.exp(1))))
    mon2=smon[idx2]
    #calculate T (in eV)
    T_est=np.abs(mon2-mon1)*alpha
    #clip the data
    xfac=10 #number of nepers to stretch the window
    maxfac=0.99 #how close to max before break
    xmax=np.where(sipm>maxfac*np.max(sipm))[0][0]
    xspan=idx2-idx1
    xleft=int(np.max([0,idx1-xfac*xspan]))
    xright=int(np.min([len(sipm)-1,idx2+xfac*xspan,xmax]))
    wmon=smon[xleft:xright] #smoothed monitor data
    wsipm=sipm[xleft:xright] #raw sipm data
    #construct linear fit
    idwx1=idx1-xleft
    west=wsipm*0
    for i in range(0,len(west)-1):
        west[i]=yoff+stdfac*stdev*np.exp((wmon[i]-wmon[idwx1])*alpha/T_est)
    #show data
    if plotting:
        plt.plot(wmon,np.log(wsipm),label='data')
        plt.plot(wmon,np.log(west),label=f'T={T_est:0.3f} eV')
        plt.title('clipped, showing simple T estimate')
        plt.ylabel("-SiPM (V)")
        plt.xlabel("u8 excitation (V)")
        plt.legend()
        plt.show()
#%%    
    return wmon,wsipm,T_est,yoff