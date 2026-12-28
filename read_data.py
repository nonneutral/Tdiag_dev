import os
import pandas as pd
datapath='../Tdiag_data/Dec13'
files=os.listdir(datapath)
filename=datapath+'/'+files[100]
newdata=pd.read_csv(filename, header=None, sep=",").values
sipm=newdata[:,0]
mon=newdata[:,1]
