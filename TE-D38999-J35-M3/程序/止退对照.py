"""Counterfactual mechanical assemblies for sensitivity tests. No machine commands here."""
from 双排力表 import *
def write(name,tag,nt,lag):
    y=one(tag,1024,tooth_count=nt)
    k,a,b=pair(y,lag=lag)
    r=round(len(y['d'])*lag)
    arr=np.c_[y['t'],y['d'],np.roll(y['d'],r),k,a,b,y['F'],np.roll(y['F'],r),y['K'],y['slip'],y['a'],y['b']]
    np.savetxt(dest/(name+'.csv'),np.vstack([arr,[2*math.pi/nt,*arr[0,1:]]]),
        header=(dest/'ratchet.csv').read_text().splitlines()[0],fmt='%.12g',comments='',delimiter=',')
    return summary(y,lag=lag)
if __name__=='__main__':
   for item in [('roller','roller2',45,.5),('same_phase','keeper4',45,0.),('m2_pitch','keeper4',48,.5)]:
       a=write(*item);print(item,a['resistance_tighten_Nmm'])
