"""Vary the readout position around an already recorded deceleration.
A fixed-history timing sensitivity, never a claim of noise robustness."""
from 进度 import *
from 封存 import sample
import csv
def report():
    path=O/'P70/制动时刻核对.csv'
    with path.open(encoding='utf-8-sig')as stream:rr=list(csv.DictReader(stream))
    z={};out=[];axis=np.arange(-5,6)
    for r in rr:
        v,t,j=r['version'],r['trial'],int(r['turn'])
        if (v,t)not in z:z[v,t]=sample(v,t,'主试/finish/trajectory.csv.sensing',14)
        a=z[v,t];m=np.searchsorted(a[:,0],int(r['packet']))
        assert a[m,0]==int(r['packet'])and np.all(a[m-28:m+6,1]==j)
        x=a[:,2:4];d=np.array([x[m+i-23:m+i+1].mean(0)-x[m+i]for i in axis])
        limits=np.array([float(r['minimum_N']),float(r['minimum_Nm'])])
        ok=np.all(d>limits,axis=1)
        assert bool(ok[5])==(r['joint_drop']=='True')
        out.append(dict(v=v,t=t,j=j,threshold=limits.tolist(),signals=d.tolist(),changed_slots=axis[ok].tolist()))
    result=dict(nominal=sha(path),scored=False,history_frozen=True,reader=sha(Path(__file__)),observations=out,
        samples=axis.tolist(),units=['N','N m'],ms_per_packet=1000./240.)
    write(path.with_name('制动报文时间偏移.json'),result)
    print([(i['t'],i['j'],i['changed_slots'])for i in out if i['changed_slots']])
if __name__=='__main__':assert __debug__;report()
