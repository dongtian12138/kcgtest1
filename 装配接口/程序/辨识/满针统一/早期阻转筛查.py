"""Audit an initial grip from 240 Hz packet history only. An early
geometric abort remains an abort. Never place this inside live control.
The invertible 45 ms filter updates once per observation in Act::sample.
No inferred contact force or true angle is used in trigger calculation.
"""
from 进度 import *
from 封存 import reference_rows
from 接触扇区 import get
from 试段 import control

def evaluate(a):
    opening=a[a[:,5]==1]
    assert len(opening)>=20 and not(a[:,9]>0).any()
    ref=opening[:,[33,36]].mean(axis=0)
    sf,sm=np.maximum([.05,5.],opening[:,[33,36]].std(axis=0,ddof=1))
    f=a[:,31:37]
    unlag=f[1:,5]+(.045*240)*np.diff(f[:,5])
    active=a[1:,1]==13
    assert np.all(np.diff(a[:,0])==32)
    rows=a[1:][active]
    f=f[1:][active];true_packet=unlag[active]
    F=np.maximum(0.,f[:,2]-ref[0]);sigma=3*np.hypot(sm,sm)
    bend=np.hypot(f[:,3],f[:,4])-23.6*np.maximum(0.,f[:,2])-sigma
    excess=true_packet-ref[1]-23.6*np.maximum(3.,F)-sigma
    margin=np.minimum(np.minimum(bend,excess),23.6*(F-3.*sf))
    lower=np.lib.stride_tricks.sliding_window_view(margin,6).min(-1)
    trigger=np.where(lower>0.)[0]+5
    i=int(trigger[0]) if len(trigger) else int(lower.argmax())+5
    return dict(window=len(f),tare=ref.tolist(),noise=[sf,sm],peak_6packet_Nmm=float(lower.max()),
         possible=bool(len(trigger)),step=int(rows[i,0]),when_s=float(rows[i,3]),
         stable_min_Nmm=float(lower[i-5]),thrust_N=float(F[i]),wrist_Nmm=float(true_packet[i]-ref[1]),
         bend_excess_Nmm=float(bend[i]),torsion_excess_Nmm=float(excess[i]),packets_sha=hashlib.sha256(a.tobytes()).hexdigest())

def run():
    tests=[]
    for key in range(1,21,2):
        t=f'C_L{key:02}';v={3:'P72',7:'P72',11:'P70',15:'P73',19:'P72'}.get(key,'P69')
        p,g,o=paths(v,t);d=p/'finish'
        fs=lines(d/'trajectory.csv.forces')
        n=sum(int(q['steps'])for q in fs if 0<=int(q['index'])<=13)
        if not any(q['index']=='13'for q in fs):
            n=read(o/'求解中止.json')['load_count']
        a=reference_rows(v,t,d/'trajectory.csv.guard',78,0,n//32)
        assert len(a)==n//32 and int(a[-1,1])==13
        z=evaluate(a)
        tests.append(dict(trial=t,source=v,from_tray=read(o/'登记.json')['from_tray'],registration=sha(o/'登记.json'),**z))
        print(v,t,z['possible'],z['step'],round(z['when_s'],4),round(z['peak_6packet_Nmm'],3),flush=True)
    cfg=dict(reader=sha(Path(__file__)),score=False,task='initial no-lead contact, open-loop observer replay',version=hashlib.sha256(control('P73','early_drag').encode()).hexdigest(),records=tests)
    write(O/'P73/初握十组.json',cfg)
if __name__=='__main__':assert __debug__;run()
