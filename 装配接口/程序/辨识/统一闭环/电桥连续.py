"""Replay the static force observer on fixed digitised inputs. Test a
discontinuity, never replace an observed command, alarm or physical load."""
from 支点 import *
import numpy as np,subprocess as sp,ctypes as ct
from 指令与驱动 import raw,maxrun
def build(u,v):
    folder=u/'统一闭环/传感计';folder.mkdir(exist_ok=True)
    m=u/v/'新策略/联试整程/A/模型/control'
    src=HERE/'电桥连续.cpp'
    assert 'gap=first?travel:lowpass(gap,travel,.045)'in (m/'load_guard.hpp').read_text()
    h=canonical([sha(m/'wrench.hpp'),sha(src)])
    so=folder/(h[:16]+'.so')
    if not so.exists():
        sp.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-I'+str(m),src,'-fPIC','-shared','-o',so],check=True)
    func=ct.CDLL(str(so)).replay;func.restype=None
    func.argtypes=[ct.c_void_p,ct.c_long,ct.c_void_p,ct.c_int]
    return func
def run(u,v,t,call,final):
    rawdir=u/v/'新策略/联试整程/整程'/t
    f=rawdir/'finish';g=raw(f/'trajectory.csv.guard',78)
    events=table(f/'trajectory.csv.events')
    desc=['original','hold_through_probe','close_and_probe','continuous','three_carriers']
    a=np.zeros((len(g),3,8));obs=g[:,43:64].reshape(-1,7,3).transpose(0,2,1)
    rises=np.flatnonzero(g[:,71]>0)
    impacts=[];flags=[]
    meters=raw(rawdir.with_name(t+'-meter')/'2.f64',22)
    for k in rises:
        stage=int(g[k,1]);p=int(g[k,0])-1;segment=meters[max(0,p-767):min(p+1,len(meters))]
        impacts.append(dict(index=stage,alarm_step=p+1,event=int(g[k,71]),simultaneous_100ms_max_N=segment[:,[19,13,7]].max(0).tolist(),
           maximum_at_end_N=segment[-1,[19,13,7]].tolist(),history=[]))
    for mode,name in enumerate(desc):
        call(g.ctypes.data,len(g),a.ctypes.data,mode)
        err=float(np.max(abs(obs-a[:,:,:7])))
        if mode==0:assert err<2.e-9,err
        hotspot=a[:,:,5].max(1);delta=np.abs(a[:,:,5]-obs[:,:,5])
        changing=np.diff(g[:,1],prepend=0)!=0
        begin=(g[:,2]==5.)&changing&(g[:,6]==1.)
        late=(g[:,2]==6.)|(g[:,6]==1.)|(g[:,7]>0)
        drift=np.flatnonzero((delta.max(1)>1e-7)&late)
        flags.append(dict(key=name,observer_diff_max=err,rms_change_N=float(np.sqrt((delta**2).mean())),
             affected_packets=int(len(drift)),first=int(g[drift[0],1])if len(drift)else None,
             at_probe=int(begin.sum()),instantaneous_probe_change_N=float(np.abs(np.diff(a[:,:,5],axis=0)[begin[1:]]).max(initial=0)),
             worst_N=float(hotspot.max()),over30_packets=int((hotspot>30).sum())))
        for k,item in zip(rises,impacts,strict=True):
            l=max(k-48,0);r=min(k+5,len(g));w=np.where(changing[:k+1])[0];j=int(w[-1])if len(w)else k
            record=dict(key=name,entry=int(g[j,0]),window_peak_N=float(max(hotspot[l:r])),consecutive_over30=maxrun(hotspot[l:r]>30),
                    boundary_risk=[float(hotspot[z])for z in [j-1,j]],boundary_axial_N=[a[z,::-1,2].tolist()for z in [j-1,j]],
                    alarm_risk=a[k,::-1,5].tolist(),alarm_total=a[k,::-1,3].tolist())
            item['history'].append(record)
    print(t,'alarms',len(impacts),'max Δ probe',[round(x['instantaneous_probe_change_N'],2)for x in flags],
          'counts',[x['over30_packets']for x in flags],[(w['index'],[(round(h['window_peak_N'],2),h['consecutive_over30'])for h in w['history']])for w in impacts])
    if final:
        h=read(rawdir/'manifest.json');assert sha(f/'trajectory.csv.guard')==h['finish/trajectory.csv.guard']
        assert len(rises)==sum(int(x['event'])>0 for x in events)
        write(OUT/'电桥复核'/v/(t+'.json'),dict(trial=sha(rawdir/'manifest.json'),raw=h['finish/trajectory.csv.guard'],n=len(g),
           code=sha(Path(__file__)),method=sha(HERE/'电桥连续.cpp'),entries=impacts,summary=flags,
           note='Observer-only replay. The recorded actions, event codes, force and mechanical verdict are unchanged.'))
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]);v=sys.argv[2];call=build(u,v)
    for t in sys.argv[3:]or[x['tag']for x in read(BASE.parent/v/'统一登记.json')['cases']]:
        run(u,v,t,call,len(sys.argv)>3)
