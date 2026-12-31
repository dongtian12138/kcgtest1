"""Post hoc sensitivity of the largest force seen in the 64x scan.
The chosen interval is not a holdout. No extrapolation to unfrozen poses.
The original time step and approved record stay in place.
"""
from pathlib import Path
import sys,json,math,os
import numpy as np
from 复证峰窗 import execute,window,sha,read
here=Path(__file__).resolve().parent
def run(e,o):
    f=o/'峰段核查';summary=read(f/'汇总.json')
    candidates=[]
    for name,h in summary['intervals'].items():
        q=f/name;assert sha(q)==h;candidates.append(q)
    target=max(candidates,key=lambda p:max(read(p)['levels'][-1]['peak']))
    row=read(target);j=row['entry'];first=row['begin']-row['origin'];n=row['stop']-row['begin']
    root=e/'全部峰段'/str(j);sub=root/str(first);a=e/'整程/A_L09';m=e/'A/模型'
    prior=read(f/f'动作{j}.json')
    assert prior['binary']==sha(root/'probe.so')and prior['state']==sha(a/f'finish/trajectory.csv.at_{j}')
    assert sha(sub/'actions')==row['actions']and sha(sub/'lip')==row['latches']and sha(sub/'event')==row['snapshot']
    base=np.fromfile(sub/'1/2.f64','<f8').reshape(-1,22)
    assert sha(sub/'1/2.f64')==row['levels'][0]['force']and len(base)==n
    assert all(sha(m/k)==u for k,u in read(a/'input.json')['source'].items())
    records=[]
    for factor in (1,4,16,64,128,256):
        p=sub/str(factor);x=execute(m,a,root/'probe.so',p,sub,j,first,first+n,factor)
        hz=factor*7680
        assert len(x)==n*factor and np.max(abs(x[factor-1::factor,0]-base[:,0]))<1.e-6
        assert np.max(abs(x[:,1]-1./hz))<1.e-10 and not np.any(x[:,[21,15,9]])
        assert not (p/'cable_hand.f64').stat().st_size
        y=x[:,[19,13,7]]
        force=y.max(0).tolist();event=np.argmax(y,axis=0)
        active=np.memmap(p/'digits.f32.split','<f4',mode='r').reshape(-1,3,8)[:,::-1]
        assert np.max(abs(x[:,[20,14,8]]*.001+active[:,:,2]+active[:,:,3]))<1.e-6
        if factor<=64:assert force==next(r['peak']for r in row['levels']if r['factor']==factor)
        same=np.array_equal(x[:,[4,10,16]],x[:,[5,11,17]])
        records.append(dict(factor=factor,samples=len(x),peak=force,peak1=window(y,factor),peak10=window(y,10*factor),
          over30_s=float(np.any(y>30.,axis=1).sum()/hz),ring_only=bool(same),
          peak_at_us=((event+1)*1.e6/hz).tolist(),normal_sums=x[event,[17,11,5]].tolist(),
          points=[int(active[event[i],i,7])for i in range(3)],impulse_Ns=(y.sum(0)/hz).tolist(),
          force=sha(p/'2.f64'),components=sha(p/'digits.f32.split')))
        print(factor,np.round(force,4),round(max(records[-1]['peak1']),3),records[-1]['points'],flush=True)
    result=dict(scored=False,post_hoc=True,selection=sha(f/'汇总.json'),episode=target.name,original=sha(target),
       script=sha(Path(__file__)),begin=row['begin'],stop=row['stop'],action=row['action'],levels=records)
    (f/'敏感峰.json').write_text(json.dumps(result,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
if __name__=='__main__':assert __debug__;run(*[Path(k).resolve()for k in sys.argv[1:3]])
