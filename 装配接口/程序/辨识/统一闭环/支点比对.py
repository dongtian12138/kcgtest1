"""Optional diagnostic. Compare planned slices with newly generated full
trajectories at their own causal start. Never write to the running model."""
from 支点 import *
import hashlib
streams=[('2.f64','2.f64',22,1),('thread.f64','finish/m2_steps.f64',18,1),
          ('trace.csv.sensing','finish/trajectory.csv.sensing',14,32),('trace.csv.guard','finish/trajectory.csv.guard',78,32)]
def run(u,v,t,final=True):
    root=u/v/'新策略/联试整程/整程'/t;d=BASE.parent/v
    reg=read(d/'统一登记.json');m=root.with_name(t+'-meter')
    motions=table(root/'finish/trajectory.csv.forces')
    events=[]
    for meta in sorted((OUT/'短段'/reg['name']).glob(t+'_*.json')):
        info=read(meta);p=info['stamp'];assert p['proposal']==reg['controller_delta']
        j=p['at'];station=root/'finish'/f'trajectory.csv.at_{j}'
        same=station.is_file() and sha(station)==p['station']
        measure=dict(slice=meta.stem,record=sha(meta),station=j,available=station.is_file(),
            state_equal=same,matching={},samples={},sufficient=False)
        events.append(measure)
        if not same:continue
        start=sum(int(x['steps'])for x in motions if 0<=int(x['index'])<j)
        for q,source,width,stride in streams:
            witness=info['streams'][q]
            x=(m if q=='2.f64'else root)/source
            n=witness['count'];offset=start//stride
            if not x.exists()or x.stat().st_size<(offset+n)*8*width:continue
            digest=hashlib.sha256();size=n*8*width
            with x.open('rb')as f:
                f.seek(offset*8*width)
                while size:
                    b=f.read(min(4*2**20,size));assert b;digest.update(b);size-=len(b)
            measure['matching'][q]=digest.hexdigest()==witness['sha']
            measure['samples'][q]=dict(rows=n,first=offset,sha=digest.hexdigest())
        measure['sufficient']=len(measure['matching'])==len(streams)
    print(t,[(x['station'],x['state_equal'],(sum(x['matching'].values())if x['sufficient']else None))for x in events])
    if not final:return
    entry=d/'地面/整程'/(t+'.json')
    assert read(entry)['receipt']['trial_manifest']==sha(root/'manifest.json')
    write(d/'地面/支点比对'/entry.name,dict(program=sha(Path(__file__)),result=sha(entry),trials=events,
         scope='Compare original sample bytes only. A different approach trajectory is legitimate. Only the new tray-start trial is scored.'))
if __name__=='__main__':
    assert __debug__;run(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3],len(sys.argv)==4)
