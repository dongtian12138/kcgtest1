"""Audit a short material branch under the unchanged L feedback. An
equal action range can span different times. Report equal-depth crossings
and each finger's actual finite-window resultant separately. Never score.
"""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from 整程 import base,sha,read
sys.path.insert(0,str(base/'程序'))
from 力峰时间 import windows

def measure(p,folder):
    r=read(p);case=r['name'];a=folder/p.stem;hz=r['clock_hz']
    assert r['diagnostic'] and not r['grade_assigned'] and hz==7680
    assert r['source']==sha(Path(__file__).with_name('密封分支.py'))
    assert r['series']==sha(p.with_suffix('.csv'))
    for name,h in r['stored'].items():assert sha(a/name)==h
    def mm(name,k):return np.memmap(a/name,'<f8','r').reshape(-1,k)
    u=mm('2.f64',22);v=mm('thread.f64',18);n=len(u)
    assert n==len(v)==r['rows'] and np.all(np.abs(np.diff(u[:,0])-1./hz)<1.e-11)
    assert abs(u[0,1]-1./hz)<1.e-13
    force=u[:,[19,13,7]]
    assert np.array_equal(force.max(axis=0),r['peak_N'])
    assert np.all(np.isfinite(v))and v[:,10].max()==r['max_stop_N']and v[:,14].max()==r['max_seal_N']
    assert v[:,16].max()==r['max_depth_mm']
    assert int(np.argmax(v[:,14]>0))==r['unloaded_reference_steps']
    # Each stored sample acts over one interval ending at its timestamp.
    start=float(u[0,0]-1./hz);edges=np.arange(n+1,dtype='f8')/hz
    assert np.max(abs(u[:,0]-start-edges[1:]))<1.e-6
    bands=[]
    for finger,row in enumerate(force.T,1):
        hit=int(row.argmax())
        b=[dict(ms=0,peak_N=float(row[hit]),from_s=float(edges[hit]),to_s=float(edges[hit+1]))]
        b+=windows(edges,row,[1.,10.,100.])
        assert np.all(np.diff([q['peak_N']for q in b])<1.e-6)
        bands.append(dict(finger=finger,windows=b))
    with (a/'trace.csv.forces').open()as f:st=[q for q in csv.DictReader(f)if int(q['index'])>=0]
    endsteps=np.cumsum([int(q['steps'])for q in st])
    assert endsteps[-1]==n and int(st[0]['index'])==r['start'] and int(st[-1]['index'])==r['last_action']
    def at(i):
        return dict(local_step=int(i),first_indexed_step=int(i+r['first_step']),t_s=float(u[i,0]),
              turn=int(st[np.searchsorted(endsteps,i,side='right')]['index']),
              depth_mm=float(v[i,16]),seal_N=float(v[i,14]),shoulder_N=float(v[i,10]),
              thread_N=float(v[i,9]),pairs=int(v[i,13]),f123_N=force[i].tolist())
    cross=[]
    for z in [14.1,14.2,14.3,14.4,14.45,14.5,14.55,14.58,14.605,14.8,15.0114]:
        hits=np.flatnonzero(v[:,16]>=z)
        # Avoid interpolating through before/after contact into a false simultaneous state.
        if len(hits):
            j=int(hits[0]);assert j>0 and v[j-1,16]<z<=v[j,16]
            cross.append(dict(target_mm=z,first_observation=at(j),previous_depth_mm=float(v[j-1,16])))
        else:cross.append(dict(target_mm=z,first_observation=None))
    result=dict(case=case,key=r['material'],branch=sha(p),observed_model=r['model'],
                start_s=start,period_s=n/hz,same_start=r['origin'],guard=r['observed']['guard'],
                G_MPa=r['observed']['moduli_MPa'],clock_hz=hz,pre_contact_rows=r['unloaded_reference_steps'],
                first_seal=at(r['unloaded_reference_steps']),deepest=at(int(v[:,16].argmax())),
                peak_seal=at(int(v[:,14].argmax())),crossings=cross,integration_steps=n,
                hand=bands,peak_envelope_N=np.max([[j['peak_N']for j in l['windows']]for l in bands],axis=0).tolist(),
                shoulder_positive_steps=int((v[:,10]>0).sum()),sample_order=['F1','F2','F3'],
                windows_from_branch_s=True,program=sha(Path(__file__)),method=sha(base/'程序/力峰时间.py'),rescored=False)
    d=p.parent/'载荷';d.mkdir(exist_ok=True);dst=d/p.name
    dst.with_suffix('.temp').write_text(json.dumps(result,allow_nan=False,ensure_ascii=False,indent=1)+'\n')
    dst.with_suffix('.temp').replace(dst)
    print(p.stem,[round(x,3)for x in result['peak_envelope_N']],result['shoulder_positive_steps'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path,help='scratch root of the sensitivity branches')
    p.add_argument('proof',nargs='+',type=Path)
    args=p.parse_args()
    for file in args.proof:measure(file.resolve(),args.folder.resolve())
