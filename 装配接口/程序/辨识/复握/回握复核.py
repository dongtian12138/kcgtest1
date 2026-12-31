"""Same-station evaluation of the relative clocking controller. Include
repositioning and closing peaks. Re-evaluate both images from raw pixels,
and only then compare with kinematics. Never assign an assembly grade."""
from pathlib import Path
import sys,math,hashlib,json
import numpy as np
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 整段复核 import latch
from 同姿量测 import same
from 槽边传力 import table,data,read,sha
from 外环配准 import angle
from 后环测高 import points
def inspect(p,i,first):
    whole=latch(p,first);turn=latch(p,i)
    forces=table(p/'trace.csv.forces');idx={int(r['index']):r for r in forces}
    f=data(p/'2.f64',22);z=np.memmap(p/'digits.f32.split','<f4',mode='r').reshape(-1,3,8)
    def start(n):return sum(int(q['steps'])for q in forces if 0<=int(q['index'])<n)
    assert start(i+6)==len(z)==len(f)
    phases=[]
    for t in (i-2,i,i+2):
        j,k=start(t),start(t+1)
        if k-j<768:continue
        m=f[j:k,[20,14,8]]*.001;split=z[j:k,::-1,2:4].astype(float)
        assert np.max(abs(m+split.sum(2)))<1.e-6
        y=np.cumsum(np.r_[0.,m.sum(1)]);peak=(y[768:]-y[:-768])/768.
        u=int(peak.argmax());sl=slice(u,u+768)
        parts=-split[sl].mean(0)
        assert abs(float(peak[u]-parts.sum()))<1.e-6
        phases.append(dict(action=t,steps=k-j,window=j+u,torque_Nm=float(peak[u]),normal_F123_Nm=parts[:,0].tolist(),
             shear_F123_Nm=parts[:,1].tolist(),turn_deg=math.degrees(float(idx[t]['spin1'])-float(idx[t]['spin0'])),
             feed_mm=float(idx[t]['depth1'])-float(idx[t]['depth0']),stop_N=float(idx[t]['max_stop'])))
    gates=table(p/'trace.csv.regrasp');alerts=table(p/'trace.csv.events')
    return dict(receipt=sha(p/'receipt.json'),stream=sha(p/'2.f64'),guard=sha(p/'trace.csv.guard'),events=alerts,
         from_reset=whole,from_turn=turn,torque=phases,gate=gates,pressure=sha(p/'pressure.f64'),split=sha(p/'digits.f32.split'),
         kept_mm=float(idx[i+5]['depth1'])-float(idx[i]['depth0']),retained_after_open_mm=float(idx[i+5]['depth1'])-float(idx[first]['depth0']),
         active_ms=round(1000*(start(i+6)-start(first))/7680.,6),
         commands=[u for u in table(p/'trace.csv.policy') if u['record']=='turn'],angles=table(p/'trace.csv.reserve'))
def exposures(model,record,after):
    sys.path[:0]=[str(model/'finish'),str(model)]
    from twin import rays
    from twin.route import CENTER
    from twin.estimate import fit_rim
    with np.load(record/'pickup/depth.npz')as x:empty=[x['fixture_'+k]for k in ['z','rays','matrix']]
    O,B,_,_=fit_rim(points(empty,CENTER),True);axes=np.eye(4);axes[:3,:3]=B;axes[:3,3]=O
    path=after/'camera';result=[]
    for record0 in map(json.loads,(path/'phase.jsonl').read_text().splitlines()):
        k=record0['frame'];raw=path/f'phase_{k}.npz'
        with np.load(raw)as a:snap=[a[t]for t in ('z','rays','matrix')]
        x=angle(snap,empty,CENTER,axes,30.31,fit_rim,rays)
        assert all(v==record0[key] for key,v in x.items())
        code=int(round(x['angle']*2))+1 if x['why']=='measured'and x['sector_delta']<=.5 else 0
        assert code==record0['code']
        result.append(dict(**record0,image_sha=sha(raw)))
    return result
def compare(d,v):
    store=v/'随环';f=store/'回握登记.json';a=read(f)
    assert not a['scored']and a['program']==sha(here/'回到承载区.py')and a['method']==sha(here/'外环配准.py')
    assert a['basis']==sha(store/'校准/current.json')
    prev=d/'终检版/静置/C';curr=d/'随环复位/C';before,after=[m/a['tag']for m in (prev,curr)]
    assert a['entry']==sha(before/'trace.csv.at_118')==sha(after/'trace.csv.at_118')
    assert a['source']==sha(before/'receipt.json') and a['control']==sha(curr/'build.json')==read(after/'receipt.json')['build']
    assert read(after/'receipt.json')['source']==read(before/'receipt.json')['source']
    logs=exposures(curr/'模型',prev/'来源'/a['tag'],after)
    assert [x['frame']for x in logs][:2]==[237,248]
    stamp=table(after/'trace.csv.clock')
    for q in stamp:
        assert int(q['opening'])==logs[0]['code']and int(q['closing'])==logs[1]['code']
        assert float(q['available'])>=17.5 and abs(float(q['shift_deg'])+float(q['available'])-float(q['domain']))<1.e-8
    n=a['issue_at'];i=a['measure_from'];h0,h1=[sum(int(t['steps'])for t in table(p/'trace.csv.forces')if 0<=int(t['index'])<n)for p in (before,after)]
    assert h0==h1
    streams=same(before,after)
    for k,x in streams.items():
        if x['width']in (14,78):
            z=data(before/k,x['width']);w=data(after/k,x['width']);u=z[z[:,1]<n];r=w[w[:,1]<n]
            assert u.tobytes()==r.tobytes()
            assert x['common']>=len(u)
        else:assert x['common']>=h0
    same_first=[table(p/'trace.csv.regrasp')[0]for p in (before,after)]
    assert same_first[0]==same_first[1]
    left,right=[inspect(p,i,n) for p in (before,after)]
    def peak(x):return max(x['from_reset']['peak_finger_F123_N'])
    higher=right['retained_after_open_mm']>left['retained_after_open_mm']
    clean=not right['from_reset']['flange_steps']and not right['events']and not right['from_reset']['cable_contact_bytes']
    out=dict(registration=sha(f),archive=sha(here/'整段复核.py'),comparison=sha(here/'同姿量测.py'),code=sha(Path(__file__)),scored=False,
           first_decision=same_first[0],shared=h0,streams=streams,reset=stamp,measured=logs,before=left,after=right,
           admissible=bool(higher and clean and peak(right)<=peak(left)),complete=False)
    for name,row in zip(['before','after'],[left,right]):
        print(name,'retained',row['retained_after_open_mm'],'peaks',row['from_reset']['peak_finger_F123_N'],
            'max torque',[(o['action'],round(o['torque_Nm'],3),round(o['turn_deg'],3))for o in row['torque']],
            'stop',row['from_reset']['peak_stop_N'],'events',len(row['events']))
    print('eligible',out['admissible'],h0,stamp)
    (store/'同起点回握.json').write_text(json.dumps(out,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':assert __debug__;compare(*[Path(k).resolve()for k in sys.argv[1:3]])
