"""Same-state TE branch check. Retention across opening is the primary
metric. Split actuator commands, ring motion and load components in time.
All phases count, including closing the gripper before turning."""
import csv,json,sys,hashlib,math
import numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def table(p):
    with p.open()as s:return list(csv.DictReader(s))
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def data(p,w):return np.memmap(p,'<f8',mode='r').reshape(-1,w)
def prefix(a,b):
    full=[table(p/'trace.csv.forces')for p in [a,b]]
    n=[sum(int(k['steps'])for k in group if int(k['index'])<216)for group in full]
    assert n[0]==n[1]
    shared={}
    for name,w in [('2.f64',22),('thread.f64',18),('pressure.f64',12),('trace.csv.poses',31),('trace.csv.guard',78),
                   ('trace.csv.mesh',4),('trace.csv.sensing',14),('bearing.f64',9)]:
        A,B=[data(path/name,w)for path in (a,b)]
        if w in (78,14):
            x,y=A[A[:,1]<216],B[B[:,1]<216]
        else:x,y=A[:n[0]],B[:n[0]]
        assert x.tobytes()==y.tobytes(),name
        shared[name]=dict(rows=len(x),hash=hashlib.sha256(x.tobytes()).hexdigest())
    return n[0],shared
def segment(p,start):
    ledger=table(p/'trace.csv.forces');a={int(e['index']):e for e in ledger}
    f=data(p/'2.f64',22);g=data(p/'trace.csv.guard',78)
    z=np.memmap(p/'digits.f32.split','<f4',mode='r').reshape(-1,3,8)
    assert len(f)==len(z)==sum(int(e['steps'])for e in ledger if int(e['index'])>=0)
    cmd,=[x for x in table(p/'trace.csv.policy')if x['index']=='223'and x['record']=='turn']
    trace={}
    assert not np.any(f[:,[21,15,9]])and (p/'cable_hand.f64').stat().st_size==0
    for t in (221,223,225):
        if t not in a:continue
        row=a[t];i=sum(int(e['steps'])for e in ledger if 0<=int(e['index'])<t)
        q=f[i:i+int(row['steps'])];h=z[i:i+len(q)].astype(float)[:,::-1];s=g[g[:,1]==t]
        assert not np.any(q[:,[21,15,9]])
        assert np.max(abs(q[:,[20,14,8]]*.001+h[:,:,2]+h[:,:,3]))<1.e-6
        mom=q[:,[20,14,8]].sum(1)*.001;pre=np.cumsum(np.r_[0.,mom])
        avg=(pre[768:]-pre[:-768])/768;best=int(np.argmax(avg));sl=slice(best,best+768)
        ask=np.maximum(0.,(26.2-s[:,58:61].max(1))/4.8);count=np.max(s[:,58:61],axis=1)
        trace[t]=dict(steps=len(q),peak_N=q[:,[19,13,7]].max(0).tolist(),interval=i+best,
            normal_Nm=(-h[sl,:,2].mean(0)).tolist(),friction_Nm=(-h[sl,:,3].mean(0)).tolist(),
            combined_Nm=float(avg[best]),three=int(np.all(q[sl][:,[17,11,5]]>0.,axis=1).sum()),
            sleeve_deg=math.degrees(float(row['spin1'])-float(row['spin0'])),
            body_mm=float(row['depth1'])-float(row['depth0']),packets=len(s),over_allowance=int(np.sum(count>=26.2)),
            radial_plan_peak_N=float(s[:,77].max()),estimated_peak_N=float(count.max()),
            measured_press_N=float(-np.mean(h[sl,:,:2].sum((1,2)))))
    before=float(a[223]['depth0']);end=float(a[228]['depth1'])
    z0=float(a[213]['depth1'])if 213 in a else None
    return dict(at=start,shots=trace,before_turn_mm=before,after_open_mm=end,from_first_open_mm=end-z0 if z0 is not None else None,
        retained_since_turn_mm=end-before,wrist_cmd_deg=float(cmd['command_deg']),wrist_measured_deg=float(cmd['wrist_deg']),
        stop_peak_N=max(float(s['max_stop'])for s in ledger),max_fingers_N=f[:,[19,13,7]].max(0).tolist(),
        alarm=[x for x in table(p/'trace.csv.events')if int(x['event'])>0],last_decision=table(p/'trace.csv.regrasp')[-1],
        signals={k:sha(p/k)for k in ['trace.csv.forces','trace.csv.events','trace.csv.guard','trace.csv.regrasp','2.f64','digits.f32.split','trace.csv.policy']})
def review(e,v):
    o=v/'对槽';ref=read(o/'登记.json');base=e/'后缘/TE/TE_L09';test=e/'对槽/TE/TE_L09'
    n,common=prefix(base,test)
    assert n==ref['shared_min']and sha(base/'receipt.json')==ref['reference']
    assert sha(test.parent/'build.json')==ref['build']
    reg=read(test.parent/'build.json');assert reg['pilot']==sha(here/'双边复握.py')
    a,b=segment(base,208),segment(test,208)
    for k,c in [('rear',a),('pair',b)]:
        f=v/'终检'/('TE_L09_'+k+'.json');q=read(f)
        assert q['regrasp'][-1]==c['last_decision']and not q['release_permitted']and not q['scored']
        c['audit']=sha(f)
        assert abs(c['shots'][223]['combined_Nm']-q['second']['stages'][0]['torque_100ms_Nm'][0])<1.e-8
        print(k,c['from_first_open_mm'],max(c['max_fingers_N']),[c['shots'][i]['combined_Nm']for i in [223,225]])
    result=dict(program=sha(Path(__file__)),shared=n,streams=common,registration=sha(o/'登记.json'),baseline=a,paired=b,scored=False)
    if (e/'对槽同姿/carry/TE_L09/receipt.json').exists():
        c=segment(e/'对槽同姿/carry/TE_L09',223)
        result.update(carry=c,exact_223=sha(o/'恢复核对.json'),protocol=sha(o/'握力登记.json'))
        print('carry',c['retained_since_turn_mm'],max(c['max_fingers_N']))
    (o/'传力比较.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__;review(*[Path(s)for s in sys.argv[1:]])
