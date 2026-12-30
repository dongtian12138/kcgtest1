"""Retrospective wrist-tilt paired trial and online observability for late grips.
The estimate is compared to an immediately preceding, causal 100 ms average.
Force and contact-angle ground truth are never used to generate the action.
"""
from pathlib import Path
import csv,sys,json,hashlib
import numpy as np
here=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def table(p):
    with p.open()as f:return list(csv.DictReader(f))
def mm(p,k,w):
    return np.memmap(p/k,dtype='<f4' if 'f32' in k else '<f8',mode='r').reshape(-1,w)
def moving(q,w=768):
    acc=np.cumsum(np.concatenate((np.zeros((1,)+q.shape[1:]),q)),axis=0)
    return (acc[w:]-acc[:-w])/w
def detrend(x):return x-x.mean(axis=1,keepdims=True)
def norm(x):return float(np.sqrt(np.mean(x**2)))
def trial(p,k):
    force=table(p/'trace.csv.forces');g=mm(p,'trace.csv.guard',78);t=mm(p,'trace.csv.ticks',29)
    r=mm(p,'2.f64',22);s=mm(p,'digits.f32.split',24).reshape(-1,3,8).astype(float)
    assert np.max(abs(s[:,:,2]+s[:,:,3]+r[:,[8,14,20]]*.001))<1e-6
    assert np.array_equal(g[:,1],t[:,0])and len(r)==len(s)
    assert np.all(r[:,[16,10,4]]==r[:,[17,11,5]])or k==208 or np.any(g[:,1]<k)
    pick=lambda i:next(q for q in force if int(q['index'])==i)
    stages=[]
    for ix in [k,k+2]:
        a=pick(ix);start=sum(int(x['steps'])for x in force if int(x['index'])<ix);end=start+int(a['steps'])
        x=r[start:end];z=s[start:end];assert len(x)>768
        assert np.all(x[:,[16,10,4]]==x[:,[17,11,5]])
        assert not np.any(x[:,[21,15,9]])
        G=g[g[:,1]==ix];T=t[t[:,0]==ix];i=np.searchsorted(x[:,0],T[:,1]-1e-8)
        assert np.max(abs(x[i,0]-T[:,1]))<1e-7
        eligible=(i>=767)&(G[:,3]>1.3)
        Z=-z[:,:,:2].sum(axis=2)
        actual=detrend(moving(Z)[i[eligible]-767]);estimate=detrend(G[eligible,49:52])
        ec=float(np.corrcoef(actual.ravel(),estimate.ravel())[0,1])
        assert len(actual)>0 and np.isfinite(ec)
        V=x[:,[19,13,7]];torque=x[:,[20,14,8]]*.001
        stages.append(dict(index=ix,count=len(x),depth_mm=float(a['depth1']),turn_deg=float(np.rad2deg(x[-1,3]-x[0,3])),
            unbalanced_rms_N=norm(detrend(Z)),discrimination_packets=len(actual),compared_rmse_N=norm(estimate-actual),
            normalized_correlation=ec,peak_N=V.max(0).tolist(),ms100_N=moving(V).max(0).tolist(),
            ms100_Nm=float(moving(torque.sum(1)).max()),stop_N=float(a['max_stop']),flange_steps=0))
    gates=next(q for q in table(p/'trace.csv.regrasp')if int(q['turn'])==k) if (p/'trace.csv.regrasp').exists()else None
    start=sum(int(x['steps'])for x in force if int(x['index'])<k);end=sum(int(x['steps'])for x in force if int(x['index'])<=k+5)
    records=r[start:end]
    assert not np.any(records[:,[21,15,9]]) and end>start
    return dict(measurements={name:sha(p/name)for name in ['2.f64','trace.csv.guard','trace.csv.ticks','digits.f32.split','trace.csv.forces','trace.csv.events']},
        from_mm=float(pick(k)['depth0']),retained_mm=float(pick(k+5)['depth1'])-float(pick(k)['depth0']),
        last_mm=float(pick(k+5)['depth1']),gate=gates,flange_steps=0,peak_by_finger_N=records[:,[19,13,7]].max(axis=0).tolist(),
        peak_stop_N=max(float(x['max_stop'])for x in force if k<=int(x['index'])<=k+5),
        protections=[x for x in table(p/'trace.csv.events')if k<=int(x['index'])<=k+5 and int(x['event'])>0],phases=stages)
def audit(e,v):
    dst=v/'腕柔';c=read(dst/'登记.json');p=e/'静置/C/C_L01';q=e/'腕柔/C/C_L01'
    assert sha(p/'receipt.json')==c['compared'] and sha(q.parent/'build.json')==c['control']
    assert sha(here/'绕握面柔顺.py')==c['source']
    assert read(p/'receipt.json')['source']==read(q/'receipt.json')['source']
    assert sha(e/'静置/C/来源/C_L01/finish/trajectory.csv.at_118')==c['initial']
    assert not read(q/'run.json')['warnings']
    baseline=trial(p,118);candidate=trial(q,118)
    pivot=table(q/'trace.csv.pivot');a=np.array([[float(f[k])for k in ['rx','ry','dx','dy']]for f in pivot])
    assert np.max(abs(a[:,2]+42.6*a[:,1]))<1e-9 and np.max(abs(a[:,3]-42.6*a[:,0]))<1e-9
    assert not a[-1].any()and not a[:60].any()
    peak=float(np.rad2deg(np.linalg.norm(a[:,:2],axis=-1).max()))
    assert peak<=c['amplitude_deg']
    assert baseline['from_mm']==candidate['from_mm']
    shared={}
    for label,n in [('trace.csv.poses',31),('2.f64',22),('thread.f64',18),('pressure.f64',12),
        ('trace.csv.guard',78),('trace.csv.mesh',4),('trace.csv.sensing',14),('bearing.f64',9)]:
        x,y=mm(p,label,n),mm(q,label,n);w=min(len(x),len(y))
        idx=np.flatnonzero(np.any(x[:w].view('<u8')!=y[:w].view('<u8'),axis=1));l=int(idx[0])if len(idx)else w
        assert l*(32 if n in (14,78)else 1)>=c['unchanged_min_steps']
        shared[label]=dict(first_changed_row=l,hash=hashlib.sha256(x[:l].tobytes()).hexdigest())
    alternate={'C_133':trial(p,133),'TE_223':trial(e/'后缘/TE/TE_L09',223)}
    keep=candidate['retained_mm']>baseline['retained_mm'] and not candidate['protections'] and max(candidate['peak_by_finger_N'])<=max(baseline['peak_by_finger_N'])
    result=dict(scored=False,program=sha(Path(__file__)),registration=sha(dst/'登记.json'),control=c['source'],passed_criterion=keep,
                shared=shared,peak_tilt_deg=peak,tilt_log=sha(q/'trace.csv.pivot'),baseline=baseline,proposed=candidate,other=alternate)
    (dst/'同起点偏载.json').write_text(json.dumps(result,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    for a in [baseline,candidate,*alternate.values()]:print(round(a['retained_mm'],6),round(max(a['peak_by_finger_N']),3),round(a['phases'][0]['compared_rmse_N'],3))
    print(peak,keep)
if __name__=='__main__':
    assert __debug__;audit(Path(sys.argv[1]),Path(sys.argv[2]))
