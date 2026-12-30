"""Evaluate both measured views before closure. The independent diagnostic
uses only rounded joints in the estimator. Decode motion truth afterwards."""
from pathlib import Path
import os,sys,inspect,csv,hashlib,json,math
import numpy as np
here=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def center_source(text):
    a='(xyz[:,2]>23.)&(xyz[:,2]<25.8)'
    b='(xyz[:,2]>24.46)&(xyz[:,2]<28.26)'
    assert text.count(a)==1
    return text.replace(a,b)
def verify(m,d,out,group):
    sys.path[:0]=[str(m),str(m/'finish')]
    from twin import proof
    from twin.arm import inv,flip,H_B
    from twin.registration import register
    def parse(x):
        ns=dict(vars(proof));exec(compile(x,'<new-region>','exec'),ns);return ns['shell_center']
    text=(m/'twin/proof.py').read_text()
    assert sha(m/'twin/proof.py')==sha(Path(proof.__file__))
    cal=parse(center_source(text))
    s=read(d/'prefix.json');y=s['observations'];keys=['before0','before1']
    times={k['name']:k['time_s']for k in s['frames']if k['name']in keys}
    snaps=[]
    with np.load(d/'coordinates.npz')as states:
        z=np.vstack([states['stage_'+str(i)][:,:31]for i in range(len(states.files))])
    with np.load(d/'depth.npz')as raw:
        for key in keys:
            k=int(round(s['hz']*times[key]));assert abs(z[k,0]-times[key])<1e-6
            readback=proof.encode(z[k,1:22]);assert len(readback)==15
            snaps.append([raw[key+'_'+a] for a in ['z','rays','matrix']]+[readback])
    old=proof.shell_center(snaps);new=cal(snaps)
    assert (old is None)==(y['open_hand']is None)
    if old:assert np.allclose(old['center'],y['open_hand']['center'],rtol=0.,atol=1e-8)
    frames,offset=register(snaps,proof.fk,lambda tile,calib,t:proof.o.mask(tile,calib,proof.o.hand_links(t)))
    x=np.concatenate([proof.read(*k)for k in frames])
    r=np.linalg.norm(x[:,:2],axis=1)
    bands=[]
    for lo,hi in [(23.,25.8),(24.46,28.26)]:
        a=x[(x[:,2]>lo)&(x[:,2]<hi)&(r>10.),:2];u=np.zeros(2);ratio=0.;rejected=''
        if len(a)<60:rejected='few'
        else:
            for spread in [3.,1.5,1.,.6,.4,.3,.3]:
                dv=a-u;radius=np.linalg.norm(dv,axis=1);e=radius-18.25
                A=dv/radius[:,None];w=1./(1.+(e/spread)**2)
                M=(A.T*w)@A;ratio=np.linalg.eigvalsh(M)[0]/w.sum()
                if ratio<.06:rejected='rank';break
                u+=np.linalg.solve(M,(A.T*w)@e)
            if not rejected and np.linalg.norm(u)>25.-18.25:rejected='radius'
            if not rejected and np.median(abs(e))>.60:rejected='radial_residual'
        bands.append(dict(window=[lo,hi],points=len(a),fit=u.tolist(),support=ratio,reason=rejected,
                          residual_mm=float(np.median(abs(e)))if len(a)>=60 else None))
    for view,method in zip(bands,[old,new]):
        assert bool(view['reason'])==(method is None)
        if method:assert np.allclose(view['fit'],method['center'],atol=1.e-10,rtol=0.)
    # Simulation only, at the two stored camera timestamps.
    measurements=[]
    with (d/'history.csv').open()as f:table={r['stage']:r for r in csv.DictReader(f)}
    for j,key in enumerate(keys):
        k=int(round(s['hz']*times[key]));t=proof.fk(z[k,1:31])
        axis=inv(proof.frame(t,'frozen_hand')@H_B@flip)@proof.frame(t,'instrumented_tool')
        truth=axis[:2,3]
        r=table['capture'+str(j)]
        assert np.linalg.norm(truth-[-float(r['x']),float(r['y'])])<1e-7
        measurements.append(truth)
    midpoint=np.mean(measurements,axis=0)
    for view in bands:
        if not view['reason']:view['error_mm']=float(np.linalg.norm(midpoint-view['fit']))
    doc=dict(group=group,unscored=True,program=sha(Path(__file__)),model=sha(m/'twin/proof.py'),
             inputs={k:sha(d/k)for k in ['coordinates.npz','history.csv','prefix.json','depth.npz']},
             registration=offset.tolist()if offset is not None else None,centers=np.array(measurements).tolist(),
             midpoint=midpoint.tolist(),miss_if_skipped_mm=float(np.linalg.norm(midpoint)),samples=bands)
    out.mkdir(exist_ok=True,parents=True)
    (out/(group+'.json')).write_text(json.dumps(doc,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print(group,[(round(q['residual_mm'],3) if q['residual_mm']else None,q['reason'],np.round(q['fit'],3).tolist(),round(q.get('error_mm',-1),4))for q in bands],midpoint.round(3))
if __name__=='__main__':
    assert __debug__;verify(*[Path(x).resolve()for x in sys.argv[1:4]],sys.argv[4])
