"""Match the first intervention to the failed continuous run. Called only
after action 228 has ended. Never combine their trajectories for a score."""
from pathlib import Path
import numpy as np,sys,csv,json,hashlib,lzma
here=Path(__file__).resolve().parent
def sha(f):
    with f.open('rb')as g:return hashlib.file_digest(g,'sha256').hexdigest()
def read(f):return json.loads(f.read_text())
def table(f):
    with f.open()as g:return list(csv.DictReader(g))
def sample(f,start,n,w,e):
    if f.exists():src=f.open('rb')
    else:
        root=e/'原始流存档/A_L09';a=read(root/'inventory.json')
        key=f.relative_to(e/'整程').as_posix();q=root/(key+'.xz')
        assert sha(q)==a[key]['archive']
        src=lzma.open(q,'rb')
    with src:
        src.seek(start*8*w);data=src.read(n*8*w)
    if len(data)!=n*8*w:raise ValueError(f)
    return hashlib.sha256(data).hexdigest()
def check(d,v):
    e=d/'定心整程';b=d/'重新取证/A/A_L09';s=e/'整程';r=s/'A_L09';t=s/'A_L09-meter'
    q=table(r/'finish/trajectory.csv.forces');i=table(b/'trace.csv.forces')
    a=sum(int(x['steps'])for x in q if 0<=int(x['index'])<223)
    z=sum(int(x['steps'])for x in q if 0<=int(x['index'])<=228)
    assert [x for x in q if 223<=int(x['index'])<=228]==i[:6]
    n=sum(int(x['steps'])for x in q if int(x['index'])>=0)
    d0=read(v/'定心验证/地面/整程/A_L09.json');assert n==d0['receipt']['late']
    record=read(v/'余隙/试验登记.json')
    assert sha(r/'manifest.json')==record['source']and record['control']==sha(b.parent/'build.json')
    assert sha(r/'finish/trajectory.csv.at_223')==record['old_grasp']==sha(b/'trace.csv.at_223')
    out={}
    streams=[('2.f64',22,t/'2.f64'),('bearing.f64',9,t/'bearing.f64'),('thread.f64',18,r/'finish/m2_steps.f64'),('pressure.f64',12,t/'pressure.f64')]
    streams.extend([('trace.csv.'+x,y,r/'finish'/('trajectory.csv.'+x))for x,y in [('guard',78),('sensing',14),('mesh',4),('poses',31)]])
    for name,w,p in streams:
        stride=32 if w in (78,14)else 1;first=a//stride;count=z//stride-first
        if w==9:
            fullsize=p.stat().st_size if p.exists()else read(e/'原始流存档/A_L09/inventory.json')['A_L09-meter/bearing.f64']['n']
            off=fullsize//(w*8)-n;assert off in (0,d0['steps']-n);first+=off
        h=sample(p,first,count,w,e);other=sample(b/name,0,count,w,e);assert h==other,name
        out[name]=dict(start=first,rows=count,columns=w,source=h,copy=other)
    photos={}
    with np.load(t/'camera/exposure_228.npz')as p,np.load(b/'camera/exposure_228.npz')as x:
        assert len(p.files)==6 and set(p.files)==set(x.files)
        for k in p.files:
            assert p[k].tobytes()==x[k].tobytes()
            photos[k]=hashlib.sha256(p[k].tobytes()).hexdigest()
    orig=read(t/'camera/optics.jsonl');new=json.loads((b/'camera/optics.jsonl').read_text().splitlines()[0])
    assert orig['clock']==new['clock']and orig['evidence']==new['evidence']
    assert orig['compatible']and new['prior'] and new['clear'] and not new['compatible']
    old=d0['regrasp'][-1];after=table(b/'trace.csv.regrasp')[0];assert old==dict(after,views='1',release='1')
    assert after['release']==after['views']=='0' and after['open']=='228'
    new_guard=table(b/'trace.csv.gap')[0];assert new_guard['reacquire']==new_guard['clear']=='1'
    o=dict(code=sha(Path(__file__)),plan=sha(v/'余隙/试验登记.json'),scored=False,failed=sha(v/'定心验证/地面/整程/A_L09.json'),
        first=a,steps=z-a,streams=out,photographs=photos,replay=new,decision_before=old,decision_after=after,gate=new_guard)
    (v/'余隙/前序一致.json').write_text(json.dumps(o,indent=1,allow_nan=False)+'\n')
    print(o['steps'],len(out),len(photos),old['release'],after['release'])
if __name__=='__main__':assert __debug__;check(*map(Path,sys.argv[1:3]))
