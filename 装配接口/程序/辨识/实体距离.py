"""Independent STEP distance at selected high-load or suspect surface states.
Only distances and part digests leave the local hardware project.
"""
from pathlib import Path
import os,tempfile,sys,argparse,zipfile,json,subprocess as sp,hashlib
import numpy as np,mujoco as mj
from 整程 import read,sha,base
sys.path.insert(0,str(base))
from 接口几何 import Model
def prepare(kit,model,trial,site,v):
    # Use the bolted relationships derived from the OEM assembly. Two
    # unrelated assigned parts must give the same registration of a finger.
    raw=kit/'原始资料/KCG_HandKit_Ubuntu2404.zip'
    assert sha(raw)==read(kit/'核验/原包.json')['原件和副本SHA256']
    dst={};local={}
    with zipfile.ZipFile(raw)as z:
        table=json.loads(z.read('HandKit/data/instances.json'))
        for key,n in [('p0059','指垫'),('p0062','端部')]:
            f,=[f for f in z.namelist()if '/parts/'+key+'_'in f and f.endswith('.step')]
            with np.load(kit/'审查'/(n+'原面.npz'),allow_pickle=False)as d:
                assert hashlib.sha256(z.read(f)).hexdigest()==str(d['source'])
                local[key]=(d['v'],d['t'])
        for key in ('p0058','p0059','p0062'):
            f,=[x for x in z.namelist()if '/parts/'+key+'_'in x and x.endswith('.step')]
            p=site/(key+'.step');p.write_bytes(z.read(f));dst[key]=sha(p)
    names=['f1Link3','f2Link2','f3Link3']
    T=[]
    with np.load(model/'data/surfaces.npz',allow_pickle=False)as data:
        for i,name in enumerate(names):
            src={'f1Link3':'f3_tip','f2Link2':'f2_tip','f3Link3':'f1_tip'}[name]
            records={r['id']:np.array(r['T_W_from_part_mm'])for r in table if r['body']==src}
            V=data['finger_'+name+'_v'];F=data['finger_'+name+'_f'];cursor=len(F);found=[]
            for k,(u,t)in local.items():
                cursor-=len(t);X=u[t].reshape(-1,3);Y=V[F[cursor:cursor+len(t)]].reshape(-1,3)
                a=X.mean(0);b=Y.mean(0);U,_,Vt=np.linalg.svd((X-a).T@(Y-b))
                R=U@Vt;y=b-a@R;assert np.linalg.det(R)>.999999 and np.max(abs(X@R+y-Y))<1.e-7
                J=np.eye(4);J[:3,:3]=R.T;J[:3,3]=y;found.append(J@np.linalg.inv(records[k]))
            err=float(np.max(abs(found[0]-found[1])))
            assert err<1.e-6,err
            T.append((err,{k:found[0]@records[k]for k in dst}))
    z=Model.from_build(read(model/'model_provenance.json'))
    ring=next(row for row in read(z.model/'parts.json')if row['name']=='P26_coupling_ring')
    source=z.model/ring['file'];assert ring['xyz']==[[0,0,0]]
    dst['ring']=sha(source)
    m=mj.MjModel.from_binary_path(str(trial/'start/live.mjb'));d=mj.MjData(m)
    records=[];saved=read(v/'逐帧指面'/(trial.name+'.json'))
    assert saved['source']==sha(trial/'result.json')
    a=np.memmap(trial/'finish/trajectory.csv.poses','<f8','r').reshape(-1,31)
    loads=np.memmap(trial.with_name(trial.name+'-meter')/'2.f64','<f8','r').reshape(-1,22)
    assert len(a)==len(loads)
    def tf(b):
        p=np.eye(4);p[:3,:3]=d.body(b).xmat.reshape(3,3);p[:3,3]=d.body(b).xpos
        return p
    def capture(label,i,k):
        assert k>0
        d.qpos[:]=a[k-1,1:];mj.mj_fwdPosition(m,d)
        origin=tf('ring')@np.diag([-1.,1.,-1.,1.]);origin[:3,3]+=.5*origin[:3,2]
        line=np.linalg.inv(origin)@tf(names[i]);err,poses=T[i]
        hit=[]
        for c in d.contact:
            hs,ax=[m.geom_bodyid[j]for j in c.geom]
            if {m.body(names[i]).id,m.body('ring').id}=={hs,ax}:
                hit.append(dict(hand=m.geom(c.geom[0]if hs==m.body(names[i]).id else c.geom[1]).name,
                   proxy_mm=float(c.dist)))
        if not hit:return
        rec=dict(label=label,step=int(k),kit=3-i,registration_delta=err,time_s=loads[k,0],
              normal_N=loads[k,4+6*i],resultant_N=loads[k,7+6*i],contacts=hit,transforms={j:(line@P).tolist()for j,P in poses.items()})
        if not any((r['step'],r['kit'])==(rec['step'],rec['kit'])for r in records):records.append(rec)
    for t in saved['bands']:
        if t['phase']=='finish'and t['lower_mm']>.01 and t['target']=='ring':
            capture('surface',t['simulation_digit']-1,t['tick'])
    for i in range(3):capture('resultant',i,int(loads[:,7+6*i].argmax()))
    for i in range(3):capture('normal',i,int(loads[:,4+6*i].argmax()))
    (site/'input.json').write_text(json.dumps(dict(ring=str(source),poses=records)))
    return dict(evidence=saved['source'],case=trial.name,model=saved['model'],parts=dst,assembly_sha=sha(raw),
        reference=sha(v/'逐帧指面'/(trial.name+'.json')),script=sha(Path(__file__)))
def run(kit,model,trial,v,cq):
    with tempfile.TemporaryDirectory()as d:
        root=Path(d);meta=prepare(kit,model,trial,root,v)
        worker=Path(__file__).with_name('读实体.py');meta['worker']=sha(worker)
        sp.run([cq,'-Bu',str(worker),str(root)],check=True,env={k:z for k,z in os.environ.items()if k!='PYTHONPATH'})
        meta['rows']=read(root/'output.json')
    dest=v/'实物几何';dest.mkdir(exist_ok=True,parents=True)
    (dest/(trial.name+'.json')).write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('kit','model','trial','evidence'):a.add_argument(name,type=Path)
    a.add_argument('--cadquery',required=True);p=a.parse_args()
    run(p.kit,p.model.resolve(),p.trial.resolve(),p.evidence,p.cadquery)
