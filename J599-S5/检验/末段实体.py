"""End-of-turn checks against the finite tessellated surfaces. Only the
released, rigid metal geometry is examined. Independent of the guide proxy."""
from pathlib import Path
import math,sys,csv,hashlib,json,argparse
import numpy as np
from scipy.spatial.transform import Rotation as R
import fcl
root=Path(__file__).resolve().parents[1];V=root/'验证'
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def load():
 m=np.load(root/'模型/表面/J599_contact.npz',allow_pickle=False);objs={}
 for name in ('nut','core','socket'):
    g=fcl.BVHModel();vs=np.require(m[name+'_v'],np.float64,requirements=['C']);fs=np.require(m[name+'_f'],np.int32,requirements=['C'])
    g.beginModel(len(fs),len(vs));g.addSubModel(vs,fs);g.endModel()
    objs[name]=g
 return objs
def test(obj,z):
 # No signed distance shortcut. FCL BVH triangle intersections detect
 # whether a surface gap estimate may be used at each witness.
 x={};C=R.from_quat(z[[80,81,82,79]]).as_matrix();T=np.array([z[77],z[78],-z[1]])
 R0=R.from_rotvec([0.,0.,-z[20]]).as_matrix();f=obj['socket']
 base=fcl.CollisionObject(f)
 for k in ['nut','core']:
    A,offset=(C@R0,T+z[2]*C[:,2])if k=='nut'else (C,T)
    other=fcl.CollisionObject(obj[k],fcl.Transform(A,offset))
    hit=fcl.collide(base,other,fcl.CollisionRequest(num_max_contacts=1),fcl.CollisionResult())
    x[k+'_triangle_hit']=int(hit>0)
    x[k+'_gap_mm']=None if hit else fcl.distance(base,other,fcl.DistanceRequest(enable_signed_distance=False),fcl.DistanceResult())
 return x
def main(k,hz,dest):
 objs=load();k0=k+'_'+str(hz)
 path=V/'退出'/(k0+'_原驱动.npz')
 source=V/'三维'/(k0+'.npz')
 a=np.load(source,allow_pickle=False)['trace']
 if not path.is_file():
    assert a[-1,1]>0.
    path=V/'退出'/(k0+'_续拔.npz')
 data=np.load(path,allow_pickle=False)['trace']
 t0=a[-1,0];z=np.vstack((a[-1],data));ix=np.unique(np.r_[0,1,np.arange(0,min(len(z),round(.03*hz)),max(1,hz//1000)),
        np.arange(round(.03*hz),len(z),round(.01*hz)),len(z)-1])
 rows=[]
 for j in ix:
    y=z[j]
    bound=max(-y[1]-24*math.sin(y[18]),y[17]-math.hypot(24.,31.)-math.hypot(23.,23.))
    r=dict(step_tail=int(j),after_datum_s=y[0]-t0,t_s=y[0],D_mm=y[1],tilt_deg=np.degrees(y[18]),offset_mm=y[17],
           guide_N=y[19],thread_N=y[6],sufficient_separation_mm=bound)
    r.update(test(objs,y))
    if bound>.0001:assert not r['nut_triangle_hit'] and not r['core_triangle_hit']
    rows.append(r)
 dest.mkdir(exist_ok=True,parents=True)
 with (dest/f'{k0}_末段表面.csv').open('w',encoding='utf-8-sig',newline='')as fp:
    w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summ=dict(variant=k,hz=hz,n=len(rows),initial=rows[0],last=rows[-1],base_sha=sha(source),extension_sha=sha(path),script=sha(Path(__file__)))
 for group in ['core','nut']:
    events=[t for t in rows if t[group+'_triangle_hit']]
    summ[group+'_hits']=len(events);summ[group+'_first']=events[0]['after_datum_s'] if events else None
    summ[group+'_last']=events[-1]['after_datum_s'] if events else None
 (dest/f'{k0}_末段表面.json').write_text(json.dumps(summ,indent=2,ensure_ascii=False,allow_nan=False,default=float)+'\n')
 print(k0,len(rows),'core',summ['core_hits'],'nut',summ['nut_hits'],flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('k',choices=list('ABC'));p.add_argument('--hz',type=int,default=7680);p.add_argument('--dest',type=Path,required=True)
 q=p.parse_args();main(q.k,q.hz,q.dest)
