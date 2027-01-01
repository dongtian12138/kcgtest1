"""Compare unchanged hand poses on the compiled S5 geometry. Distances only.
No actuator commands or previously-computed force is imposed on a body.
For old contact j, use post-integration pose j-1. The first step has no such pose.
"""
import argparse,csv,json,math,tempfile,ctypes as ct,hashlib,subprocess
from pathlib import Path
import numpy as np,mujoco as mj
root=Path(__file__).resolve().parents[1];raw=root/'验证/抓持/原始量'
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def compile_gauge(path):
    src=path/'measure.cpp'
    src.write_text(r'''#include <mujoco/mujoco.h>
#include <algorithm>
extern "C" void measure(mjModel*m,mjData*d,const double* poses,const int* blocks,const int*pairs,int n,double*out){
    int last=-1;
    for(int i=0;i<n;++i){
        int row=blocks[i]-2;
        if(row!=last){
            mju_copy(d->qpos,poses+m->nq*row,m->nq);
            mj_fwdPosition(m,d);
            last=row;
        }
        int a=pairs[2*i],b=pairs[2*i+1];
        // Full per-pose collision preserves the actual engine broad phase.
        // Test closest distance in both orders as an independent query.
        int unique=0;double actual=1.e3;
        for(int j=0;j<d->ncon;j++){
            const auto&c=d->contact[j];
            if((c.geom[0]==a&&c.geom[1]==b)||(c.geom[0]==b&&c.geom[1]==a)){
                actual=std::min(actual,c.dist);++unique;
            }
        }
        double p[6];
        out[7*i]=mj_geomDistance(m,d,a,b,2.,p);
        out[7*i+1]=mj_geomDistance(m,d,b,a,2.,p);
        out[7*i+2]=actual;out[7*i+3]=unique;
        out[7*i+4]=d->ncon;out[7*i+5]=0.;
        for(int j=0;j<d->ncon;j++){
            const auto&c=d->contact[j];
            if(m->geom_bodyid[c.geom[0]]==26||m->geom_bodyid[c.geom[1]]==26)
               out[7*i+5]=std::min(out[7*i+5],c.dist);
        }
    }
}
''')
    sdk=Path(mj.__file__).resolve().parent;dll=path/'check.so'
    subprocess.run(['g++','-O2','-std=c++17','-fPIC','-shared',src,'-I'+str(sdk/'include'),sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',dll],check=True)
    func=ct.CDLL(str(dll)).measure
    func.restype=None;func.argtypes=[ct.c_void_p]*5+[ct.c_int,ct.c_void_p]
    return func
def exact(m,d,pose,g1,g2):
 # Distances to the Minkowski difference of the two discrete convex solids.
 from scipy.spatial import ConvexHull
 import igl
 d.qpos[:]=pose;mj.mj_fwdPosition(m,d)
 def verts(g):
    s=m.geom_dataid[g];i=m.mesh_vertadr[s]
    return m.mesh_vert[i:i+m.mesh_vertnum[s]].astype(float)@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
 a,b=verts(g1),verts(g2)
 dif=(a[:,None,:]-b[None,:,:]).reshape(-1,3)
 h=ConvexHull(dif)
 dist=igl.point_mesh_squared_distance(np.zeros((1,3)),np.ascontiguousarray(dif),np.ascontiguousarray(h.simplices,dtype=np.int64))[0][0]
 return float(math.copysign(math.sqrt(dist),max(h.equations[:,3])))
def run(m,func,k,output):
 q=raw/f'{k}_位姿.npz';meta=read(q.with_suffix('.json'));assert sha(q)==meta['input']
 z=np.load(q,allow_pickle=False);old=np.load(raw/f'{k}.npz',allow_pickle=False)
 j=z['old_step'];good=j>1;ix=np.ascontiguousarray(j[good],np.int32)
 geom=np.zeros(int(z['old_ids'].max())+1,np.int32)-1
 for i,name in meta['labels'].items():geom[int(i)]=m.geom(name).id
 ids=np.ascontiguousarray(geom[z['old_ids'][good]],np.int32)
 assert min(ix)>=2 and max(ix)<=len(z['tq']) and ids.min()>=0 and (m.geom_bodyid[ids[:,1]]==m.body('ring').id).all()
 d=mj.MjData(m);poses=np.ascontiguousarray(z['tq'][:,1:],float)
 measured=old['surface'];assert np.array_equal(measured[:,0],j) and poses.shape[1]==m.nq
 shift=read(root/'装配/C/model_provenance.json')['half_mm']-meta['old_half'];assert abs(shift-.025)<1e-12
 poses[:,28]+=shift
 arr=np.zeros((len(ix),7))
 func(m._address,d._address,poses.ctypes.data,ix.ctypes.data,ids.ctypes.data,len(ix),arr.ctypes.data)
 before=z['old_gap'][good];query=arr[:,0];w=measured[good,4];active=arr[:,3]>0
 # Resolve every impermissible pair-order disagreement with a separate convex-hull calculation.
 raw_contact=np.where(active,arr[:,2],np.maximum(query,arr[:,1]))
 after=raw_contact.copy()
 pin=[]
 for i in np.flatnonzero(abs(query-arr[:,1])>.001):
    a,b=ids[i];answer=exact(m,d,poses[ix[i]-2],a,b)
    pin.append(dict(step=int(ix[i]),tip=m.geom(a).name,nut=m.geom(b).name,
       first_order_mm=query[i],reversed_mm=arr[i,1],engine_contact_mm=arr[i,2]if active[i]else None,
       separate_convex_hull_mm=answer,original_mm=before[i]))
    after[i]=answer
 dz=after-before;assert min(arr[:,5])>-.5
 assert len(pin)<100
 
 assert np.isfinite(arr).all()
 # Independent MuJoCo position stage from all bodies at regular steps and at the worst witness.
 ids2=np.unique(np.r_[np.linspace(0,len(ix)-1,16).astype(int),np.argmax(abs(dz)),np.argmax(w)])
 check=[]
 for i in ids2:
    d.qpos[:]=poses[ix[i]-2];mj.mj_fwdPosition(m,d)
    a,b=ids[i];qf=np.zeros(6);signed=mj.mj_geomDistance(m,d,a,b,2.,qf)
    check.append(abs(signed-query[i]))
 assert max(check)<1.e-7
 output.append(dict(action=k,summary_only=True,order_sensitive=pin,auto_active=int(active.sum()),
    active_normal_fraction=w[active].sum()/w.sum(),deepest_automatic_mm=min(arr[:,5]),outside_count=int((~active).sum()),first_rows_excluded=int(np.sum(~good)),checked_pairs=len(ix),
    steps_with_archived_pairs=len(np.unique(ix)),contacts_at_negative_gap=int(np.sum(after<=0)),gap_p95_abs_mm=np.quantile(abs(dz),.95),
    max_abs_error_mm=np.max(abs(dz)),positive_clearance_max_mm=max(0.,float(after.max())),normal_weighted_abs_error_mm=np.average(abs(dz),weights=w),
    fraction_historical_impulse_nonpositive_gap=w[after<=0].sum()/w.sum(),positions_rechecked=len(check),direct_error_mm=max(check),rebase_mm=shift))
 print(output[-1],flush=True)
 if np.any(after>0.):print('small openings',np.min(before[after>0]),np.max(after))
 return np.column_stack([ix,ids,before,after,w,query,arr[:,1],np.where(active,arr[:,2],np.nan),arr[:,3],arr[:,5]])
def main(dest):
 assert mj.__version__=='3.3.7'
 p=root/'装配/C/data/grasp.xml';m=mj.MjModel.from_xml_path(str(p));rows=[]
 dest.mkdir(exist_ok=True,parents=True)
 with tempfile.TemporaryDirectory()as tmp:
    fn=compile_gauge(Path(tmp))
    for k in (118,103):
        data=run(m,fn,k,rows)
        np.savez_compressed(dest/f'{k}_原位复查.npz',columns=['step','finger_geom','nut_geom','archived_gap_mm','S5_gap_mm','archived_N','distance_ab','distance_ba','active_gap_mm_or_NaN','multiplicity','min_ring_active_gap_mm'],values=data)
 obj=dict(version=mj.__version__,geometry=sha(p),summary=rows,scope='Re-evaluate only previously active geometric pairs with all archived joint positions, not the dynamic state, force or controls. Previously absent pairs are outside this comparison.')
 (dest/'旧姿态复核.json').write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False,indent=2,default=float)+'\n')
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True)
 main(p.parse_args().dest)
