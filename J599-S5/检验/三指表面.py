"""Read assembled MuJoCo assets, not geometry expected by the XML generator.
Static witness checks only. Does not instantiate or command a robot trajectory."""
from pathlib import Path
import math,hashlib,argparse,json,csv
import numpy as np
import mujoco as mj
from scipy.spatial import ConvexHull
from scipy.signal import find_peaks
from trimesh import Trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector
root=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,o):p.write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False,default=float)+'\n')
def table(p,q):
 with p.open('w',encoding='utf-8-sig',newline='')as h:
    w=csv.DictWriter(h,fieldnames=q[0].keys());w.writeheader();w.writerows(q)
def mat(u):
 a=np.empty(9);mj.mju_quat2Mat(a,u);return a.reshape(3,3)
def inertia(b,mm,flip,x=0.):
 v=mat(b.iquat);A=flip@v@np.diag(b.inertia)@v.T@flip.T
 com=flip@b.ipos-[0.,0.,x];orig=np.array(mm['I_com_kg_mm2'])
 err=dict(mass_g=b.mass[0]*1e3,mass_error_g=abs(b.mass[0]*1e3-mm['mass_g']),
          com_error_mm=np.max(abs(com-mm['com_mm'])),Izz=A[2,2],max_tensor_error_kg_mm2=abs(A-orig).max(),relative_tensor=np.linalg.norm(A-orig)/np.linalg.norm(orig))
 return err
def angles(n,shift=.017):
 a=np.radians(np.arange(n)*360/n+shift)
 return np.column_stack((np.cos(a),np.sin(a),np.zeros(n)))
def outside(mesh,vs,heights):
 e=RayMeshIntersector(mesh)
 org=np.tile(vs,(len(heights),1))*27.;org[:,2]=np.repeat(heights,len(vs))
 u=-np.tile(vs,(len(heights),1));loc,ix,_=e.intersects_location(org,u,multiple_hits=False)
 assert len(np.unique(ix))==len(org),'missed ray'
 pp=np.zeros_like(org);pp[ix]=loc
 return np.einsum('ij,ij->i',pp,-u).reshape(len(heights),len(vs))
def mesh_from_mj(m,d,ids):
 pieces=[];b=m.body('instrumented_tool').id;O=d.xpos[b];R=d.xmat[b].reshape(3,3)
 for j in ids:
    k=m.geom_dataid[j];start=m.mesh_vertadr[k];n=m.mesh_vertnum[k]
    v=(m.mesh_vert[start:start+n].astype(float)@d.geom_xmat[j].reshape(3,3).T+(d.geom_xpos[j]-O))@R
    hull=ConvexHull(v);pieces.append((v,hull.simplices))
 v,f=[],[];offset=0
 for p,g in pieces:v.append(p);f.append(g+offset);offset+=len(p)
 return Trimesh(np.concatenate(v),np.concatenate(f),process=False)
def arc_count(r,baseline):
 u=np.r_[r,r,r]
 p,q=find_peaks(-u,prominence=.12,distance=7)
 cnt=(p>=len(r))&(p<2*len(r))
 return int(np.sum(cnt&(baseline-u[p]>.9))),int(np.sum(cnt&(baseline-u[p]<=.9)))
def measured(v,f,p):
 import igl
 e,_,q=igl.point_mesh_squared_distance(np.ascontiguousarray(p,dtype='float64'),np.ascontiguousarray(v,dtype='float64'),np.ascontiguousarray(f,dtype='int64'))
 return np.sqrt(np.maximum(0.,e)),q
def all_rays(out,assembled):
 c=np.load(root/'模型/表面/J599_contact.npz',allow_pickle=False);vs=angles(7200)
 hs=[3.2,7.9,10.,12.,14.5,15.7,16.8,18.6,20.2,22.05,22.62,23.4]
 calc=outside(assembled,vs,hs);ref=np.row_stack([outside(Trimesh(c[k+'_v'],c[k+'_f'],process=False),vs,section)for k,section in [('nut',hs[:10]),('rear_collar',hs[10:])]])
 def points(r):
    points=(r[:,:,None]*vs[None,:,:])
    points[:,:,2]=np.array(hs)[:,None]
    return points.reshape(-1,3)
 ac,bc=points(ref),points(calc)
 d1,q1=measured(assembled.vertices,assembled.faces,ac)
 n=len(vs)*10
 d2a,q2a=measured(c['nut_v'],c['nut_f'],bc[:n])
 d2b,q2b=measured(c['rear_collar_v'],c['rear_collar_f'],bc[n:])
 d2=np.concatenate((d2a,d2b));q2=np.row_stack((q2a,q2b))
 worst=[]
 for j in np.flatnonzero(abs(calc-ref).ravel()>.02):
    i,y=divmod(j,len(vs))
    worst.append(dict(station_mm=hs[i],angle_deg=y*.05+.017,cad_mm=ref[i,y],compiled_mm=calc[i,y],delta_mm=calc[i,y]-ref[i,y],
        cad_to_proxy_mm=d1[j],proxy_to_cad_mm=d2[j],proxy_near_cad_x_mm=q2[j,0],proxy_near_cad_y_mm=q2[j,1],proxy_near_cad_z_mm=q2[j,2]))
 if worst:table(out/'槽边逐点.csv',worst)
 d1=d1.reshape(ref.shape);d2=d2.reshape(calc.shape)
 rows=[]
 for i,(h,a,b) in enumerate(zip(hs,ref,calc)):
    delta=b-a
    rows.append(dict(station_mm=h,directions=len(vs),cad_min_mm=a.min(),cad_max_mm=a.max(),proxy_min_mm=b.min(),proxy_max_mm=b.max(),mean_abs_error_mm=np.abs(delta).mean(),p95_abs_mm=np.percentile(abs(delta),95.),p99_abs_mm=np.percentile(abs(delta),99.),worst_mm=max(abs(delta)),peak_signed_mm=delta[abs(delta).argmax()],angle_deg=.017+.05*abs(delta).argmax(),frac_above_20um=np.mean(abs(delta)>.02)))
    rows[-1].update(cad_to_proxy_max_mm=max(d1[i]),proxy_to_cad_max_mm=max(d2[i]),cad_to_proxy_p95_mm=np.percentile(d1[i],95),proxy_to_cad_p95_mm=np.percentile(d2[i],95))
 for k in [1,2,3,4,5]:
    rows[k]['grooves_cad']=arc_count(ref[k],24.);rows[k]['grooves_proxy']=arc_count(calc[k],24.)
    assert rows[k]['grooves_cad']==rows[k]['grooves_proxy']==(8,120)
 keys={k:None for x in rows for k in x}
 table(out/'截面逐项.csv',[keys|row for row in rows])
 np.savez_compressed(out/'截面射线.npz',cad=ref,compiled=calc,nearest_on_proxy_mm=d1,nearest_on_surface_mm=d2,angles_deg=.017+np.arange(len(vs))*.05,station_mm=hs)
 return rows
def run(k,out):
 d=root/'装配'/k;spec=read(root/'模型/spec.json')
 from 空间边界 import verify
 meta=verify(k)['model']
 for file,entry in meta['diff'].items():assert entry['output']==sha(d/file),file
 m=mj.MjModel.from_xml_path(str(d/'data/grasp.xml'));q=mj.MjData(m)
 assert not mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,'m3_cap')>=0
 assert m.nuserdata==1016 and m.nq==30 and m.nv==29
 stat=m.body('instrumented_tool');spin=m.body('ring')
 g=m.joint('play');assert not g.limited[0] and not m.joint('spin').limited[0]
 assert g.qposadr[0]==28 and m.joint('spin').qposadr[0]==29
 half=spec['shell']['ring_free_travel']*.5
 assert np.max(abs(g.range-[-half,half]))<1e-12 and m.nuserdata==meta['solver']['nuserdata']
 J=read(root/'模型/mass.json')['cad'];F=np.diag([-1.,1.,-1.])
 mcore=inertia(stat,J['plug_full'if k=='C'else'plug'],np.eye(3))
 mring=inertia(spin,J['ring'],F,half)
 names=[m.geom(j).name for j in range(m.ngeom)]
 ring=np.flatnonzero(m.geom_bodyid==spin.id);collar=[j for j in ring if names[j].startswith('rear_collar_')]
 grippers=[[i for i,y in enumerate(names) if y.startswith(f'f{g}_') and m.geom_contype[i]&2] for g in (1,2,3)]
 ids=sum(grippers,[]);assert min(map(len,grippers))>0 and len(collar)==28 and len(ring)==424
 assert all(m.geom_condim[j]==3 and m.geom_friction[j,0]==spec['mechanics']['mu_pad_nominal'] for j in [*ring,*ids])
 masks=(m.geom_contype[ids,None]&m.geom_conaffinity[None,ring])|(m.geom_conaffinity[ids,None]&m.geom_contype[None,ring])
 assert np.all(masks>0) and m.geom_priority[ids].max()==m.geom_priority[ring].max()
 # Set actual free-joint quaternion off-axis as well as rotation/translation.
 q.qpos[21:24]=[257.,-130.,81.]
 h=np.array([.800,.104,-.428,.287]);q.qpos[24:28]=h/np.linalg.norm(h)
 q.qpos[28]=half;q.qpos[29]=0.;mj.mj_fwdPosition(m,q)
 def ringpose():
    R=q.xmat[stat.id].reshape(3,3)
    return (q.geom_xpos[ring]-q.xpos[stat.id])@R,np.einsum('ij,njk->nik',R.T,q.geom_xmat[ring].reshape(-1,3,3))
 positions,rotations=ringpose()
 table_rows=all_rays(out,mesh_from_mj(m,q,ring)) if k=='A' else None
 errors=[]
 for angle in [0.,38.,105.,195.,285.,365.,-60.]:
    r=np.radians(angle);ca,sa=np.cos(r),np.sin(r);R=np.array([[ca,sa,0.],[-sa,ca,0.],[0.,0.,1.]])
    for x in [0.,.5,1.05]:
        q.qpos[28]=half-x;q.qpos[29]=r;mj.mj_fwdPosition(m,q)
        p,t=ringpose();dp=abs(p-(positions@R.T+[0.,0.,x])).max()
        dr=abs(t-np.einsum('ij,njk->nik',R,rotations)).max()
        errors.append([dp,dr])
 a=np.max(errors,axis=0)
 assert max(a)<1.e-9
 assert max(mcore['relative_tensor'],mring['relative_tensor'])<1.e-6
 assert max(mcore['mass_error_g'],mring['mass_error_g'])<1.e-8
 assert max(mcore['com_error_mm'],mring['com_error_mm'])<1.e-7
 info=dict(config=k,model=sha(d/'data/grasp.xml'),sleeve=mring,core=mcore,poses=len(errors),max_position_error_mm=a[0],max_matrix_error=a[1],compiled_grip_patches=len(ring)-len(collar),compiled_collar_patches=len(collar),finger_candidates=[len(l)for l in grippers],finger_pad_candidates=[sum('_tip_pad_'in names[i]for i in l) for l in grippers],possible_pairs=int(np.count_nonzero(masks)),condim=3,sliding_mu=spec['mechanics']['mu_pad_nominal'],double_limit=False,thumb_rule='Permission masks only. A true contact needs geometric overlap, solver activation and load. No artificial rolling or torsional rows.')
 print(k,str(info)[:455],flush=True)
 if table_rows:
    for y in table_rows:print('section',y['station_mm'],round(y['p95_abs_mm'],5),round(y['worst_mm'],5),y.get('grooves_cad'),y.get('grooves_proxy'),flush=True)
 return info
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);out=p.parse_args().dest;out.mkdir(exist_ok=True,parents=True)
 tests=[run(k,out)for k in 'ABC']
 write(out/'装配表面.json',tests)
