"""Match deployed hand surfaces to the local HandKit and test rib envelopes.
No owner's STEP or photographed data is exported, only distances and digests.
"""
import argparse,sys,numpy as np,mujoco as mj,hashlib,json,zipfile,csv
from pathlib import Path
from scipy.spatial import ConvexHull
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def raster(v,t,Y,Z):
    # Orthographic rays in the original part frame. Min x is the pad front.
    tri=v[t];a=tri[:,0];b=tri[:,1]-a;c=tri[:,2]-a
    lo=tri.min(1);hi=tri.max(1);det=b[:,1]*c[:,2]-b[:,2]*c[:,1]
    iy=np.searchsorted(Y,lo[:,1]);ky=np.searchsorted(Y,hi[:,1],'right')
    iz=np.searchsorted(Z,lo[:,2]);kz=np.searchsorted(Z,hi[:,2],'right')
    n=(ky-iy)*(kz-iz);n[abs(det)<1.e-14]=0
    ix=np.repeat(np.arange(len(a)),n)
    j=np.arange(len(ix))-np.repeat(np.cumsum(n)-n,n)
    i=iy[ix]+j//(kz-iz)[ix];k=iz[ix]+j%(kz-iz)[ix]
    y=Y[i]-a[ix,1];z=Z[k]-a[ix,2]
    u=(y*c[ix,2]-z*c[ix,1])/det[ix];w=(b[ix,1]*z-b[ix,2]*y)/det[ix]
    valid=(u>=-1.e-9)&(w>=-1.e-9)&(u+w<=1.+1.e-9)
    depth=a[ix,0]+u*b[ix,0]+w*c[ix,0]
    answer=np.full((len(Y),len(Z)),np.inf)
    np.minimum.at(answer,(i[valid],k[valid]),depth[valid])
    return answer
def measure(directory,models,dest):
    package=directory/'原始资料/KCG_HandKit_Ubuntu2404.zip'
    source=read(directory/'核验/原包.json');original=sha(package)
    assert original==source['原件和副本SHA256']
    parts={}
    with zipfile.ZipFile(package)as z:
        for key,group in [('p0059','指垫'),('p0062','端部')]:
            item,=[f for f in z.namelist()if '/parts/'+key+'_'in f and f.endswith('.step')]
            with np.load(directory/'审查'/(group+'原面.npz'),allow_pickle=False)as mesh:
                assert hashlib.sha256(z.read(item)).hexdigest()==str(mesh['source'])
                parts[key]=(mesh['v'],mesh['t'],str(mesh['source']),float(mesh['volume']))
    # One set of CAD samples for all three fingers. Avoid exact edge rays.
    Y=52.+(np.arange(80)+.5)*.19
    Z=-10.+(np.arange(400)+.5)*.05
    truth=raster(*parts['p0059'][:2],Y,Z)
    data=[];rays=[];reference={}
    for b in models:
        spec=read(b/'model_provenance.json');v=spec['target']
        assert spec['source_nq']==30 and spec['control_unchanged']and spec['metal_pairs']==128
        kit=read(b/'data/kit.json')
        m=mj.MjModel.from_xml_path(str(b/'data/grasp.xml'))
        assert m.ngeom==spec['solver']['ngeom']and m.nq==30
        with np.load(b/'data/surfaces.npz',allow_pickle=False)as obj:
            for finger,link in enumerate(['f1Link3','f2Link2','f3Link3'],1):
                pts=obj['finger_'+link+'_v'];faces=obj['finger_'+link+'_f'];cursor=len(faces)
                metadata=next(p for p in kit['links']if p[0]==link)
                assert m.body(link).id==metadata[1] and metadata[2]==f'f{4-finger}_tip'
                for part,(x,t,h,volume)in parts.items():
                    cursor-=len(t)
                    X=x[t].reshape(-1,3);A=pts[faces[cursor:cursor+len(t)]].reshape(-1,3)
                    x0=X.mean(0);y0=A.mean(0)
                    U,_,Vt=np.linalg.svd((X-x0).T@(A-y0));R=U@Vt;origin=y0-x0@R
                    error=np.linalg.norm(X@R+origin-A,axis=1)
                    assert np.max(error)<1.e-7 and np.linalg.det(R)>.99999999
                    data.append(dict(model=v,sim_digit=finger,hand_digit=4-finger,part=part,
                          vertices=len(x),faces=len(t),max_rigid_error_mm=float(error.max()),step_sha=h,volume_mm3=volume))
                    if part!='p0059':continue
                    names=[k for k in kit['shapes']if k.startswith(f'f{finger}_f{4-finger}_tip_pad_')]
                    assert len(names)==13
                    skin=np.full_like(truth,np.inf);verts=[];hulls=[]
                    triangles=[]
                    for name in names:
                        g=m.geom(name);assert g.bodyid[0]==metadata[1]
                        idx=g.dataid[0];pos=m.mesh_vertadr[idx]
                        points=m.mesh_vert[pos:pos+m.mesh_vertnum[idx]].astype(float)
                        mat=np.zeros(9);mj.mju_quat2Mat(mat,g.quat)
                        local=(points@mat.reshape(3,3).T+g.pos-origin)@R.T
                        hull=ConvexHull(local)
                        skin=np.minimum(skin,raster(local,hull.simplices,Y,Z))
                        triangles.append(len(hull.simplices))
                        hulls.append(hull.simplices+sum(len(sub)for sub in verts));verts.append(local)
                    visible=np.isfinite(truth)&np.isfinite(skin)
                    delta=np.zeros_like(truth);delta[visible]=(truth[visible]-skin[visible])*1000.
                    if finger==1 and not reference:
                        import igl
                        ii,kk=np.where(visible)
                        V=np.vstack(verts).astype(float);F=np.vstack(hulls).astype(np.int32)
                        reference_xyz=np.c_[truth[ii,kk],Y[ii],Z[kk]];actual_xyz=np.c_[skin[ii,kk],Y[ii],Z[kk]]
                        def distance(A,M,T):
                            return np.sqrt(igl.point_mesh_squared_distance(np.ascontiguousarray(A,float),np.ascontiguousarray(M,float),np.ascontiguousarray(T,np.int32))[0])
                        nearest=distance(reference_xyz,V,F)
                        reverse=distance(actual_xyz,x,t)
                        order=np.argsort(-abs(delta[visible]))
                        records=[]
                        for i in sorted(set(order[:24]) | set(np.argsort(-nearest)[:12]) | set(np.argsort(-reverse)[:12])):
                            records.append(dict(y_mm=Y[ii[i]],z_mm=Z[kk[i]],reference_x_mm=reference_xyz[i,0],actual_x_mm=actual_xyz[i,0],
                             ray_difference_um=delta[visible][i],reference_to_active_um=1000*nearest[i],active_to_reference_um=1000*reverse[i]))
                        extra=np.argwhere(np.isfinite(truth)!=np.isfinite(skin))
                        summary=dict(Ncommon=int(len(ii)),Nextra=int(len(extra)),only_one_surface=[
                         dict(y_mm=Y[i],z_mm=Z[j],reference=bool(np.isfinite(truth[i,j])),active=bool(np.isfinite(skin[i,j])))for i,j in extra],
                         max_ray=records,reference_to_active_um=np.percentile(nearest*1000,[50,95,100]).tolist(),
                         active_to_reference_um=np.percentile(reverse*1000,[50,95,100]).tolist())
                        print('surface comparison',summary['reference_to_active_um'],summary['active_to_reference_um'],summary['only_one_surface'])
                    # Retain bins near the ridge centre, floor and sloping sides
                    # without assigning the skin plane to an observed load.
                    for label,mask in [('all',np.ones(len(Z),bool)),('crown',abs(Z%2.-1.)<.15),
                                      ('valley',abs(Z%2.-1.)>.85),('slope',(abs(Z%2.-1.)<.75)&(abs(Z%2.-1.)>.25))]:
                        valid=visible&mask[None];d=delta[valid]
                        p=np.percentile(abs(d),[50,95,100]);missing=np.sum((np.isfinite(truth)^np.isfinite(skin))&mask[None])
                        rays.append(dict(model=v,sim_digit=finger,hand_digit=4-finger,part=part,region=label,N=len(d),one_surface_only=int(missing),
                            median_um=p[0],p95_um=p[1],max_um=p[2],outward_um=d.max(),inward_um=-d.min(),patches=len(names)))
                    reference[v]=dict(model=sha(b/'model_provenance.json'),assembly=kit['sourceSHA'],hand_mass_kg=kit['mass'],kinematics=sha(b/'data/kit.json'))
                    print(v,finger,rays[-4]['N'],[(v['region'],round(v['p95_um'],3),round(v['max_um'],3))for v in rays[-4:]],flush=True)
    dest.mkdir(parents=True,exist_ok=True)
    for filename,rows in [('零件定位.csv',data),('指垫轮廓.csv',rays)]:
        with (dest/filename).open('w',encoding='utf-8-sig')as f:
            y=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');y.writeheader();y.writerows(rows)
    (dest/'局部偏离.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (dest/'零件来源.json').write_text(json.dumps(dict(archive=original,models=reference,
        grid_y=[Y[0],Y[-1],.19],grid_z=[Z[0],Z[-1],.05],per_pad=truth.size),indent=2)+'\n')
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires Python without -O')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('K',type=Path);p.add_argument('models',type=Path,nargs='+')
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[2]/'验证/平衡/传动与线束/零件')
    a=p.parse_args();measure(a.K,a.models,a.out)
