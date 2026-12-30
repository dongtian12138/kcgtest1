"""Optional B4 reference with the *same* 32 finger hulls by count.
All points come from the frozen B4 detailed distal triangle surfaces.
The more detailed KCG geometry is only used later for an independent test.
"""
from pathlib import Path
from collections import Counter
import argparse,json,sys,shutil,tempfile,hashlib,os,xml.etree.ElementTree as ET
import numpy as np,mujoco as mj
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
base=Path(__file__).resolve().parents[2]
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def components(v,t):
    # Components connected at the same CAD vertices. Welding is used
    # for labeling only, not to replace any surface coordinates.
    _,f=np.unique(v.round(5),axis=0,return_inverse=True)
    a=f[t.ravel()];b=f[np.roll(t,-1,axis=1).ravel()]
    n,z=connected_components(coo_matrix((np.ones(len(a)),(a,b))),directed=False)
    h=z[f[t[:,0]]]
    sets=[t[h==i]for i,_ in Counter(h).most_common()]
    assert n==4 and [len(x)for x in sets]==[11836,1076,640,640]
    return sets

def frames(v,t):
    # End cap is an L section. Locate its two orthogonal axes, the
    # finger-width centre plane and the known 20 degree pad angle.
    bulk,tip,*bolts=components(v,t)
    V=v[np.unique(tip.ravel())]
    H=V[ConvexHull(V[:,:2]).vertices,:2]
    u=np.roll(H,-1,axis=0)-H
    basis=np.stack((u,np.c_[-u[:,1],u[:,0]]),axis=-1)/np.linalg.norm(u,axis=1)[:,None,None]
    S=np.ptp(H@basis,axis=1)
    k=int(np.argmin(np.where(S[:,0]<S[:,1],S.prod(1),np.inf)))
    D=basis[k].copy()
    if D[0,0]>0:D=-D
    assert D[1,0]>0.
    C=np.eye(3);C[:2,:2]=D;C=C@np.diag([-1.,1.,-1.])
    a=V@C;O=.5*(a.max(0)+a.min(0))-np.array([2.5,3.5,0.])
    assert np.max(abs(np.ptp(a,axis=0)-[5.,7.,18.]))<2.e-5
    assert np.max((a-O)[:,:2].sum(1))<7.501
    theta=np.arctan2(D[1,0],D[0,0])-np.deg2rad(20.)
    R=Rotation.from_rotvec([0.,0.,theta]).as_matrix()
    c=np.array([0.,0.,np.round(.5*(V[:,2].min()+V[:,2].max()))])
    assert abs(c[2])==12.
    x=(v-c)@R
    assert abs(x[:,0].min()+16.5)<.01 and abs(x[:,1].max()-75.973)<.002
    return R,c,C,O,bulk,tip,bolts

def section(T,first,second,low=-np.inf,high=np.inf):
    # Exact extrema of clipped triangles, including vertices where a
    # second plane cuts the segment produced by the first plane.
    T=T[(T[:,:,1].min(1)<=second)&(T[:,:,1].max(1)>=first)&(T[:,:,2].min(1)<=high)&(T[:,:,2].max(1)>=low)]
    if len(T)==0:return np.empty((0,3))
    pts=[T.reshape(-1,3)];B=np.roll(T,-1,axis=1)
    for k,values in [(1,(first,second)),(2,(low,high))]:
        for e in values:
            if not np.isfinite(e):continue
            q=T[:,:,k]-e;d=B[:,:,k]-e
            cross=q*d<0.;p=T[cross];w=B[cross]
            pts.append(p+(q[cross]/(q[cross]-d[cross]))[:,None]*(w-p))
    if np.isfinite(low)or np.isfinite(high):
        p=T[:,0];b=T[:,1]-p;r=T[:,2]-p;N=np.cross(b,r)
        for y in (first,second):
            if not np.isfinite(y):continue
            for z in (low,high):
                if not np.isfinite(z):continue
                sel=np.flatnonzero(abs(N[:,0])>1.e-13)
                u=y-p[sel,1];s=z-p[sel,2]
                l=(u*r[sel,2]-s*r[sel,1])/N[sel,0];h=(s*b[sel,1]-u*b[sel,2])/N[sel,0]
                ok=(l>=-1.e-8)&(h>=-1.e-8)&(l+h<=1.+1.e-8)
                pts.append(p[sel[ok]]+b[sel[ok]]*l[ok,None]+r[sel[ok]]*h[ok,None])
    x=np.vstack(pts);eps=1.e-7
    return x[(x[:,1]>=first-eps)&(x[:,1]<=second+eps)&(x[:,2]>=low-eps)&(x[:,2]<=high+eps)]
def hull(q):
    x=np.unique(q.round(8),axis=0);h=ConvexHull(x)
    assert h.volume>1.e-5
    return x[h.vertices]
def links(v,t):
    R,c,C,O,bulk,tip,bolts=frames(v,t)
    # The original export concatenates a casting, a fully closed pad,
    # an insert, two bearings, the end cap and its screws. A pad and a
    # casting share seam vertices but no triangles. Keep them distinct.
    serial=t[7276:9860];raw=(v-c)@R;S=raw[serial]
    _,ids=np.unique(v,axis=0,return_inverse=True)
    tri=ids[serial];edges=np.stack((tri,np.roll(tri,-1,axis=1)),axis=-1).reshape(-1,2)
    assert np.array_equal(np.unique(edges,axis=0),np.unique(edges[:,::-1],axis=0))
    assert np.max(abs(S.min((0,1))-[-16.495,18.5,-10.]))<.001
    assert np.max(abs(S.max((0,1))-[-2.977,68.343,10.]))<.001
    assert len(np.intersect1d(tip.ravel(),t[11836:12912].ravel()))==tip.size
    body=raw[np.vstack([t[:7276],t[9860:11836]])]
    subs=[]
    def add(x):subs.append(hull(x)@R.T+c)
    for p,q in [(-16.,14.),(14.,40.),(40.,58.),(58.,71.)]:add(section(body,p,q))
    # Keep fastener heads from closing the hollow between cap and pad.
    add(raw[np.vstack(bolts)].reshape(-1,3))
    for p,q in [(18.,28.),(28.,38.)]:add(section(S,p,q))
    # The transverse relief is 2 mm on centre. A continuous valley skin
    # is accompanied by ten ridges at the odd millimetre positions.
    for p,q in [(38.,52.),(52.,71.)]:
        add(np.vstack([section(S,p,q,z-.24,z+.24)for z in range(-8,9,2)]))
        for z in range(-9,10,2):
            add(section(S,p,q,(-10.0001 if z==-9 else z-.75),(10.0001 if z==9 else z+.75)))
    # L-section end cap. Component frame (x,y,z) to section frame (z,x,y).
    H=((v@C-O)[tip])[:,:,[2,0,1]]
    for a,b,u,w in [(-.1,1.,-.1,7.1),(1.,5.1,-.1,1.2),(1.,5.1,1.2,7.1)]:
        U=hull(section(H,a,b,u,w))[:,[1,2,0]]
        subs.append((U+O)@C.T)
    assert len(subs)==32
    return subs,dict(pad_rotation=R.tolist(),pad_origin=c.tolist(),cap_rotation=C.tolist(),cap_origin=O.tolist(),
        counts=[len(g)for g in subs],local_z_sign=1 if c[2]>0 else -1)
def make(src,dest):
    src=src.resolve(strict=True);dest=dest.resolve()
    if dest.exists() or dest.is_relative_to(src)or dest.is_relative_to(base):raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(dest.parent).free<309*2**30:raise RuntimeError('reserve')
    meta=read(src/'model_provenance.json');assert meta['source_nq']==24 and 'geometry_indices'in meta
    assert 'refined_digits' not in meta
    p=src/'data/grasp.xml';v=src/'data/surfaces.npz'
    for name in ('data/grasp.xml','data/surfaces.npz'):assert sha(src/name)==meta['diff'][name]['output']
    doc=ET.parse(p);entries={}
    with np.load(v,allow_pickle=False)as kit:
        for label in ('f1Link3','f2Link2','f3Link3'):
            V=kit['finger_'+label+'_v'].astype(float);T=kit['finger_'+label+'_f'].astype('i')
            q,entries[label]=links(V,T)
            for j,P in enumerate(q):
                key=f'{label}_{j}';m=doc.find(f'.//mesh[@name="{key}"]')
                g=doc.find(f'.//geom[@name="{key}"]')
                assert g.attrib['mesh']==key and not set(g.attrib)&{'pos','quat'}
                assert not set(m.attrib)&{'scale','file'}
                m.set('vertex',' '.join('%.13g'%x for x in P.ravel()));m.attrib.pop('face',None)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work=Path(tmp)/'model';shutil.copytree(src,work,ignore=shutil.ignore_patterns('bin','*.so','__pycache__','*.log','*.pyc'))
        (work/'bin').mkdir(exist_ok=True);doc.write(work/'data/grasp.xml',encoding='utf8',xml_declaration=False)
        x,y=[mj.MjModel.from_xml_path(str(d/'data/grasp.xml'))for d in (src,work)]
        for field in ('ngeom','nq','nmesh','nbody','nv','nu','nsensordata','nsite'):assert getattr(x,field)==getattr(y,field)
        for field in ['body_mass','body_inertia','body_ipos','body_iquat','body_pos','body_quat','eq_data','dof_armature','dof_damping',
                      'geom_bodyid','geom_contype','geom_conaffinity','geom_solref','geom_solimp','geom_friction','actuator_gainprm','actuator_biasprm']:
            assert np.array_equal(getattr(x,field),getattr(y,field)),field
        changed=0
        for j in range(x.ngeom):
            assert x.geom(j).name==y.geom(j).name
            if any(x.geom(j).name.startswith(l+'_')for l in entries):changed+=1;continue
            for a in ('pos','quat','size','dataid'):assert np.array_equal(getattr(x.geom(j),a),getattr(y.geom(j),a))
        assert changed==96
        meta['refined_digits']=dict(source=sha(src/'model_provenance.json'),script=sha(Path(__file__)),surface=sha(v),count=changed,spec=entries,
              note='Only the vertices of existing distal hulls. Unmodified B4 masses, kinematics and controls.')
        meta['diff']['data/grasp.xml']['output']=sha(work/'data/grasp.xml')
        (work/'model_provenance.json').write_text(json.dumps(meta,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
        work.rename(dest)
    print(meta['target'],changed,[i['counts']for i in entries.values()][:1],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('do not disable checks')
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('src',type=Path);a.add_argument('dest',type=Path)
    u=a.parse_args();make(u.src,u.dest)
