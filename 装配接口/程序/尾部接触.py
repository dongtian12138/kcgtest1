"""Expose the accessory thread and 44 rear teeth to the hand.
Only M37x1 geometry is generated here. The 7.62-mm lead mating thread,
the motion planner, servo, cable and scoring remain with the input build.
"""
from pathlib import Path
from itertools import combinations
import sys,hashlib,numpy as np,json,math,argparse,shutil,tempfile,os,xml.etree.ElementTree as E
import mujoco as mj
from scipy.spatial import ConvexHull
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from 接口几何 import read,sha,Model
from 抓持 import barrel
pi=math.pi

def thread(z,div=24,fine=16):
    """Intersect the exact parametric tooth with an angular interval.
    Variables are unwrapped phase in turns, normalized radius, local z.
    Every original bound from the CAD sweep is affine in these variables.
    """
    S=z.S;L=S['rear_thread_length'];r=S['rear_root_r'];d=S['Rrear']-r
    pitch=S['rear_pitch'];assert pitch==1.
    z0=S['plug_length']-S['rear_land']-L
    q0=.25-(r-S['rear_pitch_r'])/math.sqrt(3.);dq=d/math.sqrt(3.)
    # z0+Z >= cap_start: hidden material is truncated at the stationary cap.
    low=0. if z.te else max(0.,z.L['retainer_top']-z0)
    rows=np.array([[0.,-1.,0.,0.],[0.,1.,0.,1.],
        [0.,.4,-1.,-.065],[0.,.53,1.,L-.07],
        [-pitch,dq,1.,q0],[pitch,dq,-1.,q0],[0.,0.,-1.,-low]])
    def corners(eq,dim):
        A=eq[:,:-1];b=eq[:,-1];idx=np.array(list(combinations(range(len(A)),dim)))
        idx=idx[abs(np.linalg.det(A[idx]))>1.e-12]
        X=np.linalg.solve(A[idx],b[idx][...,None])[:,:,0]
        return X[np.all(X@A.T<=b+1.e-9,axis=1)]
    pts=corners(rows,3);mn=pts[:,0].min();mx=pts[:,0].max()
    # Split at uniform phase, adding the exact transitions at both runouts.
    cuts=np.linspace(mn,mx,1+int(np.ceil((mx-mn)*div)))
    J=np.array(list(combinations(range(len(rows)),2)));H=rows[:,1:3]
    J=J[abs(np.linalg.det(H[J]))>1.e-13];inv=np.linalg.inv(H[J])
    for left,right in zip(cuts,cuts[1:]):
        t=np.unique(np.r_[np.linspace(left,right,fine+1),pts[(pts[:,0]>=left)&(pts[:,0]<=right),0]])
        beta=rows[:,3]-t[:,None]*rows[:,0]
        Y=np.einsum('kij,mkj->mki',inv,beta[:,J])
        fork,i=np.nonzero(np.all(Y@H.T<=beta[:,None,:]+1.e-9,axis=2))
        a,h=Y[fork,i].T
        rho=r+d*a;phi=2*pi*t[fork]
        yield np.c_[rho*np.cos(phi),rho*np.sin(phi),h+z0]

def crowns(z,res=14):
    # Two planar sides of each V cut. Intersect the exact planes at
    # both radii and add all break points where a face meets the flat end.
    S=z.S;R=S['rear_end_r'];L=S['plug_length'];N=S['rear_teeth']
    assert N==44
    h=pi/N;k=math.tan(math.radians(50.));low=L-.70
    for i in range(N):
        centre=.5*pi+i*2*h
        data=[]
        for r in [15.94/math.cos(h),R]:
            p=h-math.asin(.70*k/r)
            a=np.unique(np.r_[np.linspace(-h,h,res+1),-p,p])
            f=centre+a;end=np.minimum(low+r*np.sin(h-abs(a))/k,L)
            X=np.c_[r*np.cos(f),r*np.sin(f)]
            data.extend([np.c_[X,end],np.c_[X,end*0+low]])
        yield np.vstack(data)

def origin(z):
    S=z.S;L=S['plug_length'];E=L-S['rear_land'];start=E-S['rear_thread_length']
    root=S['rear_root_r'];R=S['rear_end_r']
    if z.te:
        q=np.linspace(0,pi/2,6)
        pts=[(21.6916+.0762*np.sin(a),19.0754+.0762*np.cos(a))for a in q]
        yield 'back_support',barrel([(20.9,19.1516),*pts],208)
        yield 'back_land',barrel([(21.7678,S['Rrear']),(start,S['Rrear'])],352)
    else:start=z.L['retainer_top']
    yield 'thread_bound',barrel([(start,root),(E,root)],384)
    yield 'back_relief',barrel([(E,root),(E+.04,R)],384)
    yield 'seat',barrel([(E+.04,R),(L-.70,R)],528)
    # Cable face behind the tooth annulus. The dielectric recess on
    # the unpinned specimen is not a metal contact at the longest tooth.
    if z.te:
        yield 'end',barrel([(L-.70,15.94),(L,15.94)],264)
    else:
        yield 'end',barrel([(L-.70,15.83),(30.31,15.83)],264)
        for i in range(44):
            a=np.linspace(-pi/44,pi/44,11)+i*2*pi/44
            yield 'back_rim_%02d'%i,np.vstack([np.c_[r*np.cos(a),r*np.sin(a),a*0+u]for r in (15.83,15.924)for u in (30.1,30.47)])
def pack(p):return ' '.join('%.14g'%v for v in np.asarray(p).ravel())
def patch(doc,z,div,fine):
    body=doc.find('.//body[@name="instrumented_tool"]');assets=doc.find('asset')
    ref=body.find('geom[@name="thread_bound"]');assert ref.get('quat')=='0 0 1 0'
    original={'thread_bound','seat','end'}
    def parts():
        yield from origin(z)
        for j,V in enumerate(thread(z,div,fine)):yield 'back_helix_%03d'%j,V
        for j,V in enumerate(crowns(z)):yield 'back_tooth_%02d'%j,V
    counts={}
    for name,V in parts():
        V=np.unique(V.round(10),axis=0)
        # Every vertex is local to the hull centre. This avoids large
        # Cartesian offsets in the compiled mesh's single precision block.
        hull=ConvexHull(V);V=V[hull.vertices];assert hull.volume>1.e-7 and len(V)<2048
        counts[name]=len(V)
        if name in original:
            g=body.find(f'geom[@name="{name}"]');mesh=assets.find(f'mesh[@name="{name}"]')
        else:
            g=E.SubElement(body,'geom',dict(ref.attrib,name=name,mesh=name))
            mesh=E.SubElement(assets,'mesh',dict(name=name))
        c=.5*(V.min(0)+V.max(0));g.set('pos',pack(c))
        mesh.set('vertex',pack((V-c)*[-1.,1.,-1.]));mesh.attrib.pop('face',None)
    # Preserve the contact identifiers of previous geoms. All added geoms
    # belong to the stationary plug shell, never to the rotating sleeve.
    return counts
def update(f,a,b):
    t=f.read_text()
    if t.count(a)!=1:raise ValueError((str(f),a,t.count(a)))
    f.write_text(t.replace(a,b))
def build(source,dest,div=24,fine=16,dense=False):
    rootdir=source.resolve(strict=True);dest=dest.resolve()
    if dest.exists()or dest.is_relative_to(rootdir)or dest.is_relative_to(root):raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(dest.parent).free<309*2**30:raise RuntimeError('reserve')
    meta=read(rootdir/'model_provenance.json')
    assert 'force_balance'in meta and 'tail_contact'not in meta and 'guide_envelope'in meta
    z=Model.from_build(meta);before=meta['solver'].copy()
    files=['data/grasp.xml','physics/empty.hpp','twin/dynamics.py']
    with tempfile.TemporaryDirectory(dir=dest.parent)as tmp:
        w=Path(tmp)/'work'
        shutil.copytree(rootdir,w,ignore=shutil.ignore_patterns('bin','*.so','*.pyc','__pycache__','*.log'))
        (w/'bin').mkdir(exist_ok=True)
        doc=E.parse(w/files[0]);counts=patch(doc,z,div,fine)
        doc.write(w/files[0],encoding='utf8',xml_declaration=False)
        # Unchanged recorder. Seat means only the continuous cylindrical
        # part; contact on the end teeth is separately classified as other.
        update(w/files[2],'or name.startswith("m3_grip_")','or name.startswith(("m3_grip_", "back_"))')
        m,n=[mj.MjModel.from_xml_path(str(p/files[0]))for p in (rootdir,w)]
        added=len(counts)-3
        assert m.ngeom+added==n.ngeom and m.nmesh+added==n.nmesh and n.nq==before['nq']
        assert n.ngeom==n.nmesh+1
        a=f'model->ngeom != {m.ngeom} || model->nmesh != {m.nmesh}'
        update(w/files[1],a,f'model->ngeom != {n.ngeom} || model->nmesh != {n.nmesh}')
        if not dense:
            # Allocate cached separation certificates only for pairs
            # which were actually queried. No shared or reused pair IDs.
            f=w/files[1]
            update(f,'#include <vector>','#include <vector>\n#include <unordered_map>')
            update(f,'std::vector<Memo> history;','std::unordered_map<std::size_t,Memo> history;')
            update(f,'history(model->ngeom * model->ngeom)','history()')
            update(f,'history[a * m->ngeom + b]','history[std::size_t(a)*m->ngeom+b]')
        for k in files:
            entry=meta['diff'].setdefault(k,dict(source=sha(rootdir/k)));entry['output']=sha(w/k)
        for field in ('body_mass','body_ipos','body_pos','body_inertia','body_iquat','dof_armature','dof_damping','eq_data','actuator_gainprm','actuator_biasprm'):
            assert np.array_equal(getattr(m,field),getattr(n,field)),field
        for i in range(m.ngeom):
            a=m.geom(i);b=n.geom(a.name)
            assert m.body(a.bodyid[0]).name==n.body(b.bodyid[0]).name
            for f in ('contype','conaffinity','friction','solref','solimp','condim'):
                assert np.array_equal(getattr(a,f),getattr(b,f)),f
            if a.name in counts:continue
            for f in ('pos','quat','size'):
                assert np.array_equal(getattr(a,f),getattr(b,f)),(a.name,f)
        for label in counts:
            g=n.geom(label)
            assert g.bodyid[0]==n.body('instrumented_tool').id
            assert g.contype[0]==4 and g.conaffinity[0]==2
        for f in ('physics/contact.hpp','finish/socket.bin','finish/plant.hpp','physics/coupling.hpp','physics/mate_tables.hpp','data/surfaces.npz','finish/evaluate.py'):
            assert sha(w/f)==sha(rootdir/f),f
        meta['solver'].update(ngeom=n.ngeom,nmesh=n.nmesh)
        meta['tail_contact']=dict(source=sha(rootdir/'model_provenance.json'),program=sha(Path(__file__)),
            counts=counts,patches_per_turn=div,slices_per_patch=fine,
            changed=files,original=before,geometry=z.S['rear_pitch'],teeth=z.S['rear_teeth'],
            clearance_memory='dense'if dense else 'queried pairs')
        (w/'model_provenance.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        w.rename(dest)
    print(meta['target'],n.ngeom,n.nmesh,added,'grip face',len([k for k in counts if 'helix_'in k]),flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks require enabled assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path);p.add_argument('dest',type=Path);p.add_argument('--dense',action='store_true')
    p.add_argument('--div',type=int,default=24);p.add_argument('--fine',type=int,default=16)
    a=p.parse_args();build(a.base,a.dest,a.div,a.fine,a.dense)
