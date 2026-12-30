"""Independent checks of mass quantities in GLB, ideal CAD and compiled dynamics.
Neither collision hulls nor the hand pose are used to estimate the mass.
"""
from pathlib import Path
from collections import Counter,defaultdict
import sys,os,json,csv,struct,argparse
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
base=Path(__file__).resolve().parents[1];sys.path.insert(0,str(base))
from 接口几何 import Model,meshes,read,sha

def tetrahedra(v,t):
    # Integrate 1, r, rr^T over an oriented pyramid from each triangle
    # back to the assembly origin. This works across separate shells.
    total=np.zeros((4,4));normal=np.zeros(3)
    for k in range(0,len(t),16384):
        p=v[t[k:k+16384]].astype('d')
        double=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
        normal+=double.sum(0)
        vol=np.einsum('ij,ij->i',double,p[:,0])/6
        s=p.sum(1)
        total[0,0]+=vol.sum()
        total[0,1:]+=s.T@vol/4
        total[1:,1:]+=((s.T*vol)@s+np.einsum('jki,jkl,j->il',p,p,vol))/20
    assert total[0,0]>0
    return total,float(np.linalg.norm(normal))*.5

def matrix(t):
    m=t[0,0];c=t[0,1:]/m
    H=t[1:,1:]-np.outer(c,c)*m
    assert min(np.linalg.eigvalsh(H))>0
    return m,c,(np.eye(3)*np.trace(H)-H)*.001

def geometric(z):
    t=read(z.model/'parts.json')
    if not z.te:t+=read(z.model/'备选/插孔.json')+read(z.model/'备选/插针.json')
    parts={u['name']:u for u in t}
    assert len(t)==len(parts)
    with z.glb.open('rb')as fp:
        fp.seek(12);n,k=struct.unpack('<II',fp.read(8));d=json.loads(fp.read(n))
    assert not any(set(node)&{'rotation','matrix','scale'}for node in d['nodes']if 'mesh'in node)
    count=Counter()
    for u in parts.values():
        k=u['name']
        if k in ('P26_lip','P26_seal_support')and z.npairs:continue
        if k in ('P26_lip_full','P26_seal_support_full','P26_pin')and not z.npairs:continue
        if k in ('S20_leaf','S20_sleeve','S20_hood')and z.variant=='A':continue
        count[k]=len(u['xyz'])
    if not z.te and z.npairs:
        def seal(suffix):return sum(parts[name+suffix]['volume']*len(parts[name+suffix]['xyz']) for name in ('P26_lip','P26_seal_support'))
        ratio=seal('')/seal('_full')
    else:ratio=1.
    masses=defaultdict(lambda:np.zeros((4,4)));volume=Counter();seen=Counter();open_area=Counter()
    for k,v,t in meshes(z.glb):
        p=parts[k];dens=z.spec['material'][p['material']+'_density_g_cm3']/1000
        if k in ('P26_lip_full','P26_seal_support_full'):dens*=ratio
        g=p['group']
        if g in ('wave','drive'):g='ring'
        acc,a=tetrahedra(v,t);volume[k]+=acc[0,0];open_area[k]+=a;seen[k]+=1
        masses[g]+=dens*acc
    assert count==seen,(count-seen,seen-count)
    vol=[]
    for k,n in sorted(count.items()):
        target=n*parts[k]['volume']
        vol.append(dict(part=k,instances=n,CAD_mm3=target,mesh_mm3=float(volume[k]),relative=float(volume[k]/target-1),oriented_area_residual_mm2=float(open_area[k])))
    ref={'plug':z.core,'ring':z.ring,'socket':z.mass['socket_with_optional_metal'if z.variant in ('B','C')else'socket']}
    assert set(masses)==set(ref)
    rows={}
    for k,A in masses.items():
        m,c,I=matrix(A);b=ref[k];outer=np.asarray(b['I_com_kg_mm2'])
        rows[k]=dict(cad_g=b['mass_g'],surface_g=float(m),mass_relative=float(m/b['mass_g']-1),
            com_error_mm=float(np.linalg.norm(c-b['com_mm'])),tensor_relative=float(np.linalg.norm(I-outer)/np.linalg.norm(outer)),elements=int(np.sum([r['instances']for r in vol if parts[r["part"]]["group"] in (("ring","drive","wave") if k=="ring" else (k,))])))
    return rows,vol

def compiled(z,m,tag):
    # No invocation of the model's inertial transform here. Compute a
    # separate Jacobian in CAD axes including the opposite slide and spin.
    payload=m.joint('payload');axis=np.array([0.,0.,1.])
    i=int(payload.qposadr[0]);j=int(payload.dofadr[0])
    assert i==m.nq-9 and j==m.nv-8
    for k,a in (('play',i+7),('spin',i+8)):assert m.joint(k).qposadr[0]==a
    d=mj.MjData(m);rng=np.random.default_rng(3525)
    err=[];gravity=m.opt.gravity.copy();assert np.allclose(gravity,[0,0,-9810])
    for l in range(128):
        g=Rotation.random(random_state=rng);b=g.as_matrix()
        h= ([-z.half,z.half,0.][l]if l<3 else rng.uniform(-z.half,z.half))
        a=rng.uniform(-2*np.pi,2*np.pi)
        d.qpos[i:]=np.r_[rng.uniform(-120,120,3),g.as_quat()[[3,0,1,2]],h,a];d.qvel[:]=0.
        mj.mj_fwdPosition(m,d);mj.mj_fwdVelocity(m,d)
        F=np.empty((m.nv,m.nv));mj.mj_fullM(m,F,d.qM)
        R=Rotation.from_rotvec(-a*axis).as_matrix()
        T=np.zeros((8,8));G=np.zeros(8);deviation=0.
        for name,e in [('instrumented_tool',z.core),('ring',z.ring)]:
            weight=e['mass_g']*.001;c=np.array(e['com_mm']);I=np.array(e['I_com_kg_mm2'])
            J=np.zeros((3,8));J[:,:3]=np.eye(3);W=np.zeros((3,8));W[:,3:6]=np.eye(3)
            if name=='ring':
                c=R@c+(z.half-h)*axis
                I=R@I@R.T
                J[:,6]=-b@axis;J[:,7]=-b@np.cross(axis,c);W[:,7]=-axis
            J[:,3:6]=b@np.cross(np.eye(3),c).T
            T+=weight*J.T@J+W.T@I@W;G-=J.T@gravity*weight
            deviation=max(deviation,np.linalg.norm(d.xipos[m.body(name).id]-d.qpos[i:i+3]-b@c))
        # Worst fractional error in twice kinetic energy across all
        # velocities. Whiten by the analytic kinetic energy metric.
        L=np.linalg.inv(np.linalg.cholesky(T))
        err.append([np.max(np.abs(np.linalg.eigvalsh(L@(F[j:,j:]-T)@L.T))),deviation,np.max(abs(G-d.qfrc_bias[j:]))])
    e=np.max(err,axis=0)
    return dict(source=tag,poses=len(err),nq=m.nq,ngeom=m.ngeom,gravity_mm_s2=gravity.tolist(),
        max_kinetic_energy_relative=float(e[0]),max_com_mm=float(e[1]),max_gravity_mixed_N_mm=float(e[2]/1000))
def main(a):
    b=a.model.resolve()
    meta=read(b/'model_provenance.json');z=Model.from_build(meta);s=z.variant
    f=b/'data/grasp.xml'
    r=[compiled(z,mj.MjModel.from_xml_path(str(f)),'compiled XML')]
    if a.live:
        m=mj.MjModel.from_binary_path(str(a.live))
        r.append(compiled(z,m,'live binary'))
    out=a.out.resolve();out.mkdir(exist_ok=True,parents=True)
    if a.known:
        old=read(a.known/(s+'.json'));assert old['glb']==sha(z.glb)
        data=old['GLB']
    else:
        data,part=geometric(z)
        with (out/(s+'_体积.csv')).open('w',encoding='utf-8-sig',newline='')as fp:
            w=csv.DictWriter(fp,fieldnames=list(part[0]),lineterminator='\n');w.writeheader();w.writerows(part)
    # These are round-trip tolerances between computational forms.
    # They are not material or manufacturing tolerances.
    assert all(abs(d["mass_relative"])<.01 and d["tensor_relative"]<.01 and d["com_error_mm"]<.02 for d in data.values())
    assert all(d["max_kinetic_energy_relative"]<1.e-7 and d["max_gravity_mixed_N_mm"]<1.e-7 and d["max_com_mm"]<1.e-7 for d in r)
    y=dict(variant=s,glb=sha(z.glb),CAD=sha(z.model/'mass.json'),build=sha(b/'model_provenance.json'),grasp=sha(f),
        GLB=data,compiled=r,live=sha(a.live)if a.live else None)
    (out/(s+'.json')).write_text(json.dumps(y,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(s,[round(q['mass_relative'],7)for q in data.values()],[(x['max_kinetic_energy_relative'],x['max_com_mm'],x['max_gravity_mixed_N_mm'])for x in r],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks require enabled assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('--live',type=Path);p.add_argument('--known',type=Path)
    p.add_argument('--out',type=Path,default=base/'验证/平衡/惯量')
    main(p.parse_args())
