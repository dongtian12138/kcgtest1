"""Straight-sided C3D10 p-refinement on the same polyhedral CAD mesh.
Integrate the normal pressure footprint over each triangle instead of
concentrating the load at the original corners of a quadratic element.
"""
from pathlib import Path
import numpy as np, json, subprocess as sp, os, sys
from load import boundaries, E, nu
from itertools import permutations

def elevate(p, e, f):
    i,j=[0,1,2,0,1,2],[1,2,0,3,3,3]
    edges=np.sort(e[:,np.array([i,j]).T].reshape(-1,2),1)
    surf=np.sort(f[:,np.array([i[:3],j[:3]]).T].reshape(-1,2),1)
    keys,ind=np.unique(np.vstack([edges,surf]),return_inverse=True,axis=0)
    ind=ind.ravel()+len(p)
    t=np.hstack((e,ind[:len(edges)].reshape(-1,6)))
    a=np.hstack((f,ind[len(edges):].reshape(-1,3)))
    P=np.vstack((p,p[keys].mean(1)))
    assert t.max()+1==len(P) and len(np.unique(t))==len(P)
    assert np.allclose(P[t[:,4:]],(P[e[:,i]]+P[e[:,j]])*.5)
    return P,t,a

def weights(p,faces,pt,axis,sigma,degree):
    # Seven point degree-five symmetric rule on barycentric coordinates.
    points=[((1/3,)*3,.225)]
    for a,b,weight in [(.059715871789770,.470142064105115,.132394152788506),
                       (.797426985353087,.101286507323456,.125939180544827)]:
        points.extend((s,weight) for s in sorted(set(permutations((a,b,b)))))
    Q=p[faces[:,:3]]
    area=.5*np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0])
    press=np.maximum(-(area@axis),0.)
    w=np.zeros(len(p))
    for bary,q in points:
        b=np.array(bary)
        r=np.linalg.norm(np.einsum('i,nij->nj',b,Q)-pt,axis=1)
        val=press*q*np.exp(-.5*(r/sigma)**2)
        val[r>3*sigma]=0.
        shape=b if degree==1 else np.r_[b*(2*b-1.),4*b*b[[1,2,0]]]
        np.add.at(w,faces,(val[:,None]*shape))
    assert w.sum()>0.
    return w/w.sum()

def run(level,k,degree,mode):
    original=np.load(level/(k+'.npz'))
    p,e,faces=[original[m]for m in ('p','e','f')]
    if degree==2:p,e,faces=elevate(p,e,faces)
    hard=boundaries(k,p,mode,te=bool(original.get("te",False)))
    pt,axis=map(np.array,json.loads(Path(__file__).with_name('contacts.json').read_text())[1][k])
    w=weights(p,faces,pt,axis,.30,degree)
    F=w[:,None]*axis
    assert abs(F[hard]).max()==0 and np.linalg.norm(F.sum(0)-axis)<1.e-11
    ids=np.where(w!=0)[0]
    name=k+'_'+mode+'_p'+str(degree)
    dest=level/name;dest.mkdir(exist_ok=True)
    with (dest/'part.inp').open('w')as f:
        f.write('*HEADING\nStraight upper-order shell check in mm, N\n*NODE\n')
        for i,x in enumerate(p):
            f.write('%d, %.12g, %.12g, %.12g\n'%(i+1,*x))
        f.write('*ELEMENT, TYPE=C3D%d, ELSET=SOLID\n'%e.shape[1])
        for i,t in enumerate(e):f.write(','.join(map(str,(i+1,*(t+1))))+'\n')
        f.write(f'*MATERIAL,NAME=REFERENCE\n*ELASTIC\n{E},{nu}\n*SOLID SECTION,ELSET=SOLID,MATERIAL=REFERENCE\n')
        f.write('*BOUNDARY\n')
        for i in np.flatnonzero(hard):f.write(f'{i+1},1,3\n')
        f.write('*NSET,NSET=TARGET\n')
        for i in ids:f.write(f'{i+1}\n')
        f.write('*STEP\n*STATIC\n*CLOAD\n')
        for i in ids:
            for j,v in enumerate(F[i]):
                if v!=0:f.write(f'{i+1},{j+1},{v:.10g}\n')
        f.write('*NODE PRINT,NSET=TARGET\nU\n*END STEP\n')
    print(level,name,'nodes',len(p),'elements',len(e),'loaded',len(ids),flush=True)
    with (dest/'result.log').open('w')as o:
        sp.run([os.environ.get('J599_CCX','ccx'),'-i','part'],cwd=dest,stdout=o,stderr=sp.STDOUT,
            env={**os.environ,'CCX_NPROC_RESULTS':'1','CCX_NPROC_EQUATION_SOLVER':'1','OMP_NUM_THREADS':'1'},check=True)
    buf=(dest/'result.log').read_text(errors='replace')
    assert 'Job finished' in buf and '*ERROR'not in buf
    lines=(dest/'part.dat').read_text().splitlines()
    U={int(t[0])-1:np.array(t[1:],float)for s in lines if len(t:=s.split())==4 and t[0].isdigit()}
    assert len(U)==len(ids)
    proj=sum(float(U[i]@F[i])for i in ids)
    rec=dict(mesh=k,level=level.name,fixture=mode,order=degree,unit_N=1.,nodes=len(p),cload_n=len(ids),fixed_n=int(hard.sum()),
      sigma_mm=.30,centroid_mm=(w@p).tolist(),compliance_mm_N=proj,stiffness_N_mm=1/proj,warnings=buf.count('*WARNING'))
    (level/(name+'.json')).write_text(json.dumps(rec,indent=2)+'\n')
    print(rec,flush=True)
    assert proj>0 and rec['warnings']==0
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
