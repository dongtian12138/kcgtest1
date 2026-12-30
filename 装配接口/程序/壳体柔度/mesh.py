"""Mesh full CAD solids for an independent small-load compliance study."""
from pathlib import Path
import gmsh,sys,json,numpy as np
def mesh(cad,dest,k,h,small,refine):
    dest.mkdir(exist_ok=True,parents=True)
    gmsh.initialize()
    for opt,val in [('General.NumThreads',1),('General.Verbosity',2),('Mesh.Algorithm3D',1),
                    ('Mesh.MeshSizeExtendFromBoundary',0),('Mesh.MeshSizeFromPoints',0),
                    ('Mesh.MeshSizeFromCurvature',0),('Mesh.MeshSizeMax',h),('Mesh.MeshSizeMin',small),('Mesh.Optimize',1)]:
        gmsh.option.setNumber(opt,val)
    v,=gmsh.model.occ.importShapes(str(cad/(k+'.step')))
    gmsh.model.occ.synchronize();vol=gmsh.model.occ.getMass(*v)
    contacts=json.loads(Path(__file__).with_name('contacts.json').read_text())
    a=[q[k][0] for q in contacts]
    profile=[]
    for x,y,z in a:profile.append(f'Sqrt((x-({x}))^2+(y-({y}))^2+(z-({z}))^2)')
    f=gmsh.model.mesh.field.add('MathEval')
    gmsh.model.mesh.field.setString(f,'F',f'{small}+{refine}*Min({profile[0]},{profile[1]})')
    gmsh.model.mesh.field.setAsBackgroundMesh(f)
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.optimize('Netgen')
    E=gmsh.model.mesh.getElements(3)[1][0]
    quality=gmsh.model.mesh.getElementQualities(E,'minSICN')
    print('minSICN',np.percentile(quality,[0,.01,1,50]),'negative',sum(quality<=0),flush=True)
    V,X,_=gmsh.model.mesh.getNodes();idx=np.zeros(int(max(V))+1,dtype=np.int64);idx[V]=np.arange(len(V))
    P=X.reshape(-1,3)
    q,ids,w=gmsh.model.mesh.getElements(3);assert len(q)==1 and q[0]==4
    elements=idx[w[0].reshape(-1,4)]
    typ,ti,ff=gmsh.model.mesh.getElements(2);assert len(typ)==1 and typ[0]==2
    faces=idx[ff[0].reshape(-1,3)]
    pts=P[elements];det=np.linalg.det(pts[:,1:]-pts[:,0:1])/6.
    print(k,h,'nodes',len(P),'elements',len(elements),'volume',det.sum(),vol,'error',det.sum()/vol-1,'minV',det.min(),flush=True)
    assert det.min()>0 and len(np.unique(elements))==len(P)
    np.savez_compressed(dest/(k+'.npz'),p=P,e=elements,f=faces,v=vol,hs=[h,small,refine],quality=quality,te='TE-D38999-J35-M3' in cad.parts)
    gmsh.finalize()
if __name__=='__main__':
    name=sys.argv[1]
    family='TE-D38999-J35-M3'if '--te'in sys.argv[6:]else'J599-S3'
    mesh(Path(__file__).resolve().parents[3]/family/'模型/CAD/components',Path(sys.argv[2]),name,*map(float,sys.argv[3:6]))
