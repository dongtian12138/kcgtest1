"""Independent quadratic tetrahedral FE. Each station is a separate linear load case.

No connection to another simulator, hand or controller. Load work on the same
quadrature shapes used to retrieve displacement, so reciprocity can be checked.
"""
from pathlib import Path
import os,sys,json,hashlib,math,time,subprocess as sp
import gmsh as g,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'模型'))
from te38999 import data,config
root=data.parent
result=root/'验证/力学'
ccx=Path(os.environ.get('J599_CCX',str(Path.home()/'.local/bin/connector-ccx')))
mesh=data/'力学/FE';mesh.mkdir(exist_ok=True,parents=True)
mat=config['material'];E=mat['pin_E_MPa'];nu=mat['pin_nu']
B=config['contact'];S=config['shell']
from te38999.shield import bs
rules={'shield':('Shield_tab',+1,13.73,[.28,.196,.14,.106],bs.tolist())}
def bandweights(part,pos,F,s0,nodes):
    # Cut linear subtriangles of the quadratic exterior triangles. Integrate
    # linearly along the physical section, conserving force and axial moment.
    w=np.zeros(len(nodes))
    a=nodes[F]
    tol=1.e-7
    if abs(s0-rules[part][-1][0])<1e-8:
        mask=(np.max(abs(pos[F]-s0),axis=1)<tol)
        f=F[mask];p=nodes[f]
        m=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
        np.add.at(w,f.ravel(),np.repeat(m/6,3))
    else:
        Z=pos[F]
        idx=np.nonzero((Z.min(axis=1)<=s0)&(Z.max(axis=1)>s0))[0]
        for i in idx:
            cut=[]
            for j in range(3):
                a,b=F[i,j],F[i,(j+1)%3]
                if (pos[a]<=s0)==(pos[b]<=s0):continue
                t=(s0-pos[a])/(pos[b]-pos[a])
                cut.append((a,b,t,(1-t)*nodes[a]+t*nodes[b]))
            assert len(cut)==2
            edge=cut[0][-1]-cut[1][-1];l=np.linalg.norm(edge)
            if l<1.e-13:continue
            for a,b,t,_ in cut:w[a]+=l*(1-t)/2;w[b]+=l*t/2
    assert np.count_nonzero(w)>3,(part,s0,w.sum())
    w/=w.sum()
    assert abs(w@pos-s0)<2.e-7
    return w
def make(part,level):
    step,sign,rootz,dx,s=rules[part]
    name=part+'_L'+str(level)
    folder=root/'构建/FEM'/name;folder.mkdir(exist_ok=True,parents=True)
    source=data/('CAD'if part=='shield'else '备选/插针')/(step+'.step')
    g.clear();g.model.add(name)
    g.model.occ.importShapes(str(source));g.model.occ.synchronize()
    h=dx[level-1]
    for k,v in {'Mesh.MeshSizeMin':h*.65,'Mesh.MeshSizeMax':h,
                'Mesh.ElementOrder':2,'Mesh.SecondOrderLinear':0,'Mesh.RandomSeed':1717,
                'Mesh.MaxNumThreads1D':1,'Mesh.MaxNumThreads2D':1,'Mesh.MaxNumThreads3D':1}.items():
        g.option.setNumber(k,v)
    g.model.mesh.generate(3)
    tags,x,_=g.model.mesh.getNodes()
    xyz=np.zeros((int(max(tags))+1,3));xyz[tags]=x.reshape(-1,3)
    tags=tags.astype(int);pos=xyz[:,2]*sign
    ids,q=g.model.mesh.getElementsByType(11)
    jac=g.model.mesh.getElementQualities(ids,'minSICN')
    if min(jac)<=0:
        g.model.mesh.optimize('HighOrder')
        tags,x,_=g.model.mesh.getNodes();tags=tags.astype(int);xyz[tags]=x.reshape(-1,3);pos=xyz[:,2]*sign
        jac=g.model.mesh.getElementQualities(ids,'minSICN')
    assert len(q) and min(jac)>0
    # Gmsh edge order (1-4,3-4,2-4) becomes Abaqus (1-4,2-4,3-4).
    tet=q.astype(int).reshape(-1,10)[:,[0,1,2,3,4,5,6,7,9,8]]
    for i,(j,k) in enumerate([(0,1),(1,2),(2,0),(0,3),(1,3),(2,3)]):
        mid=xyz[tet[:,i+4]];ends=xyz[tet[:,[j,k]]];dist=np.linalg.norm(mid-ends.mean(1),axis=1)
        assert np.percentile(dist,90)<h*.12
    g.option.setNumber('Mesh.MshFileVersion',2.2)
    g.write(str(folder/'gauge.msh'))
    tri=g.model.mesh.getElementsByType(9)[1].reshape(-1,6).astype(int)
    F=tri[:,[[0,3,5],[1,4,3],[2,5,4],[3,4,5]]].reshape(-1,3)
    clamp=tags[np.abs(pos[tags]-rootz)<1.e-6];assert len(clamp)>5
    weights=np.array([bandweights(part,pos,F,k,xyz) for k in s])[:,tags]
    print('mesh',name,'nodes',len(tags),'C3D10',len(tet),'fixed',len(clamp),'minSICN',round(min(jac),5),flush=True)
    txt='*NODE,NSET=ALLN\n'+''.join('%d,%.13g,%.13g,%.13g\n'%(k,*xyz[k]) for k in tags)
    txt+='*ELEMENT,TYPE=C3D10,ELSET=WHOLE\n'+''.join(str(i+1)+','+','.join(str(k) for k in a)+'\n' for i,a in enumerate(tet))
    txt+='*NSET,NSET=FIXED\n'+''.join(str(k)+'\n' for k in clamp)
    txt+=f'*MATERIAL,NAME=COPPER\n*ELASTIC\n{E},{nu}\n*SOLID SECTION,ELSET=WHOLE,MATERIAL=COPPER\n*BOUNDARY\nFIXED,1,3\n'
    (folder/'unit.inp').write_text(txt)
    np.savez_compressed(folder/'weights.npz',tags=tags,z=s,W=weights)
    return folder,txt,tags,xyz,weights,dict(name=name,element='C3D10',mesh_mm=h,nodes=len(tags),elements=len(tet),fixed_nodes=len(clamp),
              min_SICN=float(min(jac)),E_MPa=E,nu=nu,root_mm=rootz,source=source.name,sha256=hashlib.sha256(source.read_bytes()).hexdigest())
if __name__=='__main__':
    g.initialize([],readConfigFiles=False)
    try:
        g.option.setNumber('General.Terminal',0);g.option.setNumber('General.NumThreads',1)
        for level in sys.argv[1:]:
            meta=make('shield',int(level))[-1]
            (result/('接地簧网格'+level+'.json')).write_text(json.dumps(meta,indent=2))
    finally:g.finalize()
