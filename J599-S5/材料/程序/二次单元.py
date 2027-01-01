"""Independent quadratic tetrahedral FE. Each station is a separate linear load case.

No connection to another simulator, hand or controller. Load work on the same
quadrature shapes used to retrieve displacement, so reciprocity can be checked.
"""
from pathlib import Path
import os,sys,json,hashlib,math,time,subprocess as sp
import gmsh as g,numpy as np
from 材料参数 import *
from shutil import which
ccx=os.environ.get('J599_CCX',which('connector-ccx') or which('ccx') or str(Path.home()/'.local/bin/connector-ccx'))
if not ccx:raise RuntimeError('Set J599_CCX or install CalculiX ccx.')
E=M['pin_E_MPa'];nu=M['pin_nu']
ls=[B['leaf_start'],1.98,2.075,2.16,2.24,2.32,2.50,2.85,3.45,4.0,4.52]
def emi_sections(crest):
    orig=np.array([8.12,8.232,8.52,8.805,9.09,9.363,9.65,9.932,10.22,10.505,10.80,11.078,11.36,11.649,11.93,12.21,12.5,12.76,13.05,13.319])
    return np.interp(orig,[8.12,8.232,10.505,13.488],[8.12,8.232,crest,13.488])
def mesh_start():
    g.initialize([],readConfigFiles=False)
    g.option.setNumber('General.Terminal',0)
    g.option.setNumber('General.NumThreads',1)
def bandweights(part,pos,F,s0,nodes):
    # Cut linear subtriangles of the quadratic exterior triangles. Integrate
    # linearly along the physical section, conserving force and axial moment.
    w=np.zeros(len(nodes))
    a=nodes[F]
    tol=1.e-7
    if abs(s0-S['band_range'][0])<1e-8:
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
from 双槽形状 import line_load


def make(part,t,level,crest=S['band_crest_mm']):
    if part=='leaf':
        sign=-1
        rootz=B['leaf_end']
        dx=[.17,.126,.093,.072]
        s=ls
        source=leafstep(t)
        name='leaf_%03d_L%d'%(round(t*1000),level)
    else:
        sign=1
        rootz=S['band_heel_mm']
        dx=[.26,.19,.14,.103]
        s=emi_sections(crest)
        source=profstep(crest,t)
        name=tag(crest,t)+'_L%d'%level
    folder=build/name
    folder.mkdir(exist_ok=True,parents=True)
    weights_for=line_load(dict(B,leaf_t=t),bandweights,B['leaf_patch_sigma'])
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

    tri=g.model.mesh.getElementsByType(9)[1].reshape(-1,6).astype(int)
    F=tri[:,[[0,3,5],[1,4,3],[2,5,4],[3,4,5]]].reshape(-1,3)
    clamp=tags[np.abs(pos[tags]-rootz)<1.e-6];assert len(clamp)>5
    weights=np.array([weights_for(part,pos,F,k,xyz) for k in s])[:,tags]
    print('mesh',name,'nodes',len(tags),'C3D10',len(tet),'fixed',len(clamp),'minSICN',round(min(jac),5),flush=True)
    txt='*NODE,NSET=ALLN\n'+''.join('%d,%.13g,%.13g,%.13g\n'%(k,*xyz[k]) for k in tags)
    txt+='*ELEMENT,TYPE=C3D10,ELSET=WHOLE\n'+''.join(str(i+1)+','+','.join(str(k) for k in a)+'\n' for i,a in enumerate(tet))
    txt+='*NSET,NSET=FIXED\n'+''.join(str(k)+'\n' for k in clamp)
    txt+=f'*MATERIAL,NAME=COPPER\n*ELASTIC\n{E},{nu}\n*SOLID SECTION,ELSET=WHOLE,MATERIAL=COPPER\n*BOUNDARY\nFIXED,1,3\n'
    (folder/'unit.inp').write_text(txt)
    np.savez_compressed(folder/'weights.npz',tags=tags,z=s,W=weights)
    return folder,txt,tags,xyz,weights,dict(name=name,element='C3D10',thickness_mm=t,mesh_mm=h,nodes=len(tags),elements=len(tet),fixed_nodes=len(clamp),
              min_SICN=float(min(jac)),E_MPa=E,nu=nu,root_mm=rootz,source=source.name,sha256=hashlib.sha256(source.read_bytes()).hexdigest())
def solve(part,t,level,crest=S['band_crest_mm']):
    folder,txt,tags,xyz,W,info=make(part,t,level,crest)
    s=np.array(ls if part=='leaf' else emi_sections(crest))
    vals=[];react=[];t0=time.time()
    select=list(range(len(s)))
    picked=tags[W.max(axis=0)>1.e-13]
    jobs=[(i,1) for i in select]
    for i,axis in jobs:
        w=W[i];F=.1 if part!='shield' else -.1
        use=picked
        name='sample_%02d_%d'%(i,axis)
        st='*NSET,NSET=READ\n'+''.join(str(tag)+'\n' for tag in use)
        st+='*STEP\n*STATIC\n*CLOAD\n'+''.join(f'{int(tag)},{axis},{F*u:.14g}\n' for tag,u in zip(tags,w) if u>0.)
        st+='*NODE PRINT,NSET=READ\nU\n*NODE PRINT,NSET=FIXED,TOTALS=ONLY\nRF\n*END STEP\n'
        (folder/(name+'.inp')).write_text(txt+st);(folder/(name+'.loads')).write_text(st)
        run=sp.run([str(ccx),'-i',name],cwd=folder,capture_output=True,text=True)
        (folder/(name+'.log')).write_text(run.stdout+run.stderr)
        if run.returncode or 'Job finished' not in run.stdout or '*ERROR' in run.stdout:
            raise RuntimeError(run.stdout[-1400:]+run.stderr[-500:])
        raw=(folder/(name+'.dat')).read_text().lower()
        disp=np.zeros_like(xyz);count=0
        for line in raw.split('displacements',1)[1].split('total force')[0].splitlines():
            t=line.split()
            if len(t)==4 and t[0].isdigit():
                disp[int(t[0])]=list(map(float,t[1:4]));count+=1
        assert count==len(use),(count,len(use))
        Q=np.array(list(map(float,raw.split('total force')[-1].split()[-3:])))
        Q[axis-1]+=F;err=float(np.linalg.norm(Q))
        assert err<1.e-6,err
        react.append(err)
        vals.append((W@disp[tags,0])/F)
        for ext in ['.inp','.frd','.cvg','.sta','.12d']:(folder/(name+ext)).unlink(missing_ok=True)

    C=np.array(vals).T[select]
    rel=float(np.max(abs(C-C.T))/abs(C).max());C=.5*(C+C.T)
    eig=np.linalg.eigvalsh(C)
    info.update(max_reciprocity_relative=rel,lambda_min_mm_N=float(eig[0]),max_force_balance_error_N=max(react),n_cases=len(jobs),
                stations_mm=s[select].tolist(),K_N_per_mm=(1/C.diagonal()).tolist())
    (folder/'check.json').write_text(json.dumps(info,indent=2))
    assert rel<3.e-6 and eig[0]>0.,info
    np.savetxt(folder/'C.csv',C,delimiter=',',header=','.join(map(str,s[select])),comments='',fmt='%.14g')
    print(info['name'],'reciprocity',rel,'balance',max(react),'s',round(time.time()-t0,2),flush=True)
    return C,info
if __name__=='__main__':
    mesh_start()
    try:
        for arg in sys.argv[1:]:
            t,level=arg.split('_')
            C,info=solve('leaf',int(t)*.001,int(level))
            key=info['name']
            dump(result/(key+'.json'),info)
            np.savetxt(result/(key+'_C.csv'),C,delimiter=',',header=','.join(map(str,ls)),comments='',fmt='%.14g')
    finally:g.finalize()
