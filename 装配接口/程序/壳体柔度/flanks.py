"""Uniform nominal helical motion, finite-element compliance at the actual
working-flank supports, separate from the edge-contact test. This computes
an energy-equivalent normal spring, not a measured axial grip force.
"""
import math,os,json,sys,subprocess as sp,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from witness import query,supports,digest
from quadratic import elevate,weights
from load import boundaries,E,nu
from summary import emit
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'J599-S3/模型'))
from j599 import dynamics as dyn
def generate(build,dest,angles=(150.127,338.127)):
    # One mid-stroke angle and one near the last loaded depth of the ground runs.
    a=np.asarray(angles);phi=dyn.start_angle()+np.deg2rad(a)
    depth=dyn.S['shoulder']+dyn.h*np.deg2rad(a-360.)-.002
    frames=[]
    for d,r in zip(depth,phi):
        rot=Rotation.from_euler('z',-r).as_matrix()@np.diag([-1.,1.,-1.])
        frames.append(np.r_[rot.ravel(),-rot.T@np.array([0.,0.,-d-.5])])
    poses=query(build,frames,.020)
    meta=json.loads((build/'model_provenance.json').read_text())
    assert meta['thread']['out_sha']==digest(build/'finish/socket.bin')
    k=meta['metal_law']['thread_N_per_mm_per_turn']/12.
    out=[]
    for i,(r,(row,q))in enumerate(zip(frames,poses)):
        assert row[1]>0 and not np.any(q[:,0]==3)
        assert all(abs(v)>.80 for v in q[:,12])
        c=supports(r,q);alpha=-q[:,3]/(-q[:,3]).sum()
        assert np.all(alpha>0.)
        for p,w in zip(c,alpha):p['fraction']=float(w)
        axial=abs(np.dot(alpha,q[:,12]))
        out.append(dict(step=i,depth_mm=depth[i],angle_after_engagement_deg=a[i],pair_count=len(c),axial_N_per_unit=axial,
          reference_K_N_mm=k/(alpha@alpha),contacts=c,thread=meta['thread']['out_sha']))
    emit(dest/'work.json',out)
def surface_nodes(p,e,f,k,te,case,sigma):
    if k.startswith('S'):hold=boundaries(k,p,'remote',te)
    else:
        r=np.linalg.norm(p[:,:2],axis=1);z=p[:,2]
        hold=(r<21.49)&(abs(z-15.115)<.002)if te else (r<19.35)&(z>15.94)&(z<16.81)
    F=np.zeros(p.shape);targets=[];res=[]
    triangle=p[f[:,:3]]
    low=triangle.min(axis=1);high=triangle.max(axis=1)
    for a in case['contacts']:
        w=a['fraction'];pt,normal=map(np.array,a[k])
        idx=np.all((low<=pt+3*sigma)&(high>=pt-3*sigma),axis=1)
        g=weights(p,f[idx],pt,normal,sigma,2)
        targets.append(w*normal)
        res.append(float(np.linalg.norm(g@p-pt)))
        F+=w*g[:,None]*normal
    assert np.allclose(F.sum(0),np.sum(targets,0),rtol=0.,atol=1.e-9)
    assert max(abs(F[hold]).ravel())<1.e-12 and hold.sum()>10
    return F,hold,dict(net_N=F.sum(0).tolist(),moment_Nmm=np.cross(p,F).sum(0).tolist(),
        max_centroid_shift_mm=max(res),n_patches=len(case['contacts']),fixed=int(hold.sum()))
def solve(work,code,scale,k,case_id,sigma=.3):
    folder=work/('te'if code=='TE'else'.')/scale
    cases=json.loads((work/'work.json').read_text());case=cases[case_id]
    data=np.load(folder/(k+'.npz'))
    p,t,f=elevate(data['p'],data['e'],data['f'])
    if sigma>0:
        F,fix,loads=surface_nodes(p,t,f,k,code=='TE',case,sigma)
    else:
        from distributed import distribution
        F,fix,loads=distribution(p,t,f,k,code=='TE',case,.08,28)
        assert loads['minimum_direction_cosine']>.99 and loads['moment_defect_Nmm']<1.e-4
    dest=work/'work'/code/scale/(k+'_'+str(case_id)+'_'+str(round(sigma*1000)))
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/'flank.inp'
    ids=np.where(np.linalg.norm(F,axis=1)>0.)[0]
    with path.open('w')as stream:
        stream.write('*HEADING\nWorking helical contact footprint, N and mm\n*NODE\n')
        for j,v in enumerate(p):stream.write('%d,%.12g,%.12g,%.12g\n'%(j+1,*v))
        stream.write('*ELEMENT,TYPE=C3D10,ELSET=PART\n')
        for j,v in enumerate(t):stream.write(','.join(map(str,(j+1,*(v+1))))+'\n')
        stream.write(f'*MATERIAL,NAME=REF\n*ELASTIC\n{E},{nu}\n*SOLID SECTION,ELSET=PART,MATERIAL=REF\n*BOUNDARY\n')
        for j in np.flatnonzero(fix):stream.write(f'{j+1},1,3\n')
        stream.write('*NSET,NSET=WORK\n')
        for j in ids:stream.write(f'{j+1}\n')
        stream.write('*STEP\n*STATIC\n*CLOAD\n')
        for j in ids:
            for i,v in enumerate(F[j]):
                if v:stream.write(f'{j+1},{i+1},{v:.10g}\n')
        stream.write('*NODE PRINT,NSET=WORK\nU\n*END STEP\n')
    print(code,scale,k,case_id,sigma,len(p),len(ids),loads,flush=True)
    with (dest/'result.log').open('w')as fl:
        sp.run([os.environ.get('J599_CCX','ccx'),'-i','flank'],cwd=dest,stdout=fl,stderr=sp.STDOUT,check=True,
          env={**os.environ,'OMP_NUM_THREADS':'1','CCX_NPROC_RESULTS':'1','CCX_NPROC_EQUATION_SOLVER':'1'})
    buf=(dest/'result.log').read_text(errors='replace')
    assert 'Job finished'in buf and '*ERROR'not in buf and '*WARNING'not in buf
    U={int(u[0])-1:np.array(u[1:],float)for line in (dest/'flank.dat').read_text().splitlines() if len(u:=line.split())==4 and u[0].isdigit()}
    assert len(U)==len(ids)
    value=sum(float(U[i]@F[i])for i in ids)
    assert value>0
    rec=dict(model=code,mesh=scale,component=k,case=case_id,sigma_mm=sigma,compliance_mm_N=value,loads=loads,
       effective_normal_K_N_mm=1/value,reference_N_mm=case['reference_K_N_mm'],input=digest(path),loaded_nodes=len(ids))
    emit(dest/'result.json',rec);print('stiffness',round(1/value,1),flush=True)
    # Consume the reproducible solver deck in the scratch folder only.
    if path.name=='flank.inp'and digest(path)==rec['input']:path.unlink()
def report(work,dest):
    data=json.loads((work/'work.json').read_text());src=sorted((work/'work').glob('*/*/*/result.json'))
    info=[json.loads(f.read_text())for f in src];rows=[]
    for code,level,i,w in sorted(set((x['model'],x['mesh'],x['case'],x['sigma_mm'])for x in info)):
        picks=[x for x in info if (x['model'],x['mesh'],x['case'],x['sigma_mm'])==(code,level,i,w)]
        assert len(picks)==2 and {x['component']for x in picks}=={'S20_housing','P26_coupling_ring'}
        k=1/sum(v['compliance_mm_N']for v in picks);ref=data[i]['reference_K_N_mm']
        rows.append(dict(model=code,scale=level,sigma_mm=w,angle_deg=data[i]['angle_after_engagement_deg'],
            pressure_shape='uniform'if not w else 'patches',total_sites=data[i]['pair_count'],energy_K_N_mm=k,lumped_K_N_mm=ref,FE_over_model=k/ref,
            axial_component_of_unit=data[i]['axial_N_per_unit']))
    dest.mkdir(exist_ok=True,parents=True)
    emit(dest/'工作牙分布.csv',rows);emit(dest/'工作牙载荷.json',dict(loads=data,solves=info))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scratch',type=Path)
    p.add_argument('--model',type=Path);p.add_argument('--angles',type=float,nargs='+',default=[150.127,338.127]);p.add_argument('--run',nargs=5);p.add_argument('--report',type=Path)
    x=p.parse_args();work=x.scratch.resolve()
    if x.model:generate(x.model.resolve(),work,x.angles)
    if x.run:
        a,h,k,i,w=x.run;solve(work,a,h,k,int(i),float(w))
    if x.report:report(work,x.report)
