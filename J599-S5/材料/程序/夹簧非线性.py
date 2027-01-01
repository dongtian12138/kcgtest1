"""Check small-strain reduction against a large-displacement single leaf.
The same finite patch and clamp as the linear compliance calculation are used.
Elastic material only. This is not a proof of fatigue life, yield or plating life.
"""
from pathlib import Path
import os,sys,subprocess as sp,json,numpy as np
from 材料参数 import *
from 二次单元 import ccx as exe
import 夹簧配对 as solver
def test(thickness,case,depth,sign):
    folder=build/('leaf_%d_nonlinear'%thickness)
    kin=build/('leaf_%d_L4'%thickness)
    p=folder/case;p.mkdir(parents=True,exist_ok=True)
    solver.load_leaf(thickness)
    z=np.load(kin/'weights.npz')
    d=B['pin_d']
    trial=solver.station(depth,d)
    mu=B['leaf_mu']
    slope=trial['avg_slope']
    friction=(-slope-sign*mu)/(1-sign*mu*slope) if sign else 0.
    point=trial['contact_mm']
    assert len(point)==1
    i=int(np.argmin(abs(z['z']-point[0])));assert abs(z['z'][i]-point[0])<1.e-9
    force=trial['leaf_N']/B['leaf_count'];w=z['W'][i];mask=w>1.e-13;tags=z['tags'][mask];wt=w[mask];assert abs(wt.sum()-1.)<1.e-9
    a=(kin/'unit.inp').read_text()
    read='*NSET,NSET=READ\n'+''.join('%d\n'%k for k in tags)
    history='*STEP,NLGEOM,INC=20\n*STATIC\n0.5,1.,1.e-6,0.5\n*CLOAD\n'
    for tag,v in zip(tags,wt):
        history+='%d,1,%.13g\n'%(tag,force*v)
        if friction:history+='%d,3,%.13g\n'%(tag,friction*force*v)
    history+='*NODE PRINT,NSET=READ,FREQUENCY=20\nU\n*NODE PRINT,NSET=FIXED,TOTALS=ONLY\nRF\n*EL PRINT,ELSET=WHOLE\nS\n*END STEP\n'
    job='press'
    (p/(job+'.inp')).write_text(a+read+history)
    res=sp.run([exe,'-i',job],cwd=p,text=True,capture_output=True)
    (p/'run.log').write_text(res.stdout+res.stderr)
    if res.returncode or 'Job finished'not in res.stdout:raise RuntimeError(res.stdout[-500:])
    st=(p/(job+'.dat')).read_text().lower().rsplit('displacements',1)[-1]
    u={}
    for line in st.split('total force')[0].splitlines():
        r=line.split()
        if len(r)==4 and r[0].isdigit():u[int(r[0])]=list(map(float,r[1:]))
    dp=wt@np.array([u[tag]for tag in tags])
    rr=st.split('total force',1)[1].split('stresses',1)
    reaction=np.fromstring(rr[0].split('\n',1)[1],sep=' ')
    assert reaction.shape==(3,)and abs(reaction[0]+force)<1.e-5
    rows=np.array([[float(k)for k in l.split()[2:8]]for l in rr[1].splitlines()if (len(l.split())>=8 and l.split()[0].isdigit())])
    x,y,z0,a,b,c=rows.T
    vm=np.sqrt(.5*((x-y)**2+(y-z0)**2+(z0-x)**2)+3*(a*a+b*b+c*c))
    target=trial['radial_mm'][i]
    q=dict(case=case,thickness_mm=thickness/1000.,D_mm=depth,diameter_mm=d,reduction_N=force,friction_component_ratio=friction,
         target_station_mm=point[0],mean_motion_mm=dp.tolist(),linear_displacement_mm=float(target),
         relative_displacement_difference=float(dp[0]/target-1.),reaction_N=reaction.tolist(),
         integration_points=len(vm),von_Mises_MPa_percentiles_95_99_100=np.percentile(vm,[95,99,100]).tolist())
    print(q,flush=True)
    return q
if __name__=='__main__':
    out=[]
    for t in [120,140,150]:
        for name,D,sign in [('fitted',14.,0),('insertion',11.8895,1),('sliding',14.,1),('extraction',14.,-1)]:
            out.append(test(t,name,D,sign))
            dump(result/'22D几何非线性.json',out)
