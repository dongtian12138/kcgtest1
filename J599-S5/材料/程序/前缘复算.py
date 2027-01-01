"""Inspect true nodal motion of the free end, including longitudinal drift."""
from 材料参数 import *
from 二次单元 import ccx
import subprocess as sp
import sys
def run(key='shield_09450_107_L3',read=False):
    folder=build/key
    txt=(folder/'arch_shield.inp').read_text()
    node=txt.split('*ELEMENT')[0].splitlines()[1:]
    ids=np.array([int(x.split(',')[0])for x in node])
    xyz=np.array([[float(y)for y in x.split(',')[1:]]for x in node])
    mask=(xyz[:,2]<8.36)
    ids=ids[mask];xyz=xyz[mask]
    job='tip'
    (folder/(job+'.inp')).write_text(txt.replace('*STEP,NLGEOM','*NSET,NSET=EDGE\n'+'\n'.join(map(str,ids))+'\n*STEP,NLGEOM').replace('NSET=TAB,FREQUENCY=1','NSET=EDGE,FREQUENCY=1'))
    if not read:
        s=sp.run([ccx,'-i',job],cwd=folder,capture_output=True,text=True)
        (folder/(job+'.log')).write_text(s.stdout+s.stderr)
        if s.returncode or 'Job finished' not in s.stdout:raise RuntimeError(s.stdout[-1100:])
    f=folder/(job+'.dat')
    rows=[];H=[]
    for block in f.read_text().lower().split('displacements')[1:]:
        u=block.split('total force')[0]
        t=.36*float(u.splitlines()[0].split()[-1])
        W={int(x.split()[0]):[float(y)for y in x.split()[1:]]for x in u.splitlines()[1:]if len(x.split())==4}
        x=xyz+np.array([W[k] for k in ids])
        s=x[:,2]
        r=np.linalg.norm(x[:,:2],axis=1)
        R=S.get('Rguide',17.83715)
        j=np.argmin(np.where(r<=R,s,np.inf))
        overlap=s[(r<=R)&(r>=17.35-1.e-5)]
        # Check the new front shoulder relief as a swept envelope of the deformed nose.
        through=s<=8.060000
        under=r>=17.600000
        H.append([float(t),float(max(r[through],default=0)),float(min(s[under],default=30.)),
                  int((through&under).sum()),float(np.maximum(s-8.06,17.60-r).min())])
        rows.append([t,min(s),r[np.argmin(s)],min(overlap),r.min(),r.max()])
    H=np.array(H)
    assert H[:,3].max()==0
    dump(result/(key+'_groove.json'),dict(count_nodes_per_step=len(ids),steps=len(H),max_R_at_or_below_s806_mm=float(H[:,1].max()),
         min_s_outside_R176_mm=float(H[:,2].min()),node_intersection_count=int(H[:,3].sum()),
         min_inf_distance_to_ledge_mm=float(H[:,4].min()),min_s_minus_recess_mm=float(min(x[1] for x in rows)-7.96)))
    a=np.array(rows)
    np.savetxt(result/(key+'_tip.csv'),a,header='stroke_mm,s_min_mm,R_at_s_min_mm,s_min_above_housing_mm,R_min_mm,R_max_mm',comments='',delimiter=',',fmt='%.12g')
    print(key,'smin',a[:,1].min(),'s_nominal',np.interp(.2495,a[:,0],a[:,1]),'R_min',a[:,4].min())
if __name__=='__main__':
    for arg in sys.argv[1:]:run(arg,os.getenv('EMI_READ_ONLY')=='1')
