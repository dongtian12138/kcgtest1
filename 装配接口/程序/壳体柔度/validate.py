"""Cross-check one projected compliance with a separate CalculiX solve."""
from pathlib import Path
import numpy as np,subprocess as sp,json,re,os,sys
def run(level,k):
    point=level/k
    d=np.load(str(point)+'_check.npz')
    p,e,forces,hold=d['p'],d['e'],d['load'],d['fixed']
    dest=level/(k+'_ccx');dest.mkdir(exist_ok=True)
    ids=np.flatnonzero(np.linalg.norm(forces,axis=1)>0)
    with (dest/'part.inp').open('w')as f:
        f.write('*HEADING\nLinear unit-load comparison, mm, N\n*NODE\n')
        for i,x in enumerate(p):
            f.write('%d, %.11g, %.11g, %.11g\n'%(i+1,*x))
        f.write('*ELEMENT, TYPE=C3D4, ELSET=SOLID\n')
        for i,t in enumerate(e):f.write('%d,%d,%d,%d,%d\n'%(i+1,*(t+1)))
        f.write('*MATERIAL,NAME=REFERENCE\n*ELASTIC\n68900.,0.33\n*SOLID SECTION,ELSET=SOLID,MATERIAL=REFERENCE\n')
        f.write('*BOUNDARY\n')
        for i in np.flatnonzero(hold):f.write(f'{i+1},1,3\n')
        f.write('*NSET,NSET=TARGET\n')
        for i in ids:f.write(f'{i+1}\n')
        f.write('*STEP\n*STATIC\n*CLOAD\n')
        for i in ids:
          for j,v in enumerate(forces[i]):
            if v!=0:f.write(f'{i+1},{j+1},{v:.10g}\n')
        f.write('*NODE PRINT,NSET=TARGET\nU\n*END STEP\n')
    exe=os.environ.get('J599_CCX','ccx')
    with (dest/'result.log').open('w')as o:
        sp.run([exe,'-i','part'],cwd=dest,stdout=o,stderr=sp.STDOUT,env={**os.environ,'CCX_NPROC_RESULTS':'1','CCX_NPROC_EQUATION_SOLVER':'1','OMP_NUM_THREADS':'1'},check=True)
    buf=(dest/'result.log').read_text(errors='replace')
    assert 'Job finished' in buf and '*ERROR'not in buf
    lines=(dest/'part.dat').read_text().splitlines()
    U={int(t[0])-1:np.array(t[1:],float)for s in lines if len(t:=s.split())==4 and t[0].isdigit()}
    assert len(U)==len(ids)
    proj=sum(float(U[i]@forces[i])for i in ids)
    other=json.loads(point.with_suffix('.json').read_text())['results']['guided']['compliance_mm_N'][1][1][1]
    rec=dict(mesh=k,step=level.name,unit_N=1.,nodes=len(p),cload_n=len(ids),calculated_mm=other,ccx_mm=proj,relative_abs=abs(other/proj-1),warnings=buf.count('*WARNING'))
    (level/(k+'_ccx.json')).write_text(json.dumps(rec,indent=2)+'\n')
    print(rec)
    assert rec['relative_abs']<1.e-4
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
