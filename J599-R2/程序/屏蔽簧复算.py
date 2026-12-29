"""Re-evaluate the unchanged isolated R1 arch and compare the supplied force table.
The shell friction and the slot coverage are applied later, never in this input deck.
"""
from pathlib import Path
import numpy as np,os,sys,shutil,subprocess as sp,json
from j599 import data
root=data.parent
ccx=os.environ.get('J599_CCX',str(Path.home()/'.local/bin/connector-ccx'))
def run():
    dst=root/'构建/FEM/emi';dst.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(root/'程序/检具/EMI.inp',dst/'emi.inp')
    with (dst/'run.log').open('w')as q:sp.run([ccx,'-i','emi'],cwd=dst,stdout=q,stderr=sp.STDOUT,check=True)
    lines=(dst/'emi.dat').read_text().lower().split('displacements')[1:]
    rows=[[0.,0.,0.]];errs=[]
    for block in lines:
        parts=block.split('total force')
        d=.36*float(parts[0].splitlines()[0].split()[-1])
        reactions=np.array([list(map(float,q.split('increment')[0].split()[-3:]))for q in parts[1:]])
        assert reactions.shape==(3,3)
        rows.append([d,abs(reactions[0,0]),reactions[2,0]])
        errs.append(float(np.linalg.norm(reactions.sum(0))))
    ref=np.loadtxt(data/'力学/shield_radial.csv',skiprows=1,delimiter=',')
    rows=np.array(rows)
    d=np.linspace(0,.36,401)
    diff=abs(np.interp(d,rows[:,0],rows[:,1])-np.interp(d,ref[:,0],ref[:,1]))
    r=dict(points=len(rows),max_interpolated_diff_N=float(diff.max()),max_equilibrium_residual_N=max(errs),
        max_travel_mm=rows[-1,0],full_stroke_reaction_N=rows[-1,1],thickness_mm=.107)
    print(r,flush=True)
    (root/'验证/力学/屏蔽簧复算.json').write_text(json.dumps(r,indent=2))
    assert diff.max()<.01 and max(errs)<.001
if __name__=='__main__':run()
