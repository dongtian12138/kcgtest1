"""Load the L3 C3D10 mesh with the condensed moving-contact load pattern.
This is a geometrically nonlinear displacement check under the same load,
not a second solution of the contact inequalities at prescribed D.
"""
from 材料参数 import *
from 移动校核 import Coupled
from 二次单元 import ccx
from scipy.optimize import brentq
import subprocess as sp
def test(z,D):
    q=brentq(lambda s:z.sweep(s)[0]-D,D-.46,D-.26,xtol=1.e-10)
    a=z.sweep(q,details=True)
    key=z.key.removesuffix('_flex')
    src=build/key
    folder=build/'shield_check'/('%d'%round(100*D));folder.mkdir(exist_ok=True,parents=True)
    weights=np.load(src/'weights.npz')
    W=weights['W'];tags=weights['tags']
    load=np.array([a['cr']@W,a['cz']@W])
    txt=(src/'unit.inp').read_text()
    txt+='*STEP,NLGEOM,INC=40\n*STATIC\n0.5,1.,1.e-6,0.5\n*CLOAD\n'
    for axis,f in zip([1,3],load):
        txt+=''.join('%d,%d,%.14g\n'%(t,axis,v)for t,v in zip(tags,f)if abs(v)>1.e-14)
    txt+='*NODE PRINT,NSET=ALLN,FREQUENCY=50\nU\n*NODE PRINT,NSET=FIXED,TOTALS=ONLY\nRF\n*EL PRINT,ELSET=WHOLE\nS\n*END STEP\n'
    (folder/'gauge.inp').write_text(txt)
    run=sp.run([ccx,'-i','gauge'],cwd=folder,capture_output=True,text=True)
    (folder/'gauge.log').write_text(run.stdout+run.stderr)
    if run.returncode or 'Job finished' not in run.stdout:raise RuntimeError(run.stdout[-1000:])
    raw=(folder/'gauge.dat').read_text().lower().rsplit('displacements',1)[-1]
    disp=np.zeros((1+int(tags.max()),3))
    for line in raw.split('total force')[0].splitlines():
        k=line.split()
        if len(k)==4 and k[0].isdigit():disp[int(k[0])]=list(map(float,k[1:]))
    rf,stress=raw.split('total force',1)[1].split('stresses',1)
    reaction=np.fromstring(rf.split('\n',1)[1],sep=' ')
    assert reaction.shape==(3,) and np.max(abs(reaction[[0,2]]+load.sum(1)))<1.e-5
    rows=np.asarray([[float(k)for k in l.split()[2:8]]for l in stress.splitlines()if (len(l.split())>=8 and l.split()[0].isdigit())])
    x,y,w,l,b,c=rows.T
    vm=np.sqrt(.5*((x-y)**2+(y-w)**2+(w-x)**2)+3*(l*l+b*b+c*c))
    ur,uz=(W@disp[tags])[:,[0,2]].T
    target=a['ur']-a['cr']/3000.
    out=dict(D_mm=D,material_coordinate_mm=float(q),Fr_N=float(a['Fr']),Fz_N=float(a['Fz']),inner_support_N=float(a['tip_support']),
             peak_radial_mm=float(max(abs(target))),peak_axial_mm=float(max(abs(a['uz']))),
             max_diff_radial_mm=float(max(abs(ur-target))),max_diff_axial_mm=float(max(abs(uz-a['uz']))),
             loaded_strip_relative_radial_difference=float(max(abs(ur-target))/max(abs(target))),
             stress_MPa_95_99_max=np.percentile(vm,[95.,99.,100.]).tolist())
    print(out,flush=True)
    return out
if __name__=='__main__':
    z=Coupled();out=[]
    for D in [10.22,11.50,9.75,9.56]:
        out.append(test(z,D))
        dump(result/'屏蔽簧变形对照.json',out)
