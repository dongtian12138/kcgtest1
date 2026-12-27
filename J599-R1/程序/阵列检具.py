from j599.insert import *
import json,math,csv
from j599 import data
from scipy.spatial.transform import Rotation
out=data.parent/'验证/力学'
def main():
    # An insert-only, independent metrology station: no shell, ring, jaw, program or cable.
    D=12.62
    q=array_wrench(D,sliding=1);f=array_wrench(D,sliding=-1)
    assert q['engaged_leaves_cells']==128
    assert np.linalg.norm(q['force_N']+f['force_N'])<1.e-7 and np.linalg.norm(q['moment_Nmm']+f['moment_Nmm'])<1.e-7
    assert abs(q['force_N'][2]-128*axial(D)['drag_N'])<1.e-8
    assert np.linalg.norm(q['force_N'][:2])<1.e-7
    assert abs(q['moment_Nmm'][0]-q['force_N'][2]*read_axes()[:,1].mean())<1.e-6
    # Permuting tiny transverse center errors is independent of the control experiments.
    rng=np.random.default_rng(38999156)
    err=rng.normal(0,.008,size=(128,2))
    R=Rotation.from_rotvec([.0001,-.0003,.0006]).as_matrix()
    tilted=array_wrench(D,R=R,pattern_error=err,sliding=0)
    t=array_wrench(D,R=R,pattern_error=err,sliding=1)
    back=array_wrench(D,R=R,pattern_error=err,sliding=-1)
    assert np.max(abs(t['per_contact']+back['per_contact']-2*tilted['per_contact']))<1e-7
    assert np.linalg.norm(t['force_N']-t['per_contact'][:,:3].sum(0))<1.e-10
    bad=array_wrench(10.95,xy=(.76,0.))
    assert bad['blocked']
    try:array_wrench(10.95,xy=(2.5,0.))
    except ValueError:rejected=True
    else:rejected=False
    assert rejected
    np.savetxt(out/'阵列分量.csv',np.c_[np.arange(1,129),err,t['per_contact']],delimiter=',',
       header='index,hole_dx,hole_dy,Fx_N,Fy_N,Fz_N,Mx_Nmm,My_Nmm,Mz_Nmm,sliding_drag_N,energy_Nmm,leaves_N,lips_N,max_deflect_mm,root_moment_Nmm',comments='')
    def info(r):
        return {k:v.tolist() if hasattr(v,'tolist') else v for k,v in r.items() if k!='per_contact'}
    a=dict(D_mm=D,aligned=info(q),offset_and_tilt=info(t),blocked_face=info(bad),wrong_pair_rejected=rejected)
    (out/'阵列报告.json').write_text(json.dumps(a,indent=2))
    print(a)
if __name__=='__main__':main()
