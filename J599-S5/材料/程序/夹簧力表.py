"""On-axis profile with elastic and Coulomb components for one terminal pair."""
from 材料参数 import *
import 夹簧配对 as solver
def one(t):
    solver.load_leaf(t)
    d=np.linspace(11.28,12.48,2401)
    q=[solver.station(k)for k in d]
    cols=['D_mm','leaf_N','elastic_N','energy_Nmm','avg_slope','drag_in_N','drag_out_N','max_leaf_mm']
    a=np.array([[j[k] for k in cols] for j in q])
    first=np.array([sum(u*v for u,v in zip(x['contact_mm'],x['loads_N'])) for x in q])
    suffix='' if t==120 else '_%03d'%t
    np.savetxt(data/('pin'+suffix+'.csv'),a,delimiter=',',comments='',header=','.join(cols),fmt='%.13g')
    np.savetxt(data/('pin_arm'+suffix+'.csv'),np.c_[d,first],delimiter=',',comments='',header='D_mm,single_leaf_radial_first_moment_Nmm',fmt='%.13g')
    flex=np.vstack([x['radial_mm']for x in q])
    np.savetxt(data/('leaf_deflections'+suffix+'.csv'),np.c_[d,flex],header='D_mm,'+','.join(map(str,solver.z)),comments='',delimiter=',',fmt='%.10g')
    u=np.cumsum(np.diff(d)*.5*(a[1:,2]+a[:-1,2]))
    n=B['count'];f=n*(a[:,2]+a[:,5]);w=n*(a[:,6]-a[:,2]);i=f.argmax()
    r=dict(leaf_thickness_mm=t/1000.,probe_diameter_mm=B['pin_d'],mu_pin=B['leaf_mu'],pairs=n,
        first_loaded_row_mm=float(d[np.nonzero(a[:,1]>0)[0][0]]),peak_insertion_depth_mm=float(d[i]),
        max_axial_push_N=float(f[i]),sliding_N=float(f[-1]),sliding_out_N=float(w[-1]),max_axial_pull_N=float(w.max()),
        leaf_N_per_pair=float(a[-1,1]),max_leaf_motion_mm=float(flex.max()),
        min_hood_clearance_mm=float(min(b['min_back_gap_mm']for b in q)),
        max_gap_residual_mm=float(max(b['residual_mm']for b in q)),max_integral_error_Nmm=float(max(abs(u-a[1:,3]))))
    if t==120:
        orig=np.loadtxt(root/'输入/pin_s4.csv',skiprows=1,delimiter=',')
        r['max_abs_s4_diff_by_col']=abs(orig-a).max(0).tolist()
        assert abs(orig-a).max()<1.e-10
        # Preserve the byte identity expected by the registered S4 3D interpolation tensor.
        (data/'pin.csv').write_bytes((root/'输入/pin_s4.csv').read_bytes())
    elif (result/('leaf_%03d_L3.json'%t)).is_file():
        def K(level):return np.array(json.loads((result/('leaf_%03d_L%d.json'%(t,level))).read_text())['K_N_per_mm'])
        diff=abs(K(3)/K(4)-1.)
        r['max_rel_L3_L4_K']=float(max(diff))
        r['max_rel_L3_L4_K_contact_zone']=float(max(diff[solver.ls<=B['leaf_s']+B['leaf_axial_flat']+1.e-8]))
        r['station_at_max_K_diff_mm']=float(solver.ls[diff.argmax()])
    assert r['min_hood_clearance_mm']>0 and r['max_integral_error_Nmm']<1.e-5 and r['max_gap_residual_mm']<1.e-8
    r['sliding_N_diameter_mu_grid']=[]
    for diameter in [*B['pin_d_interval'][:1],B['pin_d'],B['pin_d_interval'][1]]:
        for mu in (.18,.25,.30):
            g=solver.station(14.,diam=diameter,mu=mu)
            r['sliding_N_diameter_mu_grid'].append(dict(diameter_mm=diameter,mu=mu,sliding_N=n*g['drag_out_N']))
    r['sliding_N_E_grid']=[]
    original=solver.Cl.copy()
    for ratio in [.95,1.,1.05]:
        solver.Cl[:]=original/ratio
        v=solver.station(14.)
        r['sliding_N_E_grid'].append(dict(E_MPa=float(ratio*M['pin_E_MPa']),ratio=ratio,sliding_N=float(n*v['drag_out_N'])))
    solver.Cl[:]=original
    print(t,round(f[-1],5),round(f[i],5),r['min_hood_clearance_mm'])
    return r
if __name__=='__main__':dump(result/'22D夹簧载荷.json',[one(t)for t in (120,140,150)])
