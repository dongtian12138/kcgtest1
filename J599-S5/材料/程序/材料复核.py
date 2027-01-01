"""Offline engineering checks on the delivered numeric assets. No solver,
FE executable, proprietary source tree or active project folder is needed."""
from 材料参数 import *
from 屏蔽簧力表 import coverage
import csv,hashlib
def read(path):return json.loads(path.read_text())
def arr(path):return np.loadtxt(path,delimiter=',',skiprows=1)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def table(name):
    v=arr(data/(name+'.csv'))
    assert np.isfinite(v).all() and np.min(np.diff(v[:,0]))>0,(name,'bad abscissa')
    return v
integ=getattr(np,'trapezoid',None) or np.trapz
def save_rows(path,rows):
    with path.open('w')as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def shield():
    a=table('shield');D,e,F,Z=a.T
    assert sha(data/'shield.csv')==sha(data/'shield_moving.csv')
    with np.load(data/'shield_moving.npz',allow_pickle=False)as z:
        X=z['D_mm'];E=z['offset_mm'];U=z['values'];ok=z['valid'].astype(bool)
    n=float(sum(coverage()))
    assert np.allclose(D,X) and U.shape==(201,1001,4)
    assert np.isfinite(U).all() and np.min(U[:,:,:2])>=0 and np.max(np.diff(E))<.005001
    assert np.array_equal(ok[:,0],E<=.1105)
    p=np.divide(U[:,:,1],U[:,:,0],where=U[:,:,0]>0,out=np.zeros_like(U[:,:,0]))
    work=integ(U[:,:,1],X,axis=1)
    errors=abs(work-U[:,-1,3])
    coupled=read(result/'屏蔽簧移动接触.json')
    nonlinear=read(result/'屏蔽簧折算.json')
    checks=read(result/'屏蔽簧变形对照.json')
    ng=float(np.max(p[ok]))
    err_mid=float(abs(U[100,:,:2]*n-a[:,2:]).max())
    err_work=float(errors[ok[:,-1]].max())
    assert err_mid<1.e-8 and err_work<1.e-6 and ng<=1.+1.e-6
    moving={q['case'][:-5]:q for q in coupled}
    nonlinear_F={q['case']:q['nominal_total_radial_N']for q in nonlinear['probes']}
    ans=[]
    for key,v in moving.items():
        x=nonlinear_F[key]
        ans.append(dict(case=key,moving_N=v['plateau_N'],CCX_N=x,rel_plateau_vs_CCX=v['plateau_N']/x-1.,
                   radial_at_D1022_N=v['D1022_radial_N'],elastic_at_D1022_N=v['D1022_elastic_N'],
                   first_contact_row_mm=v['first_touch_row_D_mm'],last_change_row_mm=v['last_change_row_D_mm']))
    save_rows(result/'屏蔽簧独立核对.csv',ans)
    slot=read(result/'shield_09450_107_L3_groove.json')
    tip=arr(result/'shield_09450_107_L3_tip.csv')
    assert slot['node_intersection_count']==0 and slot['min_s_minus_recess_mm']>0
    nominal=float(S['band_outer_r']-S['Rsocket'])
    s_nom=float(np.interp(nominal,tip[:,0],tip[:,1]))
    r_nom=float(np.interp(nominal,tip[:,0],tip[:,4]))
    pin=table('pin')
    return dict(nominal_free_tangent_D_mm=nonlinear['first_geometric_touch_mm'],
       lead_to_nominal_leaf_mm=float(pin[pin[:,1]>0,0].min()-nonlinear['first_geometric_touch_mm']),
       actual_conductivity_verified=False,supported_tabs=n,center_agreement_N=err_mid,
       moving_table_shape=list(U.shape),max_qualified_work_error_Nmm_per_tab=err_work,
       maximum_force_ratio_qualified=ng,maximum_ratio_times_mu022=ng*.22,
       qualified_offset_mm=[float(E[ok[:,0]].min()),float(E[ok[:,0]].max())],
       extrapolation_warning='valid=0 at positive radial offset above +0.1105 mm. Above +0.135 mm the guard continuation is not a conservative elastic response.',
       plateau_N=float(F[-1]),plateau_mu018_N=float(F[-1]*.18),insertion_elastic_work_Nmm=float(integ(Z,D)),
       nonlinear_gauge_N=nonlinear['nominal_total_radial_N'],nominal_s_min_mm=s_nom,
       nominal_edge_overlap_with_old_step_mm=max(0.,8.1-s_nom),new_recess_margin_mm=slot['min_s_minus_recess_mm'],
       representative_radial_overstep_um=1000*max(0.,S['band_base_r']-r_nom),
       max_radial_overstep_um=1000*max(0.,S['band_base_r']-float(tip[:,4].min())),
       max_FEM_shape_displacement_difference_mm_at_given_load=max(x['max_diff_radial_mm']for x in checks),
       max_FEM_shape_relative_difference_at_given_load=max(x['loaded_strip_relative_radial_difference']for x in checks))
def springs():
    main=read(result/'22D夹簧载荷.json')
    ref=read(result/'22D几何非线性.json')
    checks=[]
    for i,v in enumerate(main):
        t=round(v['leaf_thickness_mm']*1000)
        a=table('pin' if t==120 else 'pin_'+str(t))
        f=a[:,2];dp=np.diff(a[:,0]);W=np.cumsum(.5*(f[1:]+f[:-1])*dp)
        assert abs(W-a[1:,3]).max()<1.e-5 and v['min_hood_clearance_mm']>0
        tests=[x for x in ref if abs(1000*x['thickness_mm']-t)<1.e-4]
        assert len(tests)==4
        checks.append(dict(thickness_mm=t/1000.,max_push_128_N=v['max_axial_push_N'],steady_128_N=v['sliding_N'],
          hood_gap_mm=v['min_hood_clearance_mm'],max_work_error_one_pair_Nmm=v['max_integral_error_Nmm'],
          max_relative_displacement_difference=max(abs(x['relative_displacement_difference'])for x in tests),
          max_stress_indicator_MPa=max(x['von_Mises_MPa_percentiles_95_99_100'][-1]for x in tests),
          L3_L4_all_stations_max=v.get('max_rel_L3_L4_K'),L3_L4_at_lip_max=v.get('max_rel_L3_L4_K_contact_zone')))
    return checks
def elastomers():
    gas=table('seal_ring');cross=table('seal_ring_r')
    old=read(root/'输入/胶唇旧网格.json')
    reaction=read(result/'胶唇反力分解.json')
    ret=[];param=[]
    for name in ('empty','socket','populated'):
        D,L,U,R,V=table('lip_'+name).T
        n=B['count'];lo=integ(L,D);hi=integ(R,D)
        m=R.argmin()
        assert abs(L[-1]-R[-1])<1.e-8 and abs(L[0]-R[0])<1.e-8
        assert abs(U[-1]-V[-1])<1.e-8 and abs(U[0]-V[0])<1.e-8 and lo>=hi
        assert abs(D[-1]-S['shoulder'])<1.e-9
        item=next(x for x in reaction if x['tag']==name)
        assert abs(item['aggregate_axial_N']-item['aggregate_gradient_N'])<1.e-5
        meshes=[dict(source=q['id'],mesh=q['mesh'],cycle_work_Nmm=q['cycle_loss_Nmm']*n,min_release_N=q['unloading']['bottom_N_at_1MPa']*n) for q in old if q['id'].startswith('lip_'+name)]
        assert abs(meshes[-1]['min_release_N']-min(R)*n)<1.e-5
        ret.append(dict(variant=name,peak_loading_N=float(max(L)*n),shoulder_N=float(L[-1]*n),minimum_unloading_N=float(min(R)*n),
            D_at_min_mm=float(D[m])if min(R)<0 else None,loading_work_Nmm=float(lo*n),signed_unloading_work_Nmm=float(-hi*n),
            cycle_loss_Nmm=float(n*(lo-hi)),max_reloading_difference_N=float(n*max(R-L)),mesh_history=meshes))
        for G1 in (.8,1.,1.5):
            for G2 in (.8,1.,1.5):
                g=np.interp(D,gas[:,0],gas[:,1],left=0.)
                param.append(dict(variant=name,G_lip_MPa=G1,G_ring_MPa=G2,force_at_shoulder_N=G1*n*L[-1]+G2*gas[-1,1],
                   peak_loading_elastomers_N=max(G1*n*L+G2*g),minimum_release_elastomers_N=min(G1*n*R+G2*g),lip_cycle_Nmm=G1*n*(lo-hi)))
    save_rows(result/'界面与周边胶模量.csv',param)
    ablation=[]
    for f in sorted(result.glob('环口_*L3_n120.csv')):
        x=arr(f);d=x[:,0];r=x[:,1]*B['count']
        assert min(x[:,3])>0 and max(x[:,5])<5.e-7 and max(x[:,6])<1.e-5
        ablation.append(dict(case=f.stem,min_N=float(min(r)),D_at_min_mm=float(d[r.argmin()])if min(r)<0 else None,
            loss_Nmm=float(integ(r,d)),max_penetration_um=1000*float(max(x[:,4]))))
    return dict(lips=ret,ring_shoulder_N=float(gas[-1,1]),ring_alt_volumetric_shoulder_N=float(cross[-1,1]),
                ring_integral_error_Nmm=float(integ(gas[:,1],gas[:,0])-gas[-1,2]),
                coarse_mesh_causal_controls=ablation,pressure_perturbations=[read(x) for x in sorted(result.glob('反肩扰动_*.json'))])
def run():
    q=dict(shield=shield(),clips=springs(),elastomers=elastomers())
    dump(result/'材料摘要.json',q)
    print(q['shield']);print(*q['clips'],sep='\n')
if __name__=='__main__':run()
