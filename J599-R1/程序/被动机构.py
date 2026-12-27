"""Independent fixture reports. The preload calculation is an algebraic sensitivity estimate, not a simulation of a process."""
import numpy as np, pandas as pd, math,json,itertools
from j599 import data,config
from j599.components import *
from j599.lock import period,profile
from j599.helix import pair,backlash,LEAD
from j599.reduced import cell,shield_one
root=data.parent;out=root/'验证/力学'
def lock_report():
    # Keep registration away from exact nondifferentiabilities when checking the gradient.
    theta=(np.arange(2400)+.3187)*(period/2400);k=detent(theta)
    e=1.e-7
    grad=(detent(theta+e)['energy_Nmm']-detent(theta-e)['energy_Nmm'])/(2*e)
    tau=detent(theta,mu=0.)
    err=np.max(abs(grad-tau['elastic_Nmm']))
    assert err<1.e-4,err
    assert np.all(k['forward_Nmm']-grad>=-1.e-4) and np.all(k['reverse_Nmm']-grad<=1.e-4)
    assert np.max(abs(detent(theta+period/2)['energy_Nmm']-k['energy_Nmm']))<1.e-10
    report={}
    report.update(detent_period_deg=math.degrees(period/2),work_gradient_error_Nmm=float(err),
             dry_resistance_min_max_Nm=(np.array([min(k['forward_Nmm']),max(k['forward_Nmm'])])*1.e-3).tolist(),
             mean_sliding_resistance_Nm=np.mean(k['forward_Nmm'])*.001)
    pd.DataFrame(dict(theta_rad=theta,**k)).to_csv(out/'防松一周期.csv',index=False)
    forwire=[]
    for mu in [0.,.08,.20,.30,.45]:
        for spring in [25.0,G['normal_k_N_per_mm'],85.]:
            r=detent(theta,mu=mu,spring=spring)
            forwire.append(dict(mu=mu,spring_N_mm=spring,max_Nm=max(r['forward_Nmm'])*.001,min_Nm=min(r['forward_Nmm'])*.001,
                          mean_Nm=np.mean(r['forward_Nmm'])*.001))
    pd.DataFrame(forwire).to_csv(out/'防松敏感性.csv',index=False)
    # Engagement at the shoulder is referenced to the loaded (forward) ring end.
    g=Clearance()
    angles=np.arange(0,120.,.1)
    begin=np.array([g.first(math.radians(a)) for a in angles])
    support=[]
    for travel in S['ring_travel_variants']:
        support.append(dict(free_stroke_mm=travel,fore_min_mm=begin.min(),fore_max_mm=begin.max(),aft_min_mm=begin.min()+travel,aft_max_mm=begin.max()+travel,
                            cover_forward_mm=collar(S['shoulder'],0.,travel)['red_band_cover_mm'],
                            cover_at_mid_mm=collar(S['shoulder'],travel*.5,travel)['red_band_cover_mm'],
                            cover_retracted_mm=collar(S['shoulder'],travel,travel)['red_band_cover_mm']))
    pd.DataFrame(support).to_csv(out/'空程与遮盖.csv',index=False)
    pd.DataFrame(dict(cw_deg=angles,fore_D_mm=begin,mid_D_mm=begin+.5,aft_D_mm=begin+1.)).to_csv(out/'首碰相位.csv',index=False)
    report.update(first_contact_range_mm=[min(begin),max(begin)],unloaded_total_stroke_mm=S['ring_free_travel'],
             axial_backlash_mm=g.backlash,angular_backlash_deg=360*g.backlash/LEAD,
             shoulder_projection_mm=S['shoulder']-S['ring_front'],
             red_coverage_at_seal_contact_mm=collar(S['seal_initial'],0.)['red_band_cover_mm'],
             red_coverage_margin_end_mm=collar(S['shoulder'],0.)['red_band_cover_mm'],
             old_forward_if_midpoint_anchored_mm=S['shoulder']-S['ring_front']+.5)
    return report

def dims():
    g=Clearance()
    # Independent limit corners, no probability attached to the machining envelope.
    pairs=[];th=config['thread']
    for j in itertools.product([0,1],repeat=6):
        r=[[th[lab][key][j[3*a+i]]*12.7 for i,key in enumerate(('minor','pitch','major'))] for a,lab in enumerate(['BB_in','DD_in'])]
        e,b=pair(*r);z=backlash(e,b)
        assert all(t.width(t.minor)>0 and t.width(t.major)<P/2 for t in [e,b])
        pairs.append([*map(float,r[0]),*map(float,r[1]),z,b.minor-e.minor,b.major-e.major,e.major-b.minor])
    r=np.array(pairs)
    assert r[:,6:].min()>0
    np.savetxt(root/'验证/几何/螺纹公差包络.csv',r,delimiter=',',fmt='%.10g',
          header='BB_minor_R,BB_pitch_R,BB_major_R,DD_minor_R,DD_pitch_R,DD_major_R,axial_backlash,root1,root2,flank_span',comments='')
    bounds={name:[float(min(r[:,i])),float(max(r[:,i]))] for i,name in enumerate(['axial_backlash','root_BB','root_DD','flank_span'],6)}
    assert np.allclose(backlash(g.a,g.b),(g.b.pitch_r-g.a.pitch_r)*2*math.tan(math.pi/6))
    tol=angular_slack()
    assert min(tol)>.4 and min(tol)<.46
    return dict(BB_D_mm=(np.array(th['external_radius'])*2).tolist(),DD_D_mm=(np.array(th['internal_radius'])*2).tolist(),independent_diameters_mm=bounds,
        master_yaw_deg=tol[0],limit_yaw_deg=min(tol),
        yaw_worst_size_only_deg=min(angular_slack([2.57]+[1.35]*4,[3.17]+[1.57]*4,37.85/2)),
        yaw_best_size_only_deg=min(angular_slack([2.41]+[1.19]*4,[3.33]+[1.73]*4,37.57/2)),
        nominal_guide_gap_mm=S['Rsocket']-S['Rguide'],guide_bounds_mm=[(35.84-35.77)/2,(35.99-35.61)/2],
        nominal_height_gap_mm=S['Rslot']-S['Roverkey'],key_height_bounds_mm=[(37.92-37.85)/2,(38.20-37.57)/2],
        key_length_mm=S['key_rear']-S['key_front'],seal_to_shoulder_mm=S['shoulder']-S['seal_initial'],
        mounting_land_min_mm=S['flange_width']/2-(sum(S['flange_hole_pitch'])/4+S['flange_slot_width']/2+(S['flange_slot_total']-S['flange_slot_width'])/2/math.sqrt(2)))

def shield_table():
    curves=[];x=S['band_outer_r']-S['Rsocket']
    for i in [1,2,3]:
        a=pd.read_csv(out/('屏蔽簧压缩_L%d.csv'%i))
        a=a[['stroke_mm','CCX_N','linear_N','base_N','balance_N']].copy()
        a.loc[-1,:]=0.;a=a.sort_values('stroke_mm')
        assert a.balance_N.abs().max()<3.e-5
        curves.append({k:float(np.interp(x,a.stroke_mm,a[k])) for k in ['CCX_N','linear_N','base_N']})
    a[['stroke_mm','CCX_N','base_N']].to_csv(data/'力学'/'shield_radial.csv',index=False)
    nominal=shield_force(x)
    assert abs(nominal-curves[-1]['CCX_N'])<1.e-9
    return dict(nominal_compression_mm=x,levels=curves,axial_running_mu_023_N=nominal*S['band_segments']*.23)
def loads():
    a=shield_table()
    pin=cell(12.62)['drag_N']*128
    face=seal(S['shoulder'],'lip')['force_N']*128
    ring=seal(S['shoulder'],'ring')['force_N']
    q=[]
    # Forces at a straight contact land and at the seal end are kept separate.
    # The static torque envelope is shown for independently specified axial loads.
    for F in [0.,25.,50.,100.,150.,200.,250.,300.]:
        for mt,mb in [(0.,0.),(.08,.08),(.15,.12),(.25,.15),(.45,.20)]:
            t=static_effort(F,mt,mb,np.linspace(0.,period,721,endpoint=False))
            plus=t['tighten_Nm'];back=t['unseat_Nm']
            q.append(dict(axial_N=F,mu_thread=mt,mu_face=mb,thread_Nm=t['screw_torque_Nm'],shoulder_Nm=t['bearing_torque_Nm'],
              forward_min_Nm=min(plus),forward_max_Nm=max(plus),reverse_min_Nm=min(back),reverse_max_Nm=max(back)))
    pd.DataFrame(q).to_csv(out/'轴向载荷与环转矩.csv',index=False)
    return dict(shield=a,aligned_128_slider_friction_N=pin,perimeter_final_N_per_MPa=ring,face_128_final_N_per_MPa=face,
                note='These are separate component gauges. The detent geometry, friction, support and shear modulus have no hardware calibration.')
if __name__=='__main__':
    final=dict(guides=dims(),bearing=lock_report(),loads=loads())
    (out/'被动件.json').write_text(json.dumps(final,indent=2))
    print(final['guides'],final['bearing'])
