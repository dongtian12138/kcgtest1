"""Gage contact and FE-reduced contact checks, no assembly experiment."""
from j599.reduced import *
import pandas as pd
from scipy.optimize import brentq
from pathlib import Path
out=data.parent/'验证/力学'
def report():
    def touch(q):
        l,h=q
        for i in range(45):
            D=(l+h)/2
            if cell(D)['leaf_sum_N']<=1.e-9:l=D
            else:h=D
        return h
    # The indication for a flat-ended pin and the rounded normal pin are distinct.
    sear=B['leaf_start']+(B['leaf_mouth_r']-B['pin_d']/2)*(B['leaf_s']-B['leaf_start'])/(B['leaf_mouth_r']-B['leaf_r'])
    emi=brentq(lambda z:float(shield_r(z-S['entry_chamfer'])-S['Rsocket']),8.91,10.05)
    onset=touch((10.9,12.3))
    stat=dict(EMI_onset_mm=emi,flat_pin_gauge_at_C_mm=sear,rounded_pin_first_leaf_mm=onset,
              EMI_advance_mm=onset-emi,minimum_ref_mm=1.02,
              entrance_radial_mm=(B['entry_d']-B['pin_d'])/2,bore_radial_mm=(B['bore_d']-B['pin_d'])/2,
              hood_radial_mm=(B['cup_throat_d']-B['pin_d'])/2,old_bore_radial_mm=.46355-.37211)
    assert onset-emi>=1.02 and sear<=3.25
    print(stat,flush=True)
    rows=[];curve=[]
    for d,gage in [(.7493,True),(.75184,True),(.77216,True),(.7747,True),(.7700,False)]:
        steps=np.linspace(11.35,12.38,231)
        z=[]
        for D in steps:
            v=axial(D,diam=d,gauge=gage)
            z.append(v)
            curve.append(dict(D_mm=D,diam_mm=d,gage=gage,**{k:v[k] for k in ['leaf_sum_N','insert_N','withdraw_N','elastic_axial_N','energy_Nmm','drag_N','backing_N']}))
        free=cell(13.,diam=d,gauge=gage,debug=True)
        radius=max(leaf_outer(ls)+np.max(free['leaf_deflection_mm'],axis=0))
        rows.append(dict(diameter=d,gage=gage,sliding_mu=B['leaf_mu'],max_in_N=max(t['insert_N'] for t in z),
                   sliding_out_N=free['drag_N'],peak_leaf_N=free['leaf_peak_N'],sum_leaf_N=free['leaf_sum_N'],
                   outer_radius_mm=radius,hood_clearance_mm=B['cup_shell_inner']-radius,backing_N=free['backing_N']))
    pd.DataFrame(curve).to_csv(out/'单触件量规行程.csv',index=False)
    f=0.7*4.4482216152605/16
    stat['gauge']=dict(test='Historical size 22 initial force reference. Not a product qualification.',
      separation_min_N=f,engagement_max_average_N=9.5*4.4482216152605/16,engagement_max_N=12*4.4482216152605/16,
      separation_gap_at_mu025_N=rows[0]['sliding_out_N']-f,
      mu_static_at_min_gauge_required=f/rows[0]['sum_leaf_N'],nominal_contacts=rows)
    print(stat['gauge'],flush=True)
    # Sensitivity to retention uncertainty, not a command to adjust a control set point.
    varied=[]
    for x in [0.,.02,.04,.06,.08,.1]:
        for D in [10.91,11.67,12.35,13.845,15.0114]:
            for mode,pair in [('clamped',None),('moderate',(200.,1600.)),('soft',(80.,550.))]:
                t=axial(D,offset=(x,0.),root_spring=pair)
                varied.append(dict(D_mm=D,offset_mm=x,support=mode,lateral_N=t['lateral_N'][0],
                        tip_bend_um=t['lever_deflection_mm']*1000,drag_N=t['drag_N'],input_N=t['insert_N'],
                        bore_N=t['bore_N'],hood_N=t['hood_N'],spring_N=t['leaf_sum_N'],outer_stop_N=t['backing_N'],
                        clamp_stress_estimate_MPa=t['pin_support_moment_Nmm']*32/(np.pi*B['pin_d']**3)))
    pd.DataFrame(varied).to_csv(out/'安装支承敏感性.csv',index=False)
    rng=np.random.default_rng(58779);accept=[]
    for j in range(124):
        D=rng.uniform(10.35,S['shoulder']);xy=rng.uniform(-.057,.057,size=2)
        tilt=rng.uniform(-.00065,.00065,size=2)
        def at(x):return cell(D,offset=x,tilt=tilt)
        v=at(xy);neg=cell(D,offset=-xy,tilt=-tilt)
        assert not v['blocked']
        delta=np.array([1.e-6,0.])
        grad=(at(xy+delta)['energy_Nmm']-at(xy-delta)['energy_Nmm'])/2.e-6
        accept.append(dict(D_mm=D,x_mm=xy[0],y_mm=xy[1],tilt_x=tilt[0],tilt_y=tilt[1],
               compression_energy_Nmm=v['energy_Nmm'],constraint_residual_mm=v['gap_residual_mm'],dual_Nmm=v['duality_Nmm'],
               mirrored_force_error_N=np.linalg.norm(np.asarray(v['lateral_N'])+np.asarray(neg['lateral_N'])),
               x_force_N=v['lateral_N'][0],virtual_work_error_N=abs(v['lateral_N'][0]-grad),
               passive_drag_N=v['drag_N']))
    q=pd.DataFrame(accept);q.to_csv(out/'单针功与对称性.csv',index=False)
    stat['random']=dict(count=len(q),gap_mm=q.constraint_residual_mm.max(),max_duality_Nmm=q.dual_Nmm.max(),
       mirror_N=q.mirrored_force_error_N.max(),min_drag_N=q.passive_drag_N.min(),grad_N=q.virtual_work_error_N.max(),
       grad_p95_N=q.virtual_work_error_N.quantile(.95))
    print(stat['random'],flush=True)
    # One representative dry-contact working position for the whole populated pattern.
    ref=rows[-1]
    stat['aligned_128_only_N']=128*ref['sliding_out_N']
    assert max(x['backing_N'] for x in rows)<1.e-8 and q.passive_drag_N.min()>=0. and q.mirrored_force_error_N.max()<1.e-5
    (out/'单针报告.json').write_text(json.dumps(stat,indent=2))
if __name__=='__main__':report()

