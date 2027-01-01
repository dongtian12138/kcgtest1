"""几何合成、力矩虚功、储能闭合、材料支路和采样敏感性独立复核。"""
from pathlib import Path
from dataclasses import replace
import argparse
import math
import json
import numpy as np

from 同轴工具 import (D,DEFAULT,DEG,RATE,earlier,check,sha,put,csv_write,
                    first,zeros,cadence,slope_arm,lift,intervals,prepare)
from 单头与空程 import reversal_leg


def composite():
    """按两面几何的最大重叠独立重算。覆盖变号点、坡顶和过渡边界。"""
    r = D.L
    H = r['height']
    k = r['slope_mm_per_deg']
    a = r['face_land_half_deg']
    lam = r['face_blend_deg']
    def face(t):
        z = np.maximum(0.,abs(t)-a)
        return np.maximum(0.,H-k*np.where(z<=lam,z*z/(2*lam),z-.5*lam))
    u = np.unique(np.r_[np.linspace(0.,6.,1201),2*a,2*(a+lam),r['half_width_deg']])
    z = np.linspace(-7.,7.,2801)
    geometric = []
    for t in u:
        e = np.r_[z,t*.5,t]
        geometric.append(np.max(face(e)+face(t-e))-H)
    nominal = lift(np.radians(u-r['phase_deg']))
    assert max(abs(geometric-nominal))<1e-11
    # Check a work-conjugate incremental displacement with axial and angular parts.
    unit = np.array([.3,-.7,.24])
    rc = r['radius']
    angle = np.radians(np.array([-4.2,-2.,-.5,0.,.5,2.,4.2])-r['phase_deg'])
    sgn = np.sign(angle+math.radians(r['phase_deg']))
    z = np.maximum(0.,abs(angle*DEG+r['phase_deg'])-2*a)
    s = -sgn*k*DEG*np.minimum(1.,z/(2*lam))
    f = 1./np.hypot(1.,s/rc)
    b = f*s/rc
    n = np.stack([-f,f,-f*s],axis=1)
    tangent = np.stack([-b,b,rc*f],axis=1)
    def gap(d):
        return f*(D.Setup().play+d*(unit[1]-unit[0])-lift(angle+d*unit[2]))
    ds = (gap(1.e-7)-gap(-1.e-7))/2.e-7
    err = max(abs(ds-n@unit))
    assert err<1.e-7
    # Orthogonality is in the relative axial / tangential physical plane.
    assert np.max(abs(f*f+b*b-1.))<1.e-14
    assert np.max(abs(f*b+(-f*s/rc)*f))<1.e-14
    return dict(max_gap_difference_mm=max(abs(geometric-nominal)),angles_checked=len(u),
                max_normal_directional_error=err,flat_travel_mm=D.Setup().play,
                crest_travel_mm=D.Setup().play-H,arm_mm=slope_arm(D.Setup().mu_cam),
                slope_angle_deg=DEG*math.atan(k*DEG/rc),friction_times_slope=D.Setup().mu_cam*k*DEG/rc)


def idle():
    cfg = D.Setup(mated=False,clamped_body=True,gravity=0.)
    rows = []
    for x in (0.,cfg.play*.5,cfg.play-cfg.height-1.e-3):
        t = np.arange(1301)*.001
        u = zeros(1300)
        u[:,3],u[:,4],u[:,5] = 3500.,t*RATE,30.
        y = D.run(u,cfg,q0=D.initial(cfg,-2.,0.,x),substeps=128)
        check(y)
        assert np.max(y.peak_back+y.peak_front+y.peak_cam)==0.
        assert np.ptp(y.setback)==0.
        rows.append(dict(x_mm=x,angle_deg=DEG*y.theta[-1],peak_front_N=max(y.peak_front),
                         peak_back_N=max(y.peak_back),peak_cam_N=max(y.peak_cam)))
    return rows


def crossing(force,sign,folder,hz=128000):
    cfg = D.Setup(mated=False,clamped_body=True,gravity=0.)
    rig = D.Rig(cfg,q0=D.initial(cfg,-2.,0.,cfg.play),substeps=cadence(hz))
    u = zeros(300)
    u[:,1] = force*np.minimum(1.,np.arange(len(u))/100.)
    rig.advance(u)
    rig.interval = 1./hz
    rig.substeps = 1
    t = np.arange(round(.96*hz)+1)/hz
    cmd = np.tile([0.,force,0.,3500.,0.,30.,0.],(len(t),1))
    cmd[:,4] += sign*RATE*t
    r = rig.advance(cmd)
    audit = check(r)
    active = np.flatnonzero(r.normal_cam>0.)
    entry,exit = active[0],active[-1]
    crest = first(r.detent_mm>=cfg.height-1.e-10)
    assert crest is not None and entry<crest<exit
    height_error = np.max(abs(r.detent_mm-lift(r.theta)))
    assert height_error<1.e-11
    dU = np.diff(r.rear_U_mJ)
    error = dU+r.rear_work_mJ[1:]+r.rear_loss_mJ[1:]
    assert max(abs(error))<1.e-10
    # If a slope were enabled at its geometric base even though the pad had
    # already indented, this much stored energy would appear discontinuously.
    c = D.L['slope_mm_per_rad']/D.L['radius']
    injection = .5*cfg.k_cam*(force/cfg.k_bearing)**2/(1+c*c)
    sample = np.unique(np.concatenate([np.arange(entry-80,entry+120),
        np.arange(entry,exit+1,16),np.arange(crest-100,crest+120),np.arange(exit-100,exit+120)]))
    cols = ['t','theta','omega','setback','detent_mm','normal_back','normal_cam','moment_back',
            'moment_ramp_Nmm','moment_ramp_friction_Nmm','moment_pad_Nmm','drive','rear_U_mJ',
            'rear_work_mJ','rear_loss_mJ','normal_loss_mJ','shear_loss_mJ','splits']
    name = f'{abs(force):.0f}N_'+('顺' if sign>0 else '逆')
    csv_write(folder/(name+'.csv'),({k:r[k][i] for k in cols} for i in sample))
    return dict(force_N=force,sign=sign,hz=hz,first_contact_deg=sign*r.theta[entry]*DEG,
                approach_pad_indent_um=1000*(r.setback[entry-1]-cfg.play),
                hypothetical_energy_jump_mJ=injection,actual_max_excess_mJ=max(-error),
                abs_storage_closure_error_mJ=max(abs(error)),height_error_mm=height_error,
                peak_reaction_Nm=.001*np.max(abs(r.moment_back)),peak_drive_Nm=.001*np.max(abs(r.drive)),
                peak_back_normal_N=r.peak_back.max(),max_back_energy_mJ=max(r.rear_U_mJ),
                min_normal_loss_mJ=min(r.normal_loss_mJ),min_shear_loss_mJ=min(r.shear_loss_mJ),
                separated_cam_intervals=len(intervals(r.normal_cam>0.)),numerics=audit)


def seals():
    rows = []
    for code in 'ABC':
        cfg = D.Setup.for_build(code)
        a = D._tables(cfg.variant,cfg.shield_table,cfg.pin_table)[1]
        load = a[:,1]*D.config['contact']['count']*cfg.G_lip
        unload = a[:,3]*D.config['contact']['count']*cfg.G_lip
        ix = np.argmin(unload)
        trapz = getattr(np,'trapezoid',None) or np.trapz
        # Integrate the force columns. Stored-energy columns alone cannot
        # represent a complete frictional loading and unloading loop.
        rows.append(dict(case=code,min_unload_N=unload[ix],at_mm=a[ix,0],
                         full_loading_work_mJ=trapz(load,a[:,0]),
                         signed_return_work_mJ=trapz(unload,a[:,0]),
                         loop_area_mJ=trapz(load-unload,a[:,0]),
                         branch_force_gap_at_shoulder_N=abs(load[-1]-unload[-1])))
    return rows


def measurement(case,y,run):
    """从已记录的 1 ms 角度有限差分。噪声是灵敏度假设，未识别实机编码器。"""
    out = []
    opening = run['reverse_start_s']
    end = run['mesh_free_s']
    # Attribute a velocity interval to a lobe only after detection. No filtering
    # based on predicted peak position, force or desired number of catches.
    ramps = run['loaded_reverse_ramps']
    for sample_hz in (1000,500,250,100):
        stride = 1000//sample_hz
        for quantum in (0.,.01,.05):
            for phase in range(stride):
                mask = (y.t>opening)&(y.t<=end)
                i = np.flatnonzero(mask)[phase::stride]
                theta = y.theta[i]
                obs = theta if quantum==0. else np.rint(theta*DEG/quantum)*quantum/DEG
                speed = np.diff(obs)*sample_hz
                cuts = intervals(abs(speed)<.05*RATE)
                accepted = [(y.t[i[a]],y.t[i[b]]) for a,b in cuts if
                            a>0 and b<len(speed) and (b-a)*1000>=10*sample_hz]
                matching = [any(a<h['end_s'] and b>h['start_s'] for a,b in accepted) for h in ramps]
                out.append(dict(case=case,sampling_Hz=sample_hz,phase_ms=phase,quantum_deg=quantum,
                                near_stops=len(accepted),ramps_with_stop=sum(matching),
                                in_contact_order=' / '.join(str(int(x)) for x in matching)))
    return out


def history(case,dest):
    path = dest/f'{case}_同轴'
    run = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as f:
        y = f['trace'].view(np.recarray)
        u = f['waveform']
        assert sha(u)==run['input_sha256']
    q = D.Rig(D.Setup.for_build(case),substeps=cadence(run['hz']))
    # Split at regular and irregular cuts, including a first-ramp transition.
    chunks = []
    i = 0
    for j in (91,875,4674,5254,6467,6480,6504,6516,8049,len(y)):
        chunks.append(q.advance(u[i:j+1]))
        i = j
    restored = np.concatenate(chunks).view(np.recarray)
    worst = max(np.max(abs(restored[c]-y[c])) for c in D.columns if c!='t')
    assert worst<1.e-8 and np.max(abs(restored.t-y.t))<1.e-12
    # Generalized spin balance from independent exported channels.
    inertia = D.mat['ring']['I_com_kg_mm2'][2][2]*.001
    torque = y.drive+y.moment_thread+y.moment_front+y.moment_back
    residual = np.max(abs(torque-inertia*np.diff(np.r_[0.,y.omega])/.001))
    assert residual<1.e-6
    components = np.max(abs(y.moment_back-y.moment_pad_Nmm-y.moment_ramp_Nmm-y.moment_ramp_friction_Nmm))
    assert components<1.e-8
    return dict(case=case,columns=len(D.columns),max_segmented_difference=worst,
                spin_balance_error_Nmm=residual,ramp_decomposition_error_Nmm=components),measurement(case,y,run)


def evaluate(dest=DEFAULT):
    folder = dest/'接触核验'
    model = composite()
    result = dict(geometry=model,idle=idle(),lip=seals(),
                  transitions=[crossing(force,sign,folder) for force in (-3.,-25.) for sign in (1,-1)])
    rows,history_rows = [],[]
    for case in 'ABC':
        h,r = history(case,dest)
        rows.extend(r)
        history_rows.append(h)
    result['history'] = history_rows
    csv_write(folder/'角度采样.csv',rows)
    put(folder/'守恒与复放.json',result)
    extra = []
    for k in (175.,350.,700.):
        cfg = D.Setup.for_build('A',k_shield=k)
        rig,info = prepare(cfg,128000,False)
        extra.append(dict(k_shield_N_mm=k,static_elastic_scale_mm=info['emi_drag_N']/k,
                          **reversal_leg(rig,info,70,128000)))
    csv_write(folder/'中段切向柔度.csv',extra)
    return result


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dest',type=Path,default=DEFAULT)
    args = ap.parse_args()
    print(evaluate(args.dest)['geometry'])
