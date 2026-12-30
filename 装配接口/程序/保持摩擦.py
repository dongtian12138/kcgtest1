"""600s free rotor. Retain the elastic extension, repeat from an integration
checkpoint, and compare the angular balance with two unslipped spring estimates.
"""
import argparse,sys,json,ctypes as ct,tempfile,hashlib
from pathlib import Path
import mujoco as mj
import numpy as np
from 齿谷检验 import build,sha
base=Path(__file__).resolve().parents[1]
def run(d,dest,seconds):
    assert json.loads((d/'model_provenance.json').read_text())['valley']=='two-flank with tangential compliance'
    m=mj.MjModel.from_xml_path(str(d/'data/grasp.xml'));assert m.nuserdata==5
    m.opt.gravity[:]=0.;hz=1920;m.opt.timestep=1./hz
    md=mj.MjData(m);md.qpos[-9:-6]=[-1100.,-1000.,1500.]
    md.qpos[-6:-2]=[1.,0.,0.,0.];md.qpos[-2]=.5
    meta=json.loads((d/'model_provenance.json').read_text())
    p=base.parent/('J599-S3' if 'observed_turn'in meta else 'J599-R2')/'模型'
    s=json.loads((p/'spec.json').read_text())
    assert sha(p/'spec.json')==meta['law']['config']
    md.qpos[-1]=.38*2.*np.pi/s['ratchet']['count']
    begin=md.qpos[-1];alerts={}
    def advance(data,n,tau=0.):
        a=np.empty((n,8));err=ct.create_string_buffer(256)
        cnt=go(m._address,data._address,tau,n,a.ctypes.data,err)
        assert not err.value and (cnt==n or (tau and 0<cnt<n)) and np.isfinite(a[:cnt]).all(),err.value
        return a[:cnt]
    def warn(msg):alerts[msg]=alerts.get(msg,0)+1
    mask=mj.mjtState.mjSTATE_INTEGRATION
    def snapshot(d):
        state=np.zeros(mj.mj_stateSize(m,mask));mj.mj_getState(m,d,state,mask);return state
    old=mj.get_mju_user_warning()
    with tempfile.TemporaryDirectory()as tmp:
        go=build(d,Path(tmp))
        try:
            mj.set_mju_user_warning(warn)
            q=advance(md,round(seconds*hz))
            frozen=snapshot(md);assert np.linalg.norm(md.userdata)>0
            pos=md.userdata.copy()
            seq=advance(md,hz//16,-1.)
            cp=mj.MjData(m);mj.mj_setState(m,cp,frozen,mask)
            assert np.array_equal(pos,cp.userdata)
            again=advance(cp,hz//16,-1.)
            assert np.array_equal(seq,again)and np.array_equal(snapshot(md),snapshot(cp))
        finally:mj.set_mju_user_warning(old)
    L=s['ratchet'];R=.5*(L['face_ri']+L['face_ro']);b=.5*(s['shell']['nut_lip_r']+s['shell']['collar_r'][0])
    slope=L['height']*L['count']/(2.*np.pi*L['broad_fraction'])
    f=q[-1,6];cam=.35*6000*R*R;thrust=.35*80000*b*b;mu=.16
    table=np.loadtxt(p/'力学/spring.csv',skiprows=1,delimiter=',')
    stop=json.loads((p/'力学/washer.json').read_text())
    g=np.linspace(0.,table[-1,0],361)
    D=.55+.5-q[-1,1]+slope*(begin+q[-1,2])
    def at(j,k=0.):return np.interp(D+k*g[1],g,np.interp(g,table[:,0],table[:,j]))
    ledge=stop['k_N_mm']*max(0.,q[-1,1]-.5-stop['clearance_mm']-at(9))
    actual=at(1)-ledge*(at(9,.25)-at(9,-.25))*2./g[1]
    M=actual*slope*(1.+mu*mu)/(1.-(mu*slope/R)**2)
    expected=-M/(cam+thrust)
    # Coulomb slip of the thrust face also needs to be tested.
    cap=f*.08*b
    if abs(thrust*expected)>cap:expected=-(M-cap)/cam
    assert (M-cap)<f*R*mu*(1+(slope/R)**2)/(1.-(mu*slope/R)**2)
    # Recovery after the first slip can put the bearing strictly INSIDE
    # its Coulomb limit. Check its recovered moment using the stored state.
    bearing_moment=.5*.35*80000*b*(pos[3]+pos[4])
    residual=M+cam*pos[0]-bearing_moment
    assert abs(bearing_moment)<=cap+1.e-9 and abs(actual-ledge-f)<1.e-6
    result=dict(hz=hz,seconds=seconds,steps=len(q),start_tooth=.38,spin_initial_rad=begin,shaft_Nmm_rad=cam,collar_Nmm_rad=thrust,
       nominal_bearing_limit_Nmm=cap,reference_cam_bias_Nmm=M,bearing_at_limit_deg=np.degrees(expected),bearing_moment_Nmm=bearing_moment,inner_ledge_N=ledge,equilibrium_error_Nmm=residual,signed_drift_deg=np.degrees(q[-1,2]),
       max_displacement_deg=np.degrees(np.abs(q[:,2]).max()),change_last_half_deg=np.degrees(np.ptp(q[len(q)//2:,2])),
       final_spin_rad_s=q[-1,3],warnings=alerts,restored_state_identical=True,checkpoint_samples=len(seq),
       saved_stretch=pos.tolist(),sha=sha(d/'physics/coupling.hpp'))
    assert not alerts and abs(residual)<1.e-6 and result['change_last_half_deg']<1.e-6,result
    dest.mkdir(exist_ok=True,parents=True)
    np.savetxt(dest/'切向静置.csv',q[np.unique(np.r_[0:48,len(q)-1,0:len(q):hz])],delimiter=',',comments='',fmt='%.14g',
        header='t_s,play_mm,angle_change_rad,rate_rad_s,applied_Nm,internal_Nm,thrust_N,phase_row_Nm')
    (dest/'切向静置.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('build',type=Path);p.add_argument('--out',type=Path,default=base/'验证/双面')
    p.add_argument('--seconds',type=float,default=600)
    a=p.parse_args();run(a.build.resolve(),a.out.resolve(),a.seconds)
