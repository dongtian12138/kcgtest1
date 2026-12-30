"""Isolate the two-row sleeve at the measured simulation starting pose for 1867.
Keep the handle torque zero and compare 600 s, including a mid-run state restore.
"""
from pathlib import Path
import numpy as np,mujoco as mj,json,ctypes as ct,tempfile,argparse
from 齿谷检验 import build,sha
base=Path(__file__).resolve().parents[1]
play0=-.3860856694182581
spin0=-1.8058851780305296
def sim(d,seconds,dest):
    meta=json.loads((d/'model_provenance.json').read_text())
    assert meta['target']=='TE'
    m=mj.MjModel.from_xml_path(str(d/'data/grasp.xml'));hist='blade_history'in meta
    assert m.nuserdata==(16 if hist else 0)
    m.opt.gravity[:]=0;hz=1920;m.opt.timestep=1./hz
    a=mj.MjData(m);a.qpos[-9:-6]=[-1100.,-1000.,1500.];a.qpos[-6:-2]=[1.,0.,0.,0.]
    a.qpos[-2:]=[play0,spin0]
    msg={}
    def report(s):msg[s]=msg.get(s,0)+1
    def advance(x,length,ramp=0.):
        b=np.empty((length,8));err=ct.create_string_buffer(280)
        cnt=go(m._address,x._address,ramp,length,b.ctypes.data,err)
        assert not err.value and cnt>0 and (cnt==length or ramp)and np.isfinite(b[:cnt]).all(),err.value
        return b[:cnt]
    mask=mj.mjtState.mjSTATE_INTEGRATION
    def checkpoint(x):
        v=np.zeros(mj.mj_stateSize(m,mask));mj.mj_getState(m,x,v,mask);return v
    with tempfile.TemporaryDirectory()as tmp:
        go=build(d,Path(tmp));prev=mj.get_mju_user_warning()
        try:
            mj.set_mju_user_warning(report)
            x=advance(a,round(seconds*hz));initial=checkpoint(a);stretch=a.userdata.copy()
            ref=advance(a,hz//16,-1.)
            b=mj.MjData(m);mj.mj_setState(m,b,initial,mask)
            assert np.array_equal(b.userdata,stretch)
            trial=advance(b,hz//16,-1.)
            assert np.array_equal(trial,ref)and np.array_equal(checkpoint(a),checkpoint(b))
        finally:mj.set_mju_user_warning(prev)
    result=dict(tag='TE',duration=seconds,hz=hz,initial_play_mm=play0,initial_spin_rad=spin0,
      signed_drift_deg=float(np.degrees(x[-1,2])),max_excursion_deg=float(np.degrees(abs(x[:,2]).max())),
      change_last_half_deg=float(np.degrees(np.ptp(x[len(x)//2:,2]))),final_speed_rad_s=float(x[-1,3]),
      reg_samples=len(x),history=hist,warnings=msg,checkpoint_samples=len(ref),checkpoint_reproduced=True,
      signed_play_change_mm=float(x[-1,1]-play0),rest_torque_Nm=float(x[-1,5]),coupling_sha=sha(d/'physics/coupling.hpp'))
    out='TE_静摩擦' if hist else 'TE_初版'
    dest.mkdir(exist_ok=True,parents=True)
    np.savetxt(dest/(out+'.csv'),x[np.unique(np.r_[0:48,len(x)-1,0:len(x):hz])],delimiter=',',comments='',fmt='%.14g',
        header='t_s,play_mm,angle_change_rad,rate_rad_s,applied_Nm,internal_Nm,thrust_N,phase_row_Nm')
    (dest/(out+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
    print(out,result['signed_drift_deg'],result['change_last_half_deg'],result['rest_torque_Nm'],msg,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('build',type=Path,nargs='+');p.add_argument('--seconds',type=float,default=600)
    p.add_argument('--out',type=Path,default=base/'验证/静摩擦/静置')
    a=p.parse_args()
    for t in a.build:sim(t.resolve(),a.seconds,a.out.resolve())
