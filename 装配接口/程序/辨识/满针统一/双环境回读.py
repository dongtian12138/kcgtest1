"""Verify the deployed scene, not just its label. Read the saved MuJoCo
system, the actual simulated harness and, in orbit, independently evaluate
the differential field from position and velocity at every recorded sample."""
from 进度 import *
import mujoco as mj
def inspect(v,t,publish=True):
    p,g,o=paths(v,t)
    obs=read(o/'登记.json');trial=read(p/'input.json')
    if publish:
        cfg=read(o/'实际装载.json')
        assert cfg['manifest']==sha(p/'manifest.json')and cfg['fresh']and cfg['program']==obs['program']
    assert trial['scene']==obs['scene'] and not any(trial[k]for k in ('branch','reuse','from_grasp','parent'))
    orb=obs['lab']=='轨道'
    m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'))
    with np.load(p/'start/carry.npz')as a:wire=a['wire'].copy()
    assert len(wire)==1280 and wire[91]==int(orb)
    assert (p/'orbit.json').exists()==orb and (p/'orbit.f64').exists()==orb
    assert np.allclose(m.opt.gravity,[0.,0.,0. if orb else -9810.],rtol=0.,atol=1.e-10)
    h=read(p/'harness.json');assert sha(p/'harness.json')==obs['harness']
    assert (h['core_count'],h['mechanical_positions'],h['nodes'],h['bridge_hz'],h['stride'])==(32,128,33,1000,240)
    y=raw(p/'harness.f64',240)
    assert len(y)>240 and np.isfinite(y).all()
    assert np.max(abs(y[:,237]-m.opt.gravity[2]*.001))<1.e-12
    assert np.max(abs(np.diff(y[:,0])-1./240.))<3.e-7
    spans=[]
    for k in range(0,len(y),4096):
        pts=y[k:k+4096,32:131].reshape(-1,33,3)
        spans.append(np.linalg.norm(np.diff(pts,axis=1),axis=2).sum(1))
    L=np.concatenate(spans)
    assert np.max(abs(L-550.))<1.e-5
    proof={}
    if orb:
        r=read(p/'orbit.json')
        x=raw(p/'orbit.f64',42)
        if publish:
            assert len(x)==len(y) and np.max(abs(x[:,0]-y[:,0]))<3.e-7
            assert sha(p/'orbit.f64')==read(p/'manifest.json')['orbit.f64']
        assert len(x)>240 and np.all(np.isfinite(x))and np.all(np.diff(x[:,38])==1)
        assert r['height_m']==400000. and r['radius_m']==6778137. and r['uniform_gravity_in_falling_frame_m_s2']==0.
        R=np.longdouble(r['radius_m']);mu=np.longdouble(r['GM_m3s2']);w=math.sqrt(float(mu/R**3))
        assert np.max(abs(x[:,3]-w))<1.e-14 and np.max(abs(x[:,1]-x[:,0]*w))<1.e-11
        assert np.max(abs(x[:,2]-float(mu/R**2)))<1.e-12
        loc=x[:,10:13];vel=x[:,13:16]
        # Independent central-field evaluation with extended precision.
        rr=loc.astype(np.longdouble);rr[:,2]+=R
        tide=-mu*rr/np.sum(rr**2,axis=1)[:,None]**np.longdouble(1.5)
        tide[:,2]+=mu/(R**2)
        tide=tide.astype(float)
        axis=np.array([0.,w,0.])
        cf=-np.cross(axis,np.cross(axis,loc));co=-2.*np.cross(axis,vel)
        tau=2.*np.pi*x[:,0];ug=9.80665e-6
        A=3.138*math.sqrt(2.);B=math.sqrt((40.**2-3.138**2)/2.)
        wave=ug*np.column_stack([B*np.sin(.25*tau+.53),B*(np.sin(.87*tau+1.08)+np.sin(1.65*tau+2.17)),
                                 A*np.sin(.10*tau)+B*np.sin(1.30*tau+.92)])
        base=wave+np.array([-.5*ug,0.,0.])
        values=[('field',16,tide),('centrifugal',19,cf),('coriolis',22,co),('residual',25,tide+cf+co-base),
                ('vibration',4,wave),('base',7,base)]
        err={k:float(np.max(abs(x[:,j:j+3]-a)))for k,j,a in values}
        assert max(err.values())<1.e-11,err
        for j,b in [(39,'instrumented_tool'),(40,'ring')]:
            assert np.max(abs(x[:,j]-m.body(b).mass[0]))<1.e-12
        assert x[-1,37]>0 and np.ptp(x[:,25])>0
        proof=dict(samples=len(x),height_m=r['height_m'],rate=w,record=sha(p/'orbit.f64')if publish else None,
           residual_peak_m_s2=np.linalg.norm(x[:,25:28],axis=1).max(),harness_tip_peak_m_s2=x[-1,37],
           base_rms_micro_g=np.sqrt(np.mean(np.sum(wave**2,axis=1)))/ug,max_abs_error_m_s2=err,
           force_model='simulated rotating frame with prescribed disturbance, not measured flight data')
    z=dict(v=v,trial=t,complete_record=publish,scene=obs['scene'],orbit=orb,field=proof,recorded_harness_samples=len(y),
        model_gravity_mm_s2=m.opt.gravity.tolist(),harness_gravity_m_s2=y[0,237],wire_flag=wire[91],harness=sha(p/'harness.json'),
        cable_length_mm=[float(L.min()),float(L.max())],twist_peak_deg=np.rad2deg(abs(y[:,2]).max()),
        peak_wire_load_N=np.linalg.norm(y[:,10:13],axis=1).max(),time_s=[y[0,0],y[-1,0]],program=obs['program'],
        review=sha(Path(__file__)),recipe=obs['recipe'],actuator=obs['guard'],source=sha(o/'登记.json'))
    if publish:
        assert sha(p/'harness.f64')==read(p/'manifest.json')['harness.f64']
        z['cable_log']=sha(p/'harness.f64');write(o/'环境核对.json',z)
    print(t,obs['lab'],publish,len(y),np.round(z['cable_length_mm'],6),round(z['twist_peak_deg'],3),proof.get('max_abs_error_m_s2'))
    return z
if __name__=='__main__':assert __debug__;inspect(*sys.argv[1:3],'preview'not in sys.argv)
