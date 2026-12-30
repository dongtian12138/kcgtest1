"""Compare dynamically transmitted screw effort with helical virtual work.
The aligned dynamometer isolates the two mating thread surfaces. It is not an arm trial.
"""
from 同轴转动 import *
import math,hashlib
def build_meter(folder):
    with tempfile.TemporaryDirectory()as scratch:
        td=Path(scratch);s=(folder/'finish/plant.hpp').read_text()
        code=s[s.index('    Pose sock,'):s.index('    Plant(mjModel*')]
        code+=s[s.index('    void add(Group g'):s.index('    void step(')]
        if code.count('void metal_rows()')!=1:raise ValueError('requires the implicit metal law')
        code=code.replace('d->qpos[22]','d->qpos[0]').replace('d->qpos[23]','d->qpos[1]')
        (td/'production.inc').write_text(code)
        so=td/'meter.so'
        sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-march=native','-fPIC','-shared',str(Path(__file__).with_suffix('.cpp')),
            '-I'+str(td),*['-I'+str(folder/k)for k in ('finish','physics','control')],'-I'+str(sdk/'include'),
            str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(so)],check=True)
        lib=ct.CDLL(str(so))
    f=lib.test
    f.restype=ct.c_int;f.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_char_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_char_p]
    return f
def cell(folder,model,solver,hz,sign,load,rate):
    src=ET.parse(folder/'data/grasp.xml').getroot()
    world=ET.Element('mujoco')
    world.append(src.find('compiler'))
    option=src.find('option');option.set('gravity','0 0 0');world.append(option)
    w=ET.SubElement(world,'worldbody')
    def tag(b,name):ET.SubElement(b,'geom',type='sphere',size='.1',mass='0',contype='0',conaffinity='0',name=name)
    tag(w,'wall0')
    b=ET.SubElement(w,'body',name='ring',quat='0 0 1 0')
    b.append(src.find('.//body[@name="ring"]/inertial'))
    for k in ['slide','hinge']:ET.SubElement(b,'joint',axis='0 0 1',type=k,limited='false')
    tag(b,'nut_bound')
    m=mj.MjModel.from_xml_string(ET.tostring(world,encoding='unicode'));m.opt.timestep=1./hz
    d=mj.MjData(m)
    sys.path.insert(0,str(model.model))
    D=import_module(('te38999'if model.te else 'j599')+'.dynamics')
    angle0=255.;phi=D.start_angle()+np.radians(angle0)
    z0=model.S['shoulder']+(angle0-360)*D.h*np.pi/180.
    d.qpos[:]=[z0+model.half+(D.G.backlash if sign<0 else 0.),phi]
    # Ramp force for 60 ms and turn under a spring after the 80 ms mark.
    # Torque comes only from the measured deflection, never from a screw formula.
    t=(np.arange(round(.775*hz))+.5)/hz
    u=np.c_[-sign*load*np.minimum(t/.06,1.),phi+sign*rate*np.maximum(t-.08,0.)]
    values=np.zeros((len(t),20));err=ct.create_string_buffer(256)
    path=folder/'finish/socket.bin'
    alerts={};previous=mj.get_mju_user_warning()
    def warn(txt):alerts[txt]=alerts.get(txt,0)+1
    mj.set_mju_user_warning(warn)
    try:cnt=solver(m._address,d._address,os.fsencode(path),len(t),u.ctypes.data,values.ctypes.data,err)
    finally:mj.set_mju_user_warning(previous)
    if not np.isfinite(values[:cnt]).all():raise ValueError('nonfinite force')
    rec=dict(case=model.variant,hz=hz,load_N=load,sign=sign,speed_rad_s=rate,solved=cnt,expected=len(t),error=err.value.decode(),
             warnings=alerts,source_sha=sha(folder/'model_provenance.json'),raw_sha=hashlib.sha256(values[:cnt].tobytes()).hexdigest())
    if cnt<len(t):return rec,values[:cnt]
    r=values[t>=.52]
    delta=r[-1,2]-r[0,2];ds=r[-1,1]-r[0,1]
    if sign*delta<=0:raise ValueError('no sustained motion')
    screw=model.spec['thread'];h=screw['lead']/(2.*np.pi)
    R=.5*(screw['external_radius'][1]+screw['internal_radius'][1])
    mu=read(folder/'model_provenance.json')['law']['material']['mu_thread']
    f=mu/np.cos(np.radians(.5*screw['included_angle_deg']))
    arm=(h+R*f)/(1.-h*f/R)
    tau=arm*load/1000.
    rec.update(window_start_s=.52,angle_deg=float(np.degrees(delta)),advance_mm=float(ds),effective_lead_mm=float(2*np.pi*ds/delta),
     target_lead_mm=screw['lead'],axial_mean_N=float(sign*r[:,5].mean()),axial_peak_N=float((sign*r[:,5]).max()),
     reference_effort_Nm=float(tau),observed_effort_Nm=float(sign*r[:,4].mean()),observed_reaction_Nm=float(-sign*r[:,6].mean()),
     peak_Nm=float((sign*r[:,4]).max()),normal_peak_N=float(max(r[:,8])),relative_moment_error=float(abs(sign*r[:,4].mean()/tau-1)),
     max_extra_solves=int(max(values[:,18])),mean_extra_solves=float(values[:,18].mean()),max_last_update_N=float(max(values[:,19])),ratio_tangent_normal=float(r[:,16].sum()/r[:,8].sum()),cone_excess_N=float(max(values[:,9])),friction_work_J=float(values[:,10].sum()/hz),
     positive_friction_J=float(values[:,11].sum()/hz),max_gap_with_force_um=float(1000*max(values[:,13])),
     mean_pressure_at_projected_open_fraction=float(r[:,12].sum()/r[:,8].sum()),mean_cone_adjustment=float(r[:,14].sum()/r[:,8].sum()),
     peak_overlap_um=float(-1000*min(values[:,7])),minimum_forward_rate=float(min(sign*r[:,3])))
    return rec,values
def evaluate(asset,out,hzs,loads,directions,rate):
    recipe=read(asset/'model_provenance.json');model=Model.from_build(recipe)
    assert 'incident_support'in recipe and sha(asset/'finish/socket.bin')==recipe['thread']['out_sha']
    engine=build_meter(asset)
    out.mkdir(parents=True,exist_ok=True)
    for hz in hzs:
        for sign in directions:
            for force in loads:
                key=f"{model.variant}_{hz}_{sign}_{force:g}"
                info,q=cell(asset,model,engine,hz,sign,force,rate)
                (out/(key+'.json')).write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
                if len(q):
                    idx=np.unique(np.r_[np.arange(0,len(q),max(1,hz//250)),len(q)-1,np.argmin(q[:,7]),np.argmax(q[:,8])])
                    np.savetxt(out/(key+'.csv'),q[idx],delimiter=',',comments='',fmt='%.10g',
                     header='time_s,D_mm,spin_rad,rate_rad_s,applied_Nm,axial_N,reaction_Nm,gap_mm,normal_N,cone_error_N,friction_power_W,positive_friction_W,projected_open_N,open_mm,normal_correction_N,spring_N,friction_N,contacts,corrector_iterations,last_update_N')
                print(key,info['error'],[round(info.get(k,0),7) for k in ('effective_lead_mm','axial_mean_N','relative_moment_error','positive_friction_J','peak_overlap_um','mean_cone_adjustment')],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('build',type=Path);p.add_argument('--out',type=Path,default=home/'验证/跨界/传力')
    p.add_argument('--hz',type=int,nargs='+',default=[7680]);p.add_argument('--load',type=float,nargs='+',default=[20,90,240])
    p.add_argument('--directions',type=int,choices=[1,-1],nargs='+',default=[1,-1]);p.add_argument('--rate',type=float,default=1.55)
    a=p.parse_args();evaluate(a.build.resolve(),a.out,a.hz,a.load,a.directions,a.rate)
