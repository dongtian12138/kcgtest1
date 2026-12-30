"""B4: test the actual angular constraint through zero and both breakaway directions.
This isolated fixture excludes the receptacle, arm and hand, not their plant definitions.
"""
import numpy as np,ctypes as c,tempfile,subprocess as sp,sys,json,hashlib,csv
import mujoco as mj
from pathlib import Path
root=Path(__file__).resolve().parents[1];sdk=Path(mj.__file__).parent
dst=root/'验证/双面'
def sha(f):
    with f.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def build(folder,td):
    lib=td/'test.so'
    sp.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(Path(__file__).with_suffix('.cpp')),
          '-I'+str(folder/'physics'),'-I'+str(folder/'control'),'-I'+str(sdk/'include'),
          str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(lib)],check=True)
    run=c.CDLL(str(lib)).probe
    run.argtypes=[c.c_void_p,c.c_void_p,c.c_double,c.c_int,c.c_void_p,c.c_char_p];run.restype=c.c_int
    return run
def probe(folder,destination=None):
    meta=json.loads((folder/'model_provenance.json').read_text())
    sample='observed_turn'in meta
    dest=destination or (root/'验证/压力/静置' if 'metal_sliding' in meta else root/'验证/跨界/齿谷' if sample else dst)
    src=root.parent/('J599-S3'if sample else 'J599-R2')/'模型'
    assert meta['target']!='TE' and sha(src/'spec.json')==meta['law']['config']
    m=mj.MjModel.from_xml_path(str(folder/'data/grasp.xml'))
    two=mj.mj_name2id(m,mj.mjtObj.mjOBJ_TENDON,'j599_face_phase')>=0
    assert m.nq==24 and m.joint('spin').qposadr[0]==23
    table=np.loadtxt(src/'力学/spring.csv',delimiter=',',skiprows=1)
    spec=json.loads((src/'spec.json').read_text())
    L=spec['ratchet'];R=.5*(L['face_ri']+L['face_ro']);phase=2*np.pi/L['count']
    mid=L['broad_fraction'];h=L['height'];mu=.16
    collar=.5*(spec['shell']['nut_lip_r']+spec['shell']['collar_r'][0])
    rows=[];samples=[]
    with tempfile.TemporaryDirectory()as tmp:
        go=build(folder,Path(tmp))
        for hz in (1920,3840,7680,15360,30720):
            for at,perturb,ramp in [(0.,0.,0.),(-20.,-1.e-8,0.),(-20.,1.e-8,0.),(0.,0.,1.),(0.,0.,-1.)]:
                m.opt.timestep=1./hz
                d=mj.MjData(m)
                d.qpos[-9:-6]=[-1100.,-1000.,1500.]
                d.qpos[-6:-2]=[1.,0.,0.,0.]
                d.qpos[-2:]=[.5,at*phase+perturb]
                duration=.26 if ramp else .025
                n=round(duration*hz)
                raw=np.empty((n,8));err=c.create_string_buffer(256)
                used=go(m._address,d._address,ramp,n,raw.ctypes.data,err)
                if err.value:raise ValueError(err.value)
                assert used>0 and not any(z.number for z in d.warning)
                q=raw[:used]
                assert np.all(np.isfinite(q))
                angle=q[:,2];rate=q[:,3]
                rest=q[:min(len(q),int(hz*.0125))]
                refF=float(np.interp(.55+.5-rest[-1,1],table[:,0],table[:,1]))
                if ramp:
                    # Coulomb limit on the two asymmetric flanks, independently
                    # evaluated with the axial load and the thrust-bearing moment.
                    grad=h/(phase*(mid if ramp>0 else -(1.-mid)))
                    expected=refF*(R*(grad/R+ramp*mu)/(1.-ramp*mu*grad/R)+ramp*.08*collar)*.001
                else:expected=None
                moved=np.where(np.abs(angle)>phase*.001)[0]
                onset=float(q[moved[0],4])if len(moved)else None
                rows.append(dict(hz=hz,tooth_index=int(at),offset_rad=perturb,ramp_Nm_s=ramp,steps=used,
                 peak_no_drive_rad_s=float(abs(rate if not ramp else rest[:,3]).max()),
                 max_no_drive_rad=float(abs(angle if not ramp else rest[:,2]).max()),
                 contact_N=float(rest[-1,6]),reference_N=refF,onset_Nm=onset,analytic_Nm=expected,
                 final_rad=float(angle[-1]),rest_peak_net_moment_Nm=float(abs(rest[:,5]).max())))
                if hz==1920 and perturb==0.:samples.extend([[ramp]+z.tolist()for z in q])
    name='双侧'if two else '单侧'
    if 'drift'in json.loads((folder/'model_provenance.json').read_text()).get('valley',''):name+='_低漂移'
    if m.nuserdata==5:name+='_切向弹性'
    payload=dict(algorithm=name,provenance_sha=sha(folder/'model_provenance.json'),
      coupling_sha=sha(folder/'physics/coupling.hpp'),horizon_s=.025,ramp_start_s=.0125,
      ratio_for_onset=.001,angle_pitch_rad=phase,mu=mu,bearing_mu=.08,rows=rows)
    dest.mkdir(parents=True,exist_ok=True)
    (dest/(name+'齿谷.json')).write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    np.savetxt(dest/(name+'齿谷.csv'),np.array(samples),delimiter=',',fmt='%.12g',comments='',
         header='ramp_Nm_s,t_s,play_mm,angle_change_rad,rate_rad_s,applied_Nm,internal_Nm,thrust_N,phase_row_Nm')
    print(name,'zero max',max(a['peak_no_drive_rad_s']for a in rows if not a['ramp_Nm_s']),
          'onsets',[(a['hz'],round(a['onset_Nm'],5)if a['onset_Nm']is not None else None,round(a['analytic_Nm'],5))for a in rows if a['ramp_Nm_s']],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('folders',type=Path,nargs='+')
    p.add_argument('--out',type=Path);a=p.parse_args()
    for f in a.folders:probe(f,a.out)
