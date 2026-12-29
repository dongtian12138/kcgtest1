"""Measure numerical drift during unpowered handling. No hand and no lead torque.
Only numerical regularization changes. The Coulomb limits, washer and mass do not.
"""
import argparse,csv,json,tempfile
from pathlib import Path
import ctypes as ct
import numpy as np
import mujoco as mj
from 齿谷检验 import build,sha
base=Path(__file__).resolve().parents[1]
def evaluate(folder,seconds,dest):
    flag=json.loads((folder/'model_provenance.json').read_text())
    assert flag['target']=='C' and flag['valley']=='implicit two-flank'
    m=mj.MjModel.from_xml_path(str(folder/'data/grasp.xml'))
    m.opt.gravity[:]=0.
    T=np.pi/34;rows=[]
    dest.mkdir(exist_ok=True,parents=True)
    # The first group scales all regularizers together. The second keeps
    # the displacement row separate. Failed tests retain the first error.
    conditions=[(5,5,3),(6,6,4),(7,7,5),(8,8,6),(9,9,7),
                (5,6,3),(5,7,3),(5,8,3),(5,8,4),(5,8,5),(5,7,4),(5,7,5),(5,9,3),(5,9,4)]
    for trough,spin,bearing in conditions:
        with tempfile.TemporaryDirectory()as tmp:
            t=Path(tmp)
            (t/'control').symlink_to(folder/'control')
            (t/'physics').mkdir()
            for f in (folder/'physics').glob('*.hpp'):
                b=t/'physics'/f.name
                if f.name!='coupling.hpp':
                    b.symlink_to(f);continue
                s=f.read_text()
                assert s.count('const double R=1.e-5;')==2 and s.count('Rt=.001;')==1
                a,mid,z=s.split('const double R=1.e-5;')
                s=a+f'const double R=1.e-{trough};'+mid+f'const double R=1.e-{spin};'+z
                b.write_text(s.replace('Rt=.001;',f'Rt=1.e-{bearing};'))
            go=build(t,t)
            for hz in (1920,7680):
                for shift,ramp,duration in [(.38,0.,.75),(0.,1.,.18),(0.,-1.,.22),(0.,0.,.05)]:
                    m.opt.timestep=1./hz
                    d=mj.MjData(m);d.qpos[-9:-6]=[-1100.,-1000.,1500.]
                    d.qpos[-6:-2]=[1.,0.,0.,0.];d.qpos[-2:]=[.5,shift*T]
                    if hz==1920 and shift and (trough,spin,bearing)in [(5,5,3),(5,8,4)]:
                        duration=max(duration,seconds)
                    n=round(duration*hz);raw=np.empty((n,8));err=ct.create_string_buffer(256)
                    alerts={}
                    def collect(msg):alerts[msg]=alerts.get(msg,0)+1
                    old=mj.get_mju_user_warning();mj.set_mju_user_warning(collect)
                    try:cnt=go(m._address,d._address,ramp,n,raw.ctypes.data,err)
                    finally:mj.set_mju_user_warning(old)
                    result=dict(valley_R=10.**-trough,spin_R=10.**-spin,bearing_R=10.**-bearing,
                        hz=hz,initial_tooth=shift,ramp_Nm_s=ramp,duration_s=duration,steps=cnt,
                        warnings=sum(alerts.values()),warning_types='|'.join(alerts),error=err.value.decode(),
                        net_deg=None,creep_rad_s=None,max_speed_rad_s=None,onset_Nm=None)
                    if not err.value and cnt:
                        q=raw[:cnt];angle=q[:,2];omega=q[:,3];moved=np.flatnonzero(abs(angle)>.001*T)
                        result.update(net_deg=float(np.degrees(angle[-1])),creep_rad_s=float(np.mean(omega[-len(omega)//2:]))if not ramp else None,
                            max_speed_rad_s=float(abs(omega).max()),onset_Nm=float(q[moved[0],4])if len(moved)and ramp else None)
                        if duration>1:
                            np.savetxt(dest/(f'静置_{trough}_{spin}_{bearing}.csv'),q[::hz],delimiter=',',fmt='%.12g',
                            comments='',header='t_s,play_mm,angle_change_rad,rate_rad_s,applied_Nm,internal_Nm,thrust_N,phase_row_Nm')
                    rows.append(result)
                    if shift and hz==1920:print(trough,spin,bearing,cnt,result['net_deg'],alerts,result['error'],flush=True)
                    if err.value:break
                if err.value:break
        with (dest/'静置比较.csv').open('w',encoding='utf-8-sig')as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    (dest/'静置来源.json').write_text(json.dumps({'source_sha':sha(folder/'physics/coupling.hpp'),
        'fixture_sha':sha(Path(__file__).with_name('齿谷检验.cpp')),'length_s':seconds,
        'sets':len(conditions),'rows':len(rows),'mujoco':mj.__version__},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--seconds',type=float,default=600)
    p.add_argument('--out',type=Path,default=base/'验证/双面')
    a=p.parse_args();evaluate(a.folder.resolve(),a.seconds,a.out.resolve())
