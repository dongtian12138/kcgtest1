"""Compare reactions at the actual finite angular markers. This independent
quasi-static calculation does not use forces, states or gradients from MuJoCo.
It assumes sustained sliding. Retain the residual even in the pre-slip range.
"""
from pathlib import Path
import math,numpy as np,csv,json,argparse
AD=Path(__file__).resolve().parents[1]
def summarize(dest):
    src=AD.parent/'J599-S3/模型'
    spec=json.loads((src/'spec.json').read_text())
    z=spec['ratchet'];s=spec['shell']
    R=(z['face_ri']+z['face_ro'])/2;T=.5*(s['nut_lip_r']+s['collar_r'][0])
    period=math.tau/z['count'];spring=np.loadtxt(src/'力学/spring.csv',skiprows=1,delimiter=',')
    m=.16;mb=.08
    def torque(angle,sg):
        rise=z['height']/period/(z['broad_fraction']if sg>0 else z['broad_fraction']-1.)
        assert 0.<=sg*angle*rise<z['height']
        force=0.
        for _ in range(8):
            # Single loaded side. The two thrust pads share 80,000 N/mm.
            f0=force
            force=np.interp(.55+sg*angle*rise-force/80000.,spring[:,0],spring[:,1])
        assert abs(force-f0)<1.e-10
        return force,force*(R*(rise/R+sg*m)/(1.-sg*m*rise/R)+sg*mb*T)*.001
    data=list(csv.DictReader((dest/'转动分辨率.csv').open(encoding='utf-8-sig')))
    assert len(data)==72
    rows=[]
    for r in data:
        sg=math.copysign(1.,float(r['rate_Nm_s']));alpha=float(r['marker_rad'])
        f0,t0=torque(0.,sg);f,t=torque(alpha,sg)
        assert abs(t0-float(r['analytic_zero_motion_Nm']))<1.e-8
        A=float(r['first_over_marker_Nm'])
        rows.append(dict(hz=int(r['hz']),ramp_Nm_s=float(r['rate_Nm_s']),angle_deg=float(r['marker_deg']),
          static_limit_Nm=t0,reference_at_angle_Nm=t,recorded_Nm=A,abs_error_static_Nm=abs(A-t0),
          abs_error_angle_Nm=abs(A-t),reference_thrust_N=f,recorded_thrust_N=float(r['thrust_N']),
          delta_thrust_N=float(r['thrust_N'])-f))
    with (dest/'准静态核对.csv').open('w',encoding='utf-8-sig')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    print('ramp experiments',len(set(r['probe_sha256']for r in data)),'markers',len(data))
    for r in rows:
        if abs(r['ramp_Nm_s'])==.03 and r['angle_deg']>.11:print(r['hz'],r['ramp_Nm_s'],r['reference_at_angle_Nm'],r['recorded_Nm'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=AD/'验证/压力/静置')
    summarize(p.parse_args().out)
