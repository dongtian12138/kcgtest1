"""Isolated ramp test. Keep the previous 0.001-period marker in all runs.
Vary control ramp and report several angular resolutions simultaneously.
"""
from 齿谷检验 import build,root,sha,mj,c,Path,tempfile,np,csv,json
import argparse,hashlib,math
def scan(d,dest,rates,frequencies):
    meta=json.loads((d/'model_provenance.json').read_text())
    assert 'observed_turn'in meta and meta['valley']=='two-flank with tangential compliance'
    spec=json.loads((root.parent/'J599-S3/模型/spec.json').read_text());shape=spec['ratchet']
    assert shape['count']==3 and shape['height']==.25
    period=2.*math.pi/shape['count']
    levels=[.000025,.0001,.0005,period*.001]
    data=json.loads((dest/'双侧_切向弹性齿谷.json').read_text())
    assert data['provenance_sha']==sha(d/'model_provenance.json')
    m=mj.MjModel.from_xml_path(str(d/'data/grasp.xml'));assert m.nq==24
    # Prevent the free component from hitting the floor during multi-second ramps.
    # The original 1 Nm/s marker is also rechecked against the short free-fall run.
    m.opt.gravity[:]=0.
    lines=[]
    with tempfile.TemporaryDirectory()as td:
        go=build(d,Path(td))
        for hz in frequencies:
            m.opt.timestep=1./hz
            for sign in (1,-1):
                base,=[s for s in data['rows']if s['hz']==hz and s['ramp_Nm_s']==sign]
                for rate in rates:
                    a=mj.MjData(m);a.qpos[-9:-6]=[-1100.,-1000.,1500.];a.qpos[-6:-2]=[1.,0.,0.,0.];a.qpos[-2:]=[.5,0.]
                    n=math.ceil(hz*(.013+(.09 if sign==1 else .234)/rate))
                    out=np.empty((n,8));err=c.create_string_buffer(256)
                    count=go(m._address,a._address,rate*sign,n,out.ctypes.data,err)
                    assert count>0 and not err.value and not any(s.number for s in a.warning),(err.value,count,hz,sign,rate)
                    q=out[:count];assert np.isfinite(q).all()
                    ramp=hashlib.sha256(q.tobytes()).hexdigest()
                    for level in levels:
                        moved=np.flatnonzero(sign*q[:,2]>level)
                        if not len(moved):raise RuntimeError((hz,rate,level,'no motion'))
                        i=int(moved[0]);applied=float(q[i,4])
                        if rate==1. and level==levels[-1]:assert applied==base['onset_Nm']
                        lines.append(dict(hz=hz,rate_Nm_s=rate*sign,marker_rad=level,marker_deg=np.degrees(level),
                          analytic_zero_motion_Nm=base['analytic_Nm'],last_below_marker_Nm=q[i-1,4],first_over_marker_Nm=applied,
                          torque_increment_Nm=rate/hz,abs_difference_Nm=abs(applied-base['analytic_Nm']),
                          interval_end_s=q[i,0],rate_at_marker_rad_s=q[i,3],thrust_N=q[i,6],probe_sha256=ramp))
                    print(hz,rate*sign,round(base['analytic_Nm'],6),[round(a['first_over_marker_Nm'],6)for a in lines[-4:]],flush=True)
    with (dest/'转动分辨率.csv').open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(lines[0]),lineterminator='\n');w.writeheader();w.writerows(lines)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path)
    p.add_argument('--out',type=Path,default=root/'验证/压力/静置');a=p.parse_args()
    scan(a.model,a.out,[1.,.1,.03],(1920,7680,30720))
