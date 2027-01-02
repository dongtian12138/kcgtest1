"""Express a sensed insertion normal in the restarted tool axes.
All inputs to compensate() are delivered, quantized arm readings.
Geometry and high-rate poses are used only by audit(), offline.
"""
import numpy as np

def compensate(packet):
    """Return X and Y angles of an XYZ command that realigns the z-axis.
    The z component of the tool command is left to the existing spin policy.
    """
    roll,pitch,yaw=packet[6:9]
    s,c=np.sin([roll,pitch,yaw]),np.cos([roll,pitch,yaw])
    x=s[0]*s[2]-c[0]*s[1]*c[2]
    y=s[0]*c[2]+c[0]*s[1]*s[2]
    z=c[0]*c[1]
    if not z>0 or packet[2]!=1:raise ValueError('invalid final arm sample')
    return np.array([np.arctan2(-y,z),np.arctan2(x,np.hypot(y,z))])

def audit(v):
    from 进度 import paths,read,sha,D,O,cmodel,spec,write,HERE
    from scipy.spatial.transform import Rotation
    import sys
    m=cmodel(v)
    sys.path[:0]=[str(m/'finish'),str(m)]
    from path import state
    from clear import transforms
    from twin.arm import H_B,flip
    from twin.route import CENTER,pose
    def rot(r):
        return Rotation.from_euler('XYZ',r).as_matrix()
    def angle(R):
        return float(np.degrees(np.arctan2(np.hypot(R[2,0],R[2,1]),R[2,2])))
    def prop(R):
        return dict(deg=angle(R),worst_difference_at_diameter_mm=47.2*float(np.linalg.norm(R[2,:2])))
    checks=['physics/robot.hpp','physics/insert.cpp','physics/capture.hpp','physics/sample.hpp',
              'finish/continuous.cpp','finish/cable_view.py','finish/corridor.hpp','finish/plant.hpp','finish/start.py']
    files={k:sha(m/k)for k in checks}
    cfg=spec(v)
    for k in files:assert files[k]==cfg['assembly'][k]
    out=[]
    for f in sorted((O/v/'记录').glob('C_???/登记.json')):
        t=f.parent.name;p,g,o=paths(v,t)
        if not ((o/'整程.json').exists()or(o/'求解中止.json').exists()):continue
        assert read(f)['program']==cfg['root']
        files_run=['start/poses.npy','start/carry.npz','start/packets.npz','pickup/prefix.json',
                   'pickup/parameters.json','finish/request.json']
        h={k:sha(p/k)for k in files_run}
        if (p/'manifest.json').is_file():
            index=read(p/'manifest.json')
            assert all(h[k]==index[k] for k in h)
        req=read(p/'finish/request.json')
        assert req['initial']==h['start/carry.npz']
        b=read(p/'pickup/prefix.json')['observations']
        with np.load(p/'start/packets.npz')as tap:raw=tap['samples'][-1]
        with np.load(p/'start/carry.npz')as c:E=c['estimate']
        assert E.tolist()==b['observer_transform']
        active=np.array(req['corridor']['parameters'][6:8])
        assert np.array_equal(active,-raw[6:8])
        # Recreate the two encoder references, exactly once at the interface.
        data=np.stack((np.load(p/'start/poses.npy',mmap_mode='r')[0],state(p/'start/carry.npz','live')))
        data[:,1:8]=np.rint(data[:,1:8]/1e-6)*1e-6
        tf=transforms(data)[:,8]@E
        encoder=tf[0,:3,:3].T@tf[1,:3,:3]
        seen=rot(raw[6:9]);alt=compensate(raw)
        reference=np.array(read(p/'pickup/parameters.json')['socket'])[:3,:3]
        live=reference.T@tf[1,:3,:3]
        rows={}
        for name,a in [('direct',active),('rotated',alt)]:
            cmd=rot([*a,0.])
            rows[name]=dict(command_deg=np.degrees(a).tolist(),in_received_packet=prop(seen@cmd),
                         in_encoder=prop(encoder@cmd),against_fixture=prop(live@cmd))
        # Independent matrix product with nonzero ring angle and calibrated
        # centre offset. The intrinsic Z rotation does not change the normal.
        q=np.array(req['corridor']['parameters'][4:6]);R0=rot([*q,0.])
        nominal=(H_B@flip)[:3,:3]
        assert np.linalg.norm(R0-nominal.T@E[:3,:3])<.003
        checks=[]
        for roll in np.linspace(-np.pi,np.pi,33):
            z=rot([*alt,roll])@R0@E[:3,:3].T@nominal
            checks.append(angle(seen@z))
        assert rows['rotated']['in_received_packet']['deg']<1e-10
        rec=dict(t=t,measure_deg=np.degrees(raw[6:9]).tolist(),sample=int(raw[0]),files=h,**rows,
                 entry_error_deg=angle(seen.T@encoder),max_with_estimated_hand_deg=max(checks),
                 ref_seat_axis_mismatch_deg=angle(reference.T@tf[0,:3,:3]))
        out.append(rec)
        print(t,'yaw',round(rec['measure_deg'][2],2),'before/after deg',
              *(round(rows[k]['against_fixture']['deg'],4) for k in ('direct','rotated')),
              'meas_error',round(rec['entry_error_deg'],4),'offset',round(max(checks),6))
    write(O/v/'交接轴系核对.json',dict(v=v,program=cfg['root'],reader=sha(HERE/'交接轴系.py'),
       files=files,at_neutral_command=True,scored=False,rig_moves=False,nominal_radius_mm=23.6,cases=out))
if __name__=='__main__':
    import sys
    assert __debug__
    audit(sys.argv[1])
