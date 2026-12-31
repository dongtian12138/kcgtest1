"""An independent sensor-scale reference for J599 A, measured before
any robot run, not a mandatory assembly score or real-world torque."""
from 支点 import *
import numpy as np,math
def calibration(U):
    rows=[]
    for hz in (7680,15360,30720):
        label='A_free_'+str(hz)
        path=AD/'验证/L定版/装配台架'/(label+'.json')
        info=read(path);x=np.load(U.parents[1]/'整圈数据'/(label+'.npy'))
        assert info['cycle_ok'] and info['max_pairs']==0 and hashlib.sha256(x.tobytes()).hexdigest()==info['record_sha']
        first=int(np.flatnonzero(x[:,7]>0)[0]);pre=float(x[:first,5].max())
        rows.append(dict(hz=hz,reference=sha(path),measurements=info['record_sha'],first=first,highest_before_Nm=pre,at_touch_Nm=float(x[first,5])))
    limit=math.ceil(1000.*max(z['highest_before_Nm']for z in rows))*.001
    config=dict(input='J599 S3 A. Coaxial loaded bench, no fingers, no cable. Upper observed approach drive rounded up to mNm. Not a hardware setpoint or release condition on its own.',
            records=rows,reference_Nm=limit,sensor_margin='3 times the quadrature sum of two torque noise floors',average_packets=12,
            window='50 ms at 240 Hz to span the 45 ms low-pass',script=sha(Path(__file__)))
    if (OUT/'标尺.json').exists():assert read(OUT/'标尺.json')==config
    else:write(OUT/'标尺.json',config)
    print(limit)
if __name__=='__main__':calibration(Path(sys.argv[1]))
