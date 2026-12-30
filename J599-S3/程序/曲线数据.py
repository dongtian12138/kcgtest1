"""Export native-step event labels together with the 1 ms instrument data.
The events come from the solver output. No count or angle is set in the viewer.
"""
import numpy as np,json,sys
from 验证摘要 import R,V,root,sha,read,expect
p={}
for code in 'ABC':
    file=R/'resolution'/f'{code}_S3_512000.csv';row=read(file.with_suffix('.json'))
    expect(row['recorder_sha256']==sha(file),file)
    a=np.genfromtxt(file,names=True,delimiter=',')
    for k in ('tighten','loosen'):
        v=row[k];v['events']=[dict(e)for e in v['events']]
    expect(np.allclose(np.diff(a['t']),.001),'sampling')
    torques=np.c_[a['drive'],a['theta']*180/np.pi,a['omega'],a['D'],a['setback'],a['lip'],a['pin_axial'],a['normal_seat']]
    x=torques.copy()
    for j,r in enumerate([2,5,4,5,5,3,3,3]):x[:,j]=x[:,j].round(r)
    compare={}
    for name in ('S3','flat','mirror','symmetric','dense'):
        s=row if name=='S3'else read(R/'controls'/f'{code}_{name}.json')
        expect(s['input_sha256']==row['input_sha256'],name)
        compare[name]=[s['tighten']['n'],s['loosen']['n']]
    clock=[]
    for f in sorted((R/'clock').glob(f'{code}_*.json')):
        z=read(f);clock.append([z['rate_rad_s'],z['damping_Nms_rad'],z['tighten']['n'],z['loosen']['n'],z['cycle_ok']])
    # Track strongest signed extraction resistance of the local lip force even when it is not a dwell.
    lo=round(row['reverse_start_s']*1000)
    idx=int(a['lip'][lo:].argmin()+lo)
    p[code]=dict(raw=x.tolist(),t0=row['first_turn_s'],back=row['reverse_start_s'],
           unthread=row['mesh_free_by_s'],loosen=row['loosen'],tighten=row['tighten'],
           held=row['hold_min_shoulder_N'],clock=clock,reference=compare,lip=idx if a['lip'][idx]<-1 else None)
dest=root/'视图/J599_三次卡顿.html'
dest.write_text((root/'程序/手感页.in').read_text().replace('@@RAW@@',json.dumps(p,separators=(',',':'),ensure_ascii=False,allow_nan=False)))
print(dest.name,dest.stat().st_size)
