"""Local first-contact atlas of a single *unchanged* closure. No forces,
dynamics or trial grading. An offline size check for swivel authority."""
from 公用 import *
import inspect,numpy as np
import 静态法向 as surface
from 指令 import once
def test(v,t,j,seconds):
    src=inspect.getsource(surface.test)
    src=src[:src.index('    angles=np.arange')]
    src=once(src,'''    q=raw(f/'trajectory.csv.poses',31)[tick,1:].copy()''','''    tick+=round(seconds*7680)
    q=raw(f/'trajectory.csv.poses',31)[tick,1:].copy()''')
    src=once(src,'        data.qpos[29]+=math.radians(angle)','''        data.qpos[[7,16]]+=math.radians(swivel)
        data.qpos[29]+=math.radians(angle)''')
    src+="""
    rows=[]
    # Two pitch periods around the recorded bearing. Swivel commands
    # are in multiples of one nominal Hall interval. Distinct probes
    # represent virtual finger apertures, not actual motor commands.
    for swivel in .45*np.arange(-8,9):
        for angle in np.arange(-2.,2.001,.05):
            for k in range(3):
                lo=-1.7;hi=1.7
                if not snap(0.,angle,k,hi):continue
                for n in range(12):
                    slide=.5*(lo+hi)
                    if snap(0.,angle,k,slide):hi=slide
                    else:lo=slide
                hit=snap(0.,angle,k,hi+.003)
                if not hit:continue
                c=min(hit)
                rows.append([swivel,angle,k+1,hi,*c[1:]])
    return rows,tick
"""
    ns=dict(vars(surface),seconds=seconds)
    exec(compile(src,'<angular probe>','exec'),ns)
    values,index=ns['test'](v,t,j)
    x=np.asarray(values)
    dest=O/v/'掌轴方向'
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/(t+'-'+str(j)+'-'+str(seconds)+'.csv')
    np.savetxt(path,x,delimiter=',',header='palm_offset_deg,phase_deg,digit,radial_mm,circumferential,axial,radius_mm,z_mm',comments='',fmt='%.8g')
    stat=[]
    for a in np.unique(x[:,0]):
        k=x[x[:,0]==a];full=np.unique(k[:,1],return_counts=True)
        y=k[np.isin(k[:,1],full[0][full[1]==3])]
        if not len(y):continue
        w=y[:,4].reshape(-1,3)
        lim=np.clip(w,-1.,1.)
        trig=(lim+.45*np.sqrt(1.-lim*lim))/np.hypot(1.,.45)
        torque_optimistic=27.6*(trig*y[:,6].reshape(-1,3)*.001).sum(1)
        az=y[:,1].reshape(-1,3)[:,0];index0=np.argmin(abs(az))
        stat.append(dict(offset=a,full=len(w),near=w[index0].tolist(),best_min=float(np.max(w.min(1))),
            favorable=int(np.sum((w>.32).all(1))),upper=float(torque_optimistic.max())))
    print('trial',j,seconds,'rows',len(x))
    print('raw',next((a for a in stat if abs(a['offset'])<.001),None))
    print('peak',max(stat,key=lambda a:a['best_min']))
    write(path.with_suffix('.json'),dict(action=j,seconds=seconds,step=index,version=v,trial=t,source=sha(Path(__file__)),base=sha(Path(surface.__file__)),samples=sha(path),
         samples_at_pose=stat,scored=False,integration_steps=0,scope='Independent radial touches. Not simultaneous contact. The optimistic cone projection at 27.6 N is not a prediction.'))
if __name__=='__main__':assert __debug__;test(sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]))
