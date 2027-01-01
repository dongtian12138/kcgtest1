"""Offline clearance-only screen of possible wrist sectors. Held joint
angles come from a past recording, not a prediction of contact dynamics.
Moving the wrist changes those angles in the subsequent closed loop."""
from 进度 import *
from 接触扇区 import get
def review():
    v='P60';t='C_L09';p,m,o=paths(v,t);src=cmodel(v)
    sys.path[:0]=[str(src/'finish'),str(src)]
    from clear import transforms,check_shell
    tag='同抓/phase_grid/sector_load/C_L09_208_213';base=D/v/tag/'记录'
    cfg=read(p/'pickup/parameters.json');poses=get(v,base/'trace.csv.poses',31)
    rec=lines(base/'trace.csv.forces');check=next(x for x in rec if x['index']=='210')
    q=poses[(poses[:,0]>=float(check['t0'])-.40)&(poses[:,0]<=float(check['t1'])+.40)][::32]
    candidates=[]
    for angle in (0.,15.,-15.,-7.5,7.5):
        trial=q.copy();trial[:,7]-=math.radians(angle)
        T=transforms(trial);r=check_shell(T,cfg,q[:,0],(11,13,16),resolution=.05)
        names=('finger_f3Link3','finger_f2Link2','finger_f1Link3')
        result=[r[k]['lower_mm']for k in names]
        print(angle,np.round(result,3),[r[k]['hits'] for k in names],flush=True)
        candidates.append(dict(offset=angle,distances_mm=result,diagnostics=r))
    write(O/v/'松力轨迹/转位静态可行性.json',dict(candidates=candidates,source=sha(O/v/(tag+'.json')),solver=False,official=False,reader=sha(Path(__file__))))
if __name__=='__main__':assert __debug__;review()
