"""Screen an axial contact band against the original fingertip hulls
and the front plane of the panel. This is an offline exclusion screen.
Keep the native full geometry survey and actual flange-contact stream."""
from 进度 import *
import mujoco as mj
from 承载位置 import load,points,swept
def floor(v,t,j,k,mode=None,check_all=False):
    trial,meter,o=paths(v,t)
    file=trial/'start/live.mjb'
    m=mj.MjModel.from_binary_path(str(file));d=mj.MjData(m)
    x,n=load(m,d,trial);parts=points(m)
    dims=read(package(v)/'模型/spec.json')['shell']
    plate=dims['flange_thickness']-dims['flange_end']
    assert abs(plate+20.07)<1e-7
    if mode:
        folder=D/v/'试段'/mode/f'{t}_{j}_{k}'/'记录';c=folder/'trace.csv'
        q=raw(folder/'thread.f64',18)
    else:
        folder=trial/'finish';c=folder/'trajectory.csv';q=raw(folder/'m2_steps.f64',18)
    g=raw(c.with_suffix('.csv.poses'),31);a=lines(c.with_suffix('.csv.forces'))
    out=[];first=0
    for r in a:
        i=int(r['index']);end=first+int(r['steps'])
        if i<0:continue
        if j<=i<=k and end<=min(len(q),len(g)):
            l=max(0,first-1);h=end-1
            z=np.arange(l,h,1 if check_all else 32)
            if len(z):
                bound=swept(m,d,x,n,g[z,1:],plate,parts)
                distance=bound-(15.0114-q[z,16,None])
                out.append(dict(index=i,points=len(z),phase=int(r['act']),lower=bound.min(0).tolist(),
                         projected_to_stop=distance.min(0).tolist()))
        first=end
    if not out:return
    print('mm before & translated',len(out),round(min(min(i['lower'])for i in out),3),round(min(min(i['projected_to_stop'])for i in out),3))
    for i in out:
        if i['phase']in (6,4,2,5):print(i['index'],i['phase'],np.round(i['lower'],2),np.round(i['projected_to_stop'],2))
    return out
if __name__=='__main__':assert __debug__;floor(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]if len(sys.argv)>5 else None)
