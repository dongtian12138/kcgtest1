"""Estimate self-occlusion from the empty socket and quantised robot
joints. No true plug, cable or contact state is involved. This prediction
chooses a posture only. Both simultaneous real views still have veto."""
from 支点 import *
import os,sys,inspect,math
import numpy as np
def planner(empty,profile):
    from types import SimpleNamespace
    from 后环测高 import points
    from twin.estimate import fit_rim
    from twin.route import CENTER
    from twin import proof
    from twin.camera import shadow
    origin,axes,_,_=fit_rim(points(empty,CENTER),True)
    # Ray plane of the nominal terminal rear annulus, in the camera
    # calibration from before insertion. No occupied image is read.
    calib=empty[2];frame=np.linalg.inv(CENTER)@calib
    v=empty[1]@frame[:3,:3].T@axes;o=(frame[:3,3]-origin)@axes
    depth=(profile[0]-profile[1]-o[2])/v[:,:,2]
    xy=o[:2]+v[:,:,:2]*depth[:,:,None]
    radius=np.linalg.norm(xy,axis=2)
    keep=(radius>8.6)&(radius<15.28)&(depth>20.)
    tile=SimpleNamespace(dirs=empty[1][keep].reshape(-1,1,3),shape=(int(keep.sum()),1),T=calib)
    az=np.arctan2(xy[:,:,1][keep],xy[:,:,0][keep]);angles=np.linspace(-np.pi,np.pi,13)
    def sample(enc,delta):
        q=enc.copy();q[6]+=delta
        mask=shadow(tile,calib,proof.fk(q),False).reshape(-1)>depth[keep]
        n=np.histogram(az[mask],angles)[0]
        return int(np.sum(n>=4)),int(mask.sum())
    def quality(enc,delta):
        # Prefer the closest posture when both have adequate support.
        orig=sample(enc,0.);mid=sample(enc,delta)
        return (int(orig[0]<8 and mid>orig),orig,mid)
    return quality
def preview(U,name):
    e=U/'V10/新策略/联试整程';m=e/'A/模型';sys.path[:0]=[str(m/'finish'),str(m)]
    from twin import proof
    from 指令与驱动 import raw
    for p in sorted((U/'统一闭环/实验'/name).glob('A*/记录')):
        if not (p/'run.json').exists():continue
        info=read(p.parent/'登记.json');tag=info['tag'];s=U/'统一闭环/来源'/tag
        with np.load(s/'pickup/depth.npz')as f:empty=[f['fixture_'+k]for k in ['z','rays','matrix']]
        fit=planner(empty,(30.31,15.0114));pose=raw(p/'trace.csv.poses',31)
        ctr=read(s/'finish/request.json')['corridor']['parameters'][1];g=raw(p/'trace.csv.sensing',14)
        for a in table(p/'trace.csv.regrasp'):
            j=int(a['open']);b=next(y for y in table(p/'trace.csv.forces')if int(y['index'])==j)
            ac=float(b['t0'])+1.2;i=int(np.argmin(abs(pose[:,0]-ac)))
            enc=proof.encode(pose[i,1:]);go=math.radians(g[g[:,1]==j][0,10]);delta=go-ctr
            print(p.parent.name,j,round(math.degrees(delta),2),fit(enc,delta),a['views'])
if __name__=='__main__':preview(Path(sys.argv[1]),sys.argv[2])
def generator(camera,ctrl):
    # Encode in the sensor adapter. The posture predictor receives
    # exactly the same seven robot and four hand encoders as proof.fk.
    from 续到撤手 import once
    camera=once(camera,'def install(code,m,trial,output):',inspect.getsource(planner)+'\ndef install(code,m,trial,output):')
    camera=once(camera,'    return wrapped,sdk','''    choose=planner(empty,profile)
    selector=ct.CFUNCTYPE(ct.c_int,tp,ct.c_double)
    def plan(a,delta):
        try:
            enc=proof.encode(np.ctypeslib.as_array(a,shape=(21,)))
            selection,stay,mid=choose(enc,delta)
            with (out/'view_plan.jsonl').open('a')as f:
                f.write(json.dumps(dict(encoded=enc.tolist(),change_rad=delta,selection=selection,stay=stay,mid=mid))+'\\n')
            return selection
        except Exception:
            traceback.print_exc();return -1
    projected=selector(plan)
    sdk.install_view.argtypes=[selector];sdk.install_view.restype=None
    sdk.install_view(projected)
    return wrapped,sdk,projected''')
    ctrl=once(ctrl,'using DepthFn=', '''using ViewFn=int(*)(const double*,double);
static thread_local ViewFn choose_view=nullptr;
extern "C" void install_view(ViewFn f){choose_view=f;}
using DepthFn=''')
    ctrl=once(ctrl,'        double view_time=0.;','''        bool center_open=false;
        double view_time=0.;''')
    ctrl=once(ctrl,'                else if(inspect_open && age>r[1] && !reg.active && !bridge.bad)', '''                else if(inspect_open && center_open && age>r[1] && !reg.active && !bridge.bad)''')
    a='            if(inspect_open && i+1==N-p.sys.hz/2 && !reg.active && !bridge.bad){'
    ctrl=once(ctrl,a,'''            // The encoder packet is consumed by the optical frontend only.
            // Keep both optical screens unchanged. No image chooses the motion.
            if(inspect_open && i+1==std::lround(r[1]/dt) && !reg.active && !bridge.bad){
                if(!choose_view)throw std::runtime_error("missing view selector");
                const int aim=choose_view(d->qpos,start[5]-channel.center);
                if(aim<0)throw std::runtime_error("unknown optical pose");
                center_open=aim==1;
            }
'''+a)
    return camera,ctrl
