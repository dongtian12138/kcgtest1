"""Read the actual flange contacts and local post-trigger path.
Project the original hand hulls on the finite flange's supporting plane.
A negative plane clearance alone is not a collision. Check the independent
per-step flange force stream separately, including the true net vector.
"""
from 进度 import *
import mujoco as mj
from 承载位置 import load,points,swept
from 接触扇区 import get
def observe(v,t,k,j,save=True,detail=False):
    d=D/v/k/'记录';p,g,o=paths(v,t)
    model=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));data=mj.MjData(model)
    x,n=load(model,data,p);parts=points(model)
    reg=read(d.parent/'登记.json')
    assert not reg['scored']
    y=get(v,d/'2.f64',22);u=get(v,d/'trace.csv.poses',31);a=get(v,d/'trace.csv.guard',78)
    mver=lines(d/'trace.csv.transfer_state')
    r=next(z for z in mver if int(z['index'])==j+1)
    hit=int(r['hit']);assert hit>0
    tick=int(a[0,0])-round(a[0,3]*7680)
    h=hit-tick-1;assert h>0 and h+1900<len(y)
    # As the position stream is written after integration, contact at
    # sample i uses the vertices from the preceding sample.
    base=max(1,h-768);end=min(len(y),h+3073)
    lower=swept(model,data,x,n,u[base-1:end-1,1:],-20.07,parts)
    wrist=np.empty(len(lower));palm=model.body('frozen_hand').id
    for i,q in enumerate(u[base-1:end-1,1:]):
        data.qpos[:]=q; mj.mj_kinematics(model,data)
        wrist[i]=(data.xpos[palm]-x)@n
    height=wrist-wrist[h-base]
    path=lower-lower[h-base]-height[:,None]
    flange=y[:,[21,15,9]]
    f=raw(d/'digits.f32.fixture',18)
    normal=np.zeros(flange.shape);net=np.zeros((len(y),3,3));names=set()
    if len(f):
        t0=f[:,0].astype(int);finger=2-f[:,3].astype(int)
        assert np.max(abs(y[t0,0]-f[:,1]))<1.e-8
        np.add.at(normal,(t0,finger),f[:,4]);np.add.at(net,(t0,finger),f[:,15:18])
        names={(model.geom(int(a)).name,model.geom(int(b)).name)for a,b in f[:,13:15]}
    assert np.allclose(flange,normal,rtol=1e-10,atol=1.e-9)
    loc=raw(d/'digits.f32',24,4)
    if len(loc)!=len(y):loc=get(v,d/'digits.f32',24,4)
    tip=loc[:,15:24].reshape(-1,3,3)[:,::-1].astype(float)
    assert np.max(abs(np.linalg.norm(tip,axis=2)-y[:,[19,13,7]]))<2.e-5
    complete=np.linalg.norm(tip+net,axis=2)
    contact=np.flatnonzero(flange.any(1))
    i0=int(lower[:,0].argmin())
    rec=dict(window=k,action=j,source=sha(d.parent/'登记.json'),unscored=True,reader=sha(Path(__file__)),
        step=hit,offset=h,trigger_s=y[h,0],fingertip_mm=lower[h-base].tolist(),min_plane_mm=lower.min(0).tolist(),
        at_min_ms=((lower.argmin(0)+base-h)/7.68).tolist(),palm_lift_at_min1=height[i0],tip_change_at_min1=path[i0,0],
        normal_max_N=flange.max(0).tolist(),fixture_step_count=len(contact),fixture_rows=len(f),
        max_fixture_net_N=np.linalg.norm(net,axis=2).max(0).tolist(),
        max_all_net_N=complete.max(0).tolist(),plug_net_N=y[:,[19,13,7]].max(0).tolist(),
        flange_contact_after_trigger_ms=((contact-h)/7.68).tolist(),geometry=sorted(names),
        trigger_evidence=r,fixture_impulse_Ns=(flange.sum(0)/7680).tolist(),contact_free=not len(contact))
    if save:write(O/v/'松力轨迹'/('-'.join(Path(k).parts)+'_'+str(j)+'.json'),rec)
    print(t,k.split('/')[-2],j,'at trigger',np.round(rec['fingertip_mm'],3),'low',np.round(rec['min_plane_mm'],3), 'steps',len(contact), 'peak',np.round(rec['max_all_net_N'],2))
    if detail:
        print('ms, F123 clearance, palm lift, F1 axial relative to palm, q18, hand force')
        for ms in [-100,0,25,50,75,80,90,92,95,100,110,125,150,180,200,250,300,350,400]:
            i=h-base+int(round(ms*7.68))
            print(ms,np.round(lower[i],3),np.round([height[i],path[i,0],u[base+i-1,19],complete[base+i,0]],4))
    return rec
if __name__=='__main__':assert __debug__;observe(*sys.argv[1:4],int(sys.argv[4]),detail='-d' in sys.argv)
