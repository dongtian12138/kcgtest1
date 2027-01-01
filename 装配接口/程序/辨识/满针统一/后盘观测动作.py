"""Recover inclination from the same camera pair already used for the
collar, only after a force-detected blocked entry. The estimate has an
explicit processing allowance before a corrective wrist action."""
from 指令 import once
from pathlib import Path
def compose(s):
    a='static thread_local BandFn band_view=nullptr;'
    s=once(s,a,a+'''
using AxisFn=int(*)(const double*,const double*,const double*,const double*,int,double,double*);
static thread_local AxisFn rear_reading=nullptr;
extern "C" void install_rear(AxisFn f){rear_reading=f;}''')
    a='                            tip_correction=tripod::scale(clearance/std::max(threshold,tripod::norm(moment)),moment);'
    # This is a direction of approach only. The time budget is guaranteed
    # by the controlled rollback; never wait on a result in a force step.
    return once(s,a,a+'''
                            // Same mounted camera pair. No measurement
                            // if there is insufficient time for readout
                            // before the rollback has been completed.
                            if(return_time>=.100 && rear_reading){
                                V3 sensed{};
                                const int ok=rear_reading(d->qpos,d->mocap_pos,d->mocap_quat,p.wire.y,j,d->time,sensed.data());
                                if(ok==1){
                                    const auto local=map3(transpose(p.servo.home.r),sensed);
                                    tripod::V tilt={local[0],local[1],0.};
                                    tip_correction=tripod::scale(std::min(1.,clearance/std::max(1.e-9,tripod::norm(tilt))),tilt);
                                }
                            }''')
def files(m):
    folder=m/'finish';s=(folder/'光学接口.py').read_text()
    # Keep the original optics backend, its sensor noise, fixed extrinsics,
    # occluders, arm adapter, cables, rolling and final independent checks.
    k='    return wrapped,sdk,projected,angular'
    return {'finish/光学接口.py':once(s,k,'''    from 后盘轴向 import aligned
    axis_type=ct.CFUNCTYPE(ct.c_int,tp,tp,tp,tp,ct.c_int,ct.c_double,tp)
    def rear(a,pose,angle,line,which,clock,dest):
        try:
            d.qpos[:]=np.ctypeslib.as_array(a,shape=(m.nq,))
            d.mocap_pos[:]=np.ctypeslib.as_array(pose,shape=(m.nmocap,3))
            d.mocap_quat[:]=np.ctypeslib.as_array(angle,shape=(m.nmocap,4))
            d.time=clock;mj.mj_kinematics(m,d)
            material=np.ctypeslib.as_array(line,shape=(1280,)).copy()
            cable=harness.occluder(material)
            views={k:acquire(k,cable,6800+which)for k in optics}
            begin=perf_counter()
            result=aligned(empty,views,CENTER,fit_rim,frame_cam,signal)
            elapsed=perf_counter()-begin
            with (out/"axis.jsonl").open("a")as file:
                print(json.dumps(dict(slot=which,at=clock,measurement=result,algorithm_s=elapsed),
                      allow_nan=False,ensure_ascii=False),file=file)
            np.savez_compressed(out/("axis_"+str(which)+".npz"),**{name+"_"+k:item for name,img in views.items()
                        for k,item in zip(("z","rays","matrix"),img)})
            if result["usable"]:
                np.ctypeslib.as_array(dest,shape=(3,))[:]=result["toward"]
                return 1
            return 0
        except Exception:
            traceback.print_exc()
            with (out/"band.error").open("a")as file:print("axis",which,file=file)
            return 0
    axis=axis_type(rear)
    sdk.install_rear.argtypes=[axis_type];sdk.install_rear.restype=None;sdk.install_rear(axis)
    return wrapped,sdk,projected,angular,axis'''),
       'finish/后盘轴向.py':Path(__file__).with_name('后盘轴向.py').read_text(),
       'finish/外环角观测.py':(folder/'外环角观测.py').read_text()}
