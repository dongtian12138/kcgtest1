"""Controller changes for in-hand gripping. Images come from the existing
sensors only after release. The original withdrawal and optical veto remain
on an independent path. The new interface returns one angle or no signal.
"""
from 指令 import once
from pathlib import Path
import hashlib
def proposed(src):
    k='static thread_local DepthFn depth_camera=nullptr;'
    src=once(src,k,k+'''
using BandFn=double(*)(const double*,const double*,const double*,const double*,int,double);
static thread_local BandFn band_view=nullptr;
extern "C" void install_band(BandFn f){band_view=f;}''')
    k='    int views=-2;'
    src=once(src,k,k+'''
    // At most one unconsumed sector observation. Relative angle of
    // the coupling collar, known only modulo its eight scallops.
    double collar_observation=0.;
    bool collar_visible=false;''')
    k='        std::array<double,COL> rewind{};'
    src=once(src,k,'''        // A successful grip measured at rest by the same two cameras
        // provides one nominal landing angle for the whole connector type.
        // Do not chase an apparent offset smaller than half a flute.
        bool visual_return=false;
        if(mode==3 && engaged && r[7]>0. && collar_visible && mark.high &&
           mark.bearing && channel.valid && !reverse_next && !reg.active &&
           !reg.off_crown && !bridge.bad){
            const auto* arm=p.servo.m;
            const auto* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
            const double current=(a.goal[5]-channel.center)/rad,q=p.servo.enc->qpos[6];
            const double edge=steering[0]==2.?.5*r[7]:28.;
            const double hi=std::min(edge,current+(q-soft[12])/rad-4.);
            const double lo=std::max(-edge,current-(soft[13]-q)/rad+4.);
            const double sweep_need=std::min(r[7],12.+last_unload[10]);
            constexpr double repeat=360./8.,landing=38.25;
            const double wanted=(collar_observation-channel.center)/rad-landing;
            const double candidate=wanted+repeat*std::floor((hi-wanted)/repeat);
            const double prediction=(window_start-channel.center)/rad;
            if(candidate>=lo+sweep_need && candidate<=hi &&
               std::abs(std::remainder(prediction-candidate,repeat))>.5*1.98){
                window_start=channel.center+candidate*rad;
                visual_return=true;
            }
            collar_visible=false;
        }
'''+k)
    old='(touch.useful||clamp.challenge.active)'if 'double support_from=0.'in src else 'touch.useful'
    src=once(src,'if(mode==3 && engaged && r[7]>0. && mark.high && '+old+' && channel.valid){',
        'if(mode==3 && engaged && r[7]>0. && mark.high && ('+old+'||visual_return) && channel.valid){')
    k='        if(mode==6){grasp_pose=a.goal;recover=false;touch={};}'
    src=once(src,k,'        if(mode==6){grasp_pose=a.goal;recover=false;touch={};collar_visible=false;}')
    k='            if(inspect_open && i+1==std::lround((r[1]-.25)/dt) && !reg.active && !bridge.bad){'
    # The original full open slot has an additional 1 s hold. Use the
    # image only in the later unladen wrist return. Never inspect keys.
    return once(src,k,'''            if(open_test && !inspect_open && flat && mark.high && mark.bearing &&
               !reverse_next && !reg.active && !bridge.bad && channel.valid &&
               i+1==N-3*p.sys.hz/4){
                if(!band_view)throw std::runtime_error("missing grip-band observation");
                const double sector=band_view(d->qpos,d->mocap_pos,d->mocap_quat,p.wire.y,j,d->time);
                if(std::isfinite(sector) && sector>=0. && sector<45.){
                    collar_observation=sensor.q[5]+rad*sector;
                    collar_visible=true;
                }
            }
'''+k)
def optical(src):
    # Reuse the original noisy renderer, including occlusion and all
    # encoder and extrinsic effects. The estimator has no mjData input.
    k='    return wrapped,sdk,projected'
    return once(src,k,'''    from 外环角观测 import infer,period
    from time import perf_counter
    band_type=ct.CFUNCTYPE(ct.c_double,tp,tp,tp,tp,ct.c_int,ct.c_double)
    def band(a,pose,angle,line,which,clock):
        try:
            d.qpos[:]=np.ctypeslib.as_array(a,shape=(m.nq,))
            d.mocap_pos[:]=np.ctypeslib.as_array(pose,shape=(m.nmocap,3))
            d.mocap_quat[:]=np.ctypeslib.as_array(angle,shape=(m.nmocap,4))
            d.time=clock;mj.mj_kinematics(m,d)
            material=np.ctypeslib.as_array(line,shape=(1280,)).copy()
            cable=harness.occluder(material)
            imgs={k:acquire(k,cable,6800+which)for k in optics}
            begin=perf_counter()
            measurement=infer(empty,imgs,CENTER,fit_rim,frame_cam,rays.usd("nut"),float(signal[0]))
            cost=perf_counter()-begin
            pair=measurement['views']
            ok=measurement.get("valid",False) and len(pair)==2 and all(
              "angle"in e and e["peak"]>.5 and e["contrast"]>1.5/np.sqrt(e["samples"]) and
              e["residual"]<2.*signal[0] for e in pair.values())
            ok=bool(ok and abs(period(pair["wrist"]["angle"]-pair["fixed"]["angle"]))<.5*1.84)
            with (out/"band.jsonl").open("a")as file:
                file.write(json.dumps(dict(slot=which,time=clock,measurement=measurement,valid=ok,cost_s=cost),
                    allow_nan=False,ensure_ascii=False)+"\\n")
            np.savez_compressed(out/("band_"+str(which)+".npz"),**{name+"_"+k:item for name,img in imgs.items()
                 for k,item in zip(("z","rays","matrix"),img)})
            return float(measurement["phase"]) if ok else -1.
        except Exception:
            traceback.print_exc()
            with (out/"band.error").open("a")as file:file.write(str(which)+"\\n")
            return -1.
    angular=band_type(band)
    sdk.install_band.argtypes=[band_type];sdk.install_band.restype=None;sdk.install_band(angular)
    return wrapped,sdk,projected,angular''')
def files(m):
    return {'finish/光学接口.py':optical((m/'finish/光学接口.py').read_text()),
            'finish/外环角观测.py':(Path(__file__).parent/'外环角观测.py').read_text()}
def ids(m):return {k:hashlib.sha256(v.encode()).hexdigest()for k,v in files(m).items()}
def local(m):
    f=m/'finish/光学接口.py'
    scope={'__file__':str(f),'__name__':'isolated_band'}
    exec(compile(files(m)['finish/光学接口.py'],str(f),'exec'),scope)
    return scope['install']

def demonstrated(s):
    # From the *carrying* part of the same reference trajectory.
    # Express the phase to the existing quarter-degree observation grid.
    return once(proposed(s),'repeat=360./8.,landing=38.25;',
                 'repeat=360./8.,landing=40.50;')
