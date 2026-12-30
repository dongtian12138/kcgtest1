"""Short ground test of transverse wrist admittance at the grip plane.
Exactly one supported turn and the originally scheduled transfer/open.
No access to part motion or contact solutions. The state is local to the
grasp and is relaxed once the fingers are open. No changes to permissions.
"""
from pathlib import Path
import sys,json,os,shutil,ctypes,datetime
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import run,once,sha,read,table
def build(src,dest):
    assert not dest.exists()
    spec=read(src.parent/'build.json')
    assert all(sha(src/k)==v for k,v in spec['source'].items())
    shutil.copytree(src,dest,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
    f=dest/'finish/continuous.cpp';s=f.read_text()
    key='    for(int j=at;j<count;j++){'
    s=once(s,key,'''    // One-grip instrumented test. No end-of-assembly grade here.
    tripod::V cant{};
    std::ofstream pivot_log(std::string(log)+".pivot");
    pivot_log<<"step,action,rx,ry,dx,dy,load1,load2,load3"<<std::setprecision(16)<<std::endl;
    for(int j=at;j<count;j++){
        if(j==at+6)return;
''')
    key='                auto target=channel.command(a.goal,blend);'
    s=once(s,key,'''                // Rotate about the same estimated grip plane used for the
                // wrist measurement. Positive per-finger axial reaction calls
                // for an upward adjustment of that digit's point.
                using tripod::V;
                if(mode==6 && support && flat && !reg.active && !bridge.bad &&
                    age>.25 && tripod::min3(bridge.smooth)>.45){
                    V local{};
                    for(int k=0;k<3;k++)
                        local=tripod::sum(local,tripod::scale(-2./(3.*tripod::radius)*reg.model.axial[k],tripod::t[k]));
                    // 0.02 mm/s/N of differential reaction, leaking to
                    // neutral in .4 s. Limit the overall command to .2 deg.
                    auto tilt=tripod::apply(tripod::rot(sensor.q),tripod::apply(tripod::rot(channel.offset),local,true));
                    tilt[2]=0.;
                    V velocity=tripod::sub(tripod::scale(.020,tilt),tripod::scale(2.5,cant));
                    velocity=tripod::scale(std::min(1.,(.6*rad)/std::max(1.e-10,tripod::norm(velocity))),velocity);
                    cant=tripod::sum(cant,tripod::scale(dt,velocity));
                    cant=tripod::scale(std::min(1.,(.20*rad)/std::max(1.e-10,tripod::norm(cant))),cant);
                }
                auto nominal=a.goal;
                const double weight=mode==3?1.-ramp:1.;
                const double rx=cant[0]*weight,ry=cant[1]*weight;
                nominal[3]+=rx;nominal[4]+=ry;
                nominal[0]-=42.6*ry;nominal[1]+=42.6*rx;
                if(delivered)pivot_log<<step<<','<<j<<','<<rx<<','<<ry<<','<<nominal[0]-a.goal[0]<<','<<nominal[1]-a.goal[1]
                    <<','<<reg.model.axial[2]<<','<<reg.model.axial[1]<<','<<reg.model.axial[0]<<'\\n';
                auto target=channel.command(nominal,blend);''')
    f.write_text(s)
    spec.update(test_only=True,pivot=sha(Path(__file__)),origin=sha(src.parent/'build.json'))
    spec['source']['finish/continuous.cpp']=spec['changes']['finish/continuous.cpp']=sha(f)
    (dest.parent/'build.json').write_text(json.dumps(spec,indent=1,ensure_ascii=False)+'\n')
def launch(z,v):
    e=z/'新策略/终检版';root=e/'静置/C';tag='C_L01'
    prior=root/tag;orig=root/'来源'/tag;dest=e/'腕柔/C';model=dest/'模型'
    assert read(prior/'receipt.json')['station']==118
    assert sha(orig/'manifest.json')==read(prior/'receipt.json')['source']
    assert read(prior/'receipt.json')['build']==sha(root/'build.json')
    assert shutil.disk_usage(root).free>310*2**30
    if not model.is_dir():build(root/'模型',model)
    b=read(dest/'build.json');assert sha(Path(__file__))==b['pivot']
    assert all(sha(model/k)==x for k,x in b['source'].items())
    rec=v/'腕柔';rec.mkdir(exist_ok=True,parents=True)
    shift=[k for k,x in read(root/'build.json')['source'].items()if b['source'][k]!=x]
    assert shift==['finish/continuous.cpp']
    contract=dict(tag=tag,control=sha(dest/'build.json'),changed=shift,source=b['pivot'],scored=False,at=118,last=123,
        created=datetime.datetime.now(datetime.timezone.utc).isoformat(),initial=sha(orig/'finish/trajectory.csv.at_118'),
        compared=sha(prior/'receipt.json'),reference=sha(v/'复探前/C_L01.json'),unchanged_min_steps=1920,
        compliance_mm_per_N=.008,rate_deg_per_s=.6,amplitude_deg=.2,lever_mm=42.6,decay_s=.4,delay_s=.25,
        question='can force balancing improve retained advance at otherwise identical finger and wrist settings?',
        criterion='retain more depth through the end of opening without new guard, fixture contact or higher peak force')
    plan=rec/'登记.json'
    if not plan.exists():plan.write_text(json.dumps(contract,indent=1)+'\n')
    prior_contract=read(plan)
    assert dict(contract,created=prior_contract['created'])==prior_contract
    os.chdir(model)
    if not (dest/tag/'receipt.json').is_file():run(model,orig,dest/tag,118)
    fflush=ctypes.CDLL(None).fflush;fflush.argtypes=[ctypes.c_void_p];fflush.restype=ctypes.c_int
    if fflush(None):raise OSError('history flush')
    print(table(dest/tag/'trace.csv.regrasp'))
if __name__=='__main__':
    assert __debug__;launch(*[Path(a).resolve()for a in sys.argv[1:]])
