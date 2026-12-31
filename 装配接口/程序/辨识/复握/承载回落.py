"""One local test for losing a geometric contact flank. The previous
load maximum is only a deceleration trigger. All terminal decisions still
consume the measured readings at the actual end of the future stroke.
"""
from pathlib import Path
import sys,os,datetime,shutil,ctypes,json,math
import numpy as np
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import run,read,sha,table,once
from 合力核验 import series
def model(s):
    hook='    std::vector<double> scheduled;'
    s=once(s,hook,hook+'''
    std::ofstream decay(std::string(log)+".decay");
    decay<<"turn,step,age,encoder,mean_peak,current,threshold,prior_fraction"<<std::setprecision(16)<<std::endl;''')
    mark='        double brake_start=-1.;'
    s=once(s,mark,mark+'''
        double loaded_roll=0.,loaded_peak=0.,last_fraction=1.,brake_cap=1.;''')
    key='                curve.observe(packet,reference,.001*r[7],r[19],r[23]);'
    s=once(s,key,key+'''
                if(curve.maximum>loaded_peak){
                    loaded_peak=curve.maximum;loaded_roll=packet.roll;
                }''')
    key='                if((support||confirm_once) && brake_start<0. && brake_time>0. &&'
    s=once(s,key,'''                // Nominal smooth circular grip at the existing per-finger
                // simulation budget. Estimate only. No use in acceptance.
                const double smooth_capacity=3.*.001*tripod::radius*tripod::mu*
                            tripod::limit/std::hypot(1.,tripod::mu);
                const double present=packet.moment-reference.ref_m;
                if(delivered && flat && support && !building && !reg.active && !bridge.bad &&
                   moving+brake_time<r[1] && brake_start<0. && brake_time>0. &&
                   curve.supported(r[23]) && loaded_peak>smooth_capacity+3.*reference.sm &&
                   loaded_peak-present>3.*std::sqrt(2.)*reference.sm && present>.55+3.*reference.sm &&
                   loaded_roll-packet.roll>=.10-1.e-8){
                    // Brake normally and never reaccelerate in response
                    // to the pressure dropping during release of a flank.
                    brake_cap=last_fraction; brake_start=moving;
                    decay<<j<<','<<step<<','<<age<<','<<packet.roll<<','<<loaded_peak<<','<<present<<','
                         <<smooth_capacity+3.*reference.sm<<','<<last_fraction<<std::endl;
                }
'''+key)
    key='                    removed+=(1.-fraction)*std::max(0.,ramp-previous_ramp);'
    return once(s,key,'''                    fraction=std::min(fraction,brake_cap);
                    last_fraction=fraction;
'''+key)
def detect(p,k):
    r=series(p,'trace.csv.sensing',14);a=r[r[:,1]==k]
    obs=next(x for x in table(p/'trace.csv.lock')if x['index']==str(k))
    m=a[:,3]-float(obs['open_Nm']);sigma=float(obs['sigma_Nm'])
    threshold=3*.0236*.45*30./math.hypot(1.,.45)+3*sigma
    peak=0.;prev=0.;cnt=0.;qualified=False
    # The following is an off-line sufficiency check on an unchanged
    # prefix. The tested controller uses its own supported() predicate.
    for n in range(23,len(a)):
        w=m[n-23:n+1].mean()
        if w>peak:peak=w;prev=a[n,5]
        if peak>threshold and peak-m[n]>3*math.sqrt(2.)*sigma and m[n]>.55+3*sigma and prev-a[n,5]>=.10-1.e-8:
            return dict(sample=n,roll=float(a[n,5]),peak=float(peak),now=float(m[n]),step=int(a[n,0]),threshold=threshold)
    return None
def setup(d,v):
    path=v/'合力';p=path/'继承_follow.json';u=read(p);tag='C_L01'
    assert u['all_shared']and not u['after']['alarm'] and u['new_probe']['active']=='0'
    upper=read(path/'法压上界.json')
    first=next(r for r in upper['cases'] if r['case']=='随环限转')
    assert first['actual_max100']['relaxed_Nm']>1.37 and first['end100']['relaxed_Nm']<1.
    prior=d/'复探继承/follow';a=prior/'模型';dst=d/'承载回落/C';m=dst/'模型'
    history=read(prior/'build.json')
    assert u['registered']==sha(prior/tag/'receipt.json')
    assert all(sha(a/k)==y for k,y in history['source'].items())
    if not m.exists():
        assert shutil.disk_usage(d).free>311*2**30
        shutil.copytree(a,m,ignore=shutil.ignore_patterns('bin','*.pyc','__pycache__'))
        key='finish/continuous.cpp';(m/key).write_text(model((a/key).read_text()))
        history['changes'][key]=history['source'][key]=sha(m/key)
        history.update(decay=sha(Path(__file__)),unbraked=sha(prior/'build.json'))
        (dst/'build.json').write_text(json.dumps(history,indent=1,ensure_ascii=False)+'\n')
    state=read(dst/'build.json')
    assert state['decay']==sha(Path(__file__)) and all(sha(m/k)==y for k,y in state['source'].items())
    assert [k for k,y in read(prior/'build.json')['source'].items()if state['source'][k]!=y]==['finish/continuous.cpp']
    edge=detect(prior/tag,133)
    assert edge is not None
    plan=path/'回落登记.json'
    reg=dict(source=sha(Path(__file__)),trial=tag,first=133,last=138,previous=sha(p),control=sha(dst/'build.json'),
           reference=sha(path/'法压上界.json'),stamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
           inherited=sha(prior/tag/'trace.csv.at_133'),projected_event=edge,scored=False,
           criterion='actual transfer enabled and verified after the measured brake, grip peak and retained feed no worse than the steady phase drive, no protective event, fixture contact or false permission')
    if plan.exists():assert read(plan)==dict(reg,stamp=read(plan)['stamp'])
    else:plan.write_text(json.dumps(reg,indent=1)+'\n')
    t=d/'合力输入/来源'/tag
    assert sha(t/'finish/trajectory.csv.at_133')==reg['inherited']
    if not (dst/tag).exists():
        os.chdir(m);run(m,t,dst/tag,133)
        handle=ctypes.CDLL(None).fflush;handle.argtypes=[ctypes.c_void_p];handle.restype=ctypes.c_int
        if handle(None):raise OSError('flush')
    print(table(dst/tag/'trace.csv.decay'),table(dst/tag/'trace.csv.regrasp'))
if __name__=='__main__':assert __debug__;setup(*map(lambda x:Path(x).resolve(),sys.argv[1:3]))
