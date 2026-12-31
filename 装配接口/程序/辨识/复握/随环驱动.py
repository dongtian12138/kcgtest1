"""Single matched counterfactual to the high peak after slip. Allow a small
initial motion to acquire a flank. Thereafter let the delayed external phase
meter out additional wrist motion. Never trigger a positive seating vote.
Use one complete 0.25 s frame of logical latency. The physical simulator and
the original protection and proof protocol are unchanged."""
from pathlib import Path
import os,sys,json,datetime,ctypes,shutil
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import run,sha,read,once,table
CPP='finish/continuous.cpp'
def follow(s):
    key='    std::vector<double> scheduled;'
    s=once(s,key,key+'''
    std::ofstream track(std::string(log)+".follow");
    track<<"turn,tick,time,base,pending,applied,delta,credit,rotation"<<std::setprecision(16)<<std::endl;''')
    key='        double advance=0.,rotation=0.,jam=0.,previous_ramp=0.,removed=0.;'
    s=once(s,key,key+'''
        constexpr double frame_seconds=.25;
        // An experiment on the nominal 120-groove land. One spacing
        // is a control choice, not a limit on an actual article.
        constexpr double excursion=360./120.;
        const int frame_n=p.sys.hz/4;
        int delay_code=0,available_code=0;
        double approved=0.,change=0.;
''')
    key='                    removed+=(1.-fraction)*std::max(0.,ramp-previous_ramp);'
    s=once(s,key,'''                    // A falling load can release the old speed governor
                    // even though the ring stalls. Limit the increment using
                    // delayed observed progress plus an acquisition stroke.
                    const double headroom=std::max(0.,approved-rotation);
                    const double raw_rate=std::max(requested_rate*scale_time,
                          r[2]*std::max(0.,ramp-previous_ramp)/dt);
                    if(raw_rate>0.)fraction=std::min(fraction,headroom/(frame_seconds*raw_rate));
'''+key)
    key='            if(open_test && j==clock_turn+5 && i+1==N-p.sys.hz/2){'
    s=once(s,key,'''            if(flat && support && j==clock_turn && !reg.active && !bridge.bad &&
               i+1>=p.sys.hz/30 && (i+1-p.sys.hz/30)%frame_n==0){
                const int number=(i+1-p.sys.hz/30)/frame_n;
                available_code=delay_code;
                if(!number)delay_code=first_phase;
                else if(building)delay_code=first_phase;
                else{
                    delay_code=depth_camera(d->qpos,d->mocap_pos,d->mocap_quat,p.wire.y,-(10000+100*j+number),d->time);
                    if(delay_code<0)throw std::runtime_error("missing ring view");
                }
                if(first_phase>0 && available_code>0){
                    change=std::remainder(.5*(available_code-first_phase),45.);
                    // Use the current observation, not a cumulative maximum.
                    // A missing or wrapped frame grants no extra progression.
                    approved=std::max(0.,excursion+change);
                }else approved=0.;
                track<<j<<','<<number<<','<<d->time<<','<<first_phase<<','<<delay_code
                     <<','<<available_code<<','<<change<<','<<approved<<','<<rotation<<std::endl;
            }
'''+key)
    return s
def start(d,v):
    tag='C_L01';src=d/'合力输入/project/C';old=src/'模型';dst=d/'随环驱动/C';m=dst/'模型'
    r=d/'合力输入/来源'/tag
    o=v/'合力';q=o/'C_L01_project.json';last=read(q)
    assert not last['admissible'] and last['after']['receipt']==sha(src/tag/'receipt.json')
    assert last['common_physics']and last['after']['moments'][0]['ring_deg']<3.
    assert max(last['after']['during']['peak_finger_F123_N'])>max(last['before']['during']['peak_finger_F123_N'])
    original=read(src/'build.json');assert original['forward']==sha(here/'合力换算.py')
    assert all(sha(old/k)==u for k,u in original['source'].items())
    tip=r/'finish/trajectory.csv.at_133'
    assert sha(tip)==sha(src/tag/'trace.csv.at_133')
    assert not (dst/tag).exists()and shutil.disk_usage(d).free>311*2**30
    desired=follow((old/CPP).read_text())
    if not m.exists():
        shutil.copytree(old,m,ignore=shutil.ignore_patterns('bin','*.pyc','__pycache__'))
        (m/CPP).write_text(desired)
        original['changes'][CPP]=original['source'][CPP]=sha(m/CPP)
        original.update(slot_follower=sha(Path(__file__)),origin=sha(src/'build.json'))
        (dst/'build.json').write_text(json.dumps(original,ensure_ascii=False,indent=1)+'\n')
    record=read(dst/'build.json')
    assert record['slot_follower']==sha(Path(__file__))and (m/CPP).read_text()==desired
    assert all(sha(m/k)==h for k,h in record['source'].items())
    assert [k for k,h in record['source'].items()if read(src/'build.json')['source'][k]!=h]==[CPP]
    reg=dict(tag=tag,program=sha(Path(__file__)),evidence=sha(q),source=sha(src/tag/'receipt.json'),
           control=sha(dst/'build.json'),current=sha(m/CPP),state=sha(tip),from_grip=133,through=138,
           unchanged_min_seconds=1.3,registered=datetime.datetime.now(datetime.timezone.utc).isoformat(),
           first_stroke_deg=3.,interval_s=.25,latency_s=.25,measured_only=True,scored=False,
           criterion='versus clocking alone: higher retained feed, peak no higher, no alarm, fixture or erroneous release. Report unmetered projection separately.')
    path=o/'随环登记.json'
    if not path.exists():path.write_text(json.dumps(reg,indent=1)+'\n')
    else:assert read(path)==dict(reg,registered=read(path)['registered'])
    os.chdir(m);run(m,r,dst/tag,133)
    f=ctypes.CDLL(None).fflush;f.argtypes=[ctypes.c_void_p];f.restype=ctypes.c_int
    if f(None):raise OSError('flush')
    print(table(dst/tag/'trace.csv.regrasp'))
if __name__=='__main__':assert __debug__;start(*[Path(z).resolve()for z in sys.argv[1:3]])
