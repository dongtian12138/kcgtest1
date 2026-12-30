"""Use phase, not nominal elapsed wall time, for the force-limited arc.
The actuator sample stream, independent stops, maximum rate and total
preallocated action duration are unchanged. Only a matched local pilot.
"""
from pathlib import Path
import sys,os,datetime,json,shutil,ctypes
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import run,once,read,sha,table
def change(code):
    code=once(code,'        double brake_start=-1.;','''        double brake_start=-1.;
        double path_clock=0.,last_clock=0.;
        const bool paced=support && tripod::flat_finish;
        const double action_time=N*dt;
        std::ofstream clock_log;
        if(paced){
            clock_log.open(std::string(log)+".paced");
            clock_log<<"index,step,t,phase,limit,effort_fraction,brake,rate,angle,reference,duration,remaining"<<std::setprecision(16)<<std::endl;
        }''')
    code=once(code,'build_time=age;N=i+1+std::lround(r[1]/dt);building=false;',
                 'build_time=age;if(!paced)N=i+1+std::lround(r[1]/dt);building=false;')
    key='                const double envelope=r[2]*smooth((moving+.5*brake_time)/r[1]);'
    code=once(code,key,'''                // Spend the preallocated press time only when needed;
                // the maximum duration remains exactly the original N.
                const double envelope=r[2]*smooth(((paced?path_clock+dt:moving)+.5*brake_time)/r[1]);''')
    key='                   (jam>=.10 || reserve || one_pitch) && moving+brake_time<r[1])brake_start=moving;'
    code=once(code,key,'''                   (jam>=.10 || reserve || one_pitch || (paced && age+brake_time+dt>=action_time)) &&
                   (paced || moving+brake_time<r[1]))brake_start=moving;''')
    a=code.index('                const double u=std::clamp(virtual_time/r[1],0.,1.);')
    b=code.index('                a.goal[5]=start[5]-rad*r[2]*ramp;',a)
    code=code[:a]+'''                // Use only the latest bridge/wrist packet. The brake and
                // supervisor clocks still run at physical time.
                double fraction=1.;
                if(paced){
                    fraction=std::clamp((26.2-tripod::max3(reg.model.risk))/(26.2-21.4),0.,1.);
                    const double step_s=std::clamp(moving-last_clock,0.,dt);
                    last_clock=moving;
                    path_clock+=step_s*fraction*scale_time;
                    virtual_time=path_clock;
                    ramp=smooth(virtual_time/r[1]);
                    ramp=std::min(ramp,1.-last_unload[10]/r[2]);
                }
                const double u=std::clamp(virtual_time/r[1],0.,1.);
                const double requested_rate=r[2]*30.*u*u*(1.-u)*(1.-u)/r[1];
                double speed=requested_rate*scale_time*fraction;
                if(paced){
                    if(ramp>=1.-last_unload[10]/r[2])speed=0.;
                    if(delivered || i==N-1)clock_log<<j<<','<<step<<','<<age<<','<<path_clock<<','<<action_time
                        <<','<<fraction<<','<<brake_start<<','<<speed<<','<<ramp*r[2]<<','<<r[2]<<','<<r[1]<<','<<last_unload[10]<<'\\n';
                }
'''+code[b:]
    return code
def main(e,v):
    tag='TE_L09';base=e/'对槽同姿';root=base/'paced';m=root/'模型';origin=base/'carry/模型'
    s=read(origin.parent/'build.json');assert s['code']==sha(here/'握力同姿对照.py')
    assert all(sha(origin/k)==h for k,h in s['source'].items())
    assert read(v/'对槽/恢复核对.json')['same']
    assert read(v/'对槽/传力比较.json')['carry']['retained_since_turn_mm']>0
    assert not root.exists()and shutil.disk_usage(e).free>313*2**30
    shutil.copytree(origin,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
    key='finish/continuous.cpp';f=m/key;f.write_text(change(f.read_text()))
    s.update(clock=sha(Path(__file__)),prior_clock=sha(origin.parent/'build.json'))
    s['source'][key]=s['changes'][key]=sha(f)
    (root/'build.json').write_text(json.dumps(s,ensure_ascii=False,indent=1)+'\n')
    src=base/'来源'/tag
    record=dict(trial=tag,station=223,scored=False,code=sha(Path(__file__)),parent_build=s['prior_clock'],
         created=datetime.datetime.now(datetime.timezone.utc).isoformat(),current=sha(root/'build.json'),restored=sha(v/'对槽/恢复核对.json'),
         anchor=sha(src/'finish/trajectory.csv.at_223'),body_contact_sha=sha(m/'finish/plant.hpp'),guard=sha(m/'control/load_guard.hpp'),
         comparison='same 17.5 deg sweep with 5.5 deg retained. Advance through opening, peak force, alarms, fixture, elapsed time',
         only=key)
    with (v/'对槽/时钟登记.json').open('x')as file:json.dump(record,file,indent=1);file.write('\n')
    os.chdir(m)
    run(m,src,root/tag,223)
    fn=ctypes.CDLL(None).fflush;fn.argtypes=[ctypes.c_void_p];fn.restype=ctypes.c_int
    if fn(None):raise OSError('native flush')
    print(table(root/tag/'trace.csv.regrasp'))
if __name__=='__main__':assert __debug__;main(*[Path(k).resolve()for k in sys.argv[1:3]])
