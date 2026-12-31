"""Single post-hoc diagnosis on the first additional boundary sample.
Do not change V10 or its score. Test whether a measured forward stroke
makes a previously queued reverse unnecessary. Stop after three turns.
The decoder has no access to actual insertion, thread or shell forces."""
from pathlib import Path
import sys,os,shutil,datetime,ctypes
from 封版 import read,write,sha
from 比对实参 import report
from 续到撤手 import once,run,table
def change(s):
    key='    bool reverse_next=false,reverse_done=false,loaded_drag=false;'
    s=once(s,key,key+'''
    bool recent_forward=false;
    std::ofstream order_log(std::string(log)+".order");
    order_log<<"action,was_requested,recent_forward,drag,old_stalls,selected"<<std::endl;''')
    marker='            if(repeat_backoff && !reg.active && !bridge.bad)reverse_next=true;'
    s=once(s,marker,'''            // Use the most recently completed encoded stroke, at the
            // same 0.35 mm scale as the existing low-load scan. This
            // postpones a recovery only. It cannot confirm seating.
            const bool requested=reverse_next;
            if(recent_forward && !loaded_drag)reverse_next=false;
            order_log<<j<<","<<requested<<","<<recent_forward<<","<<loaded_drag
                     <<","<<mark.stalled<<","<<reverse_next<<std::endl;
'''+marker)
    anchor='            m[16]=rotation;m[17]=sweep;m[18]=advance;m[19]=held_start-sensor.q[2];'
    s=once(s,anchor,anchor+'''
            recent_forward=rotation>0. && m[0]==0. && m[19]>=.35 &&
                           !reg.active && !bridge.bad;''')
    marker='    for(int j=at;j<count;j++){'
    return once(s,marker,marker+'''
        if(at && j==at+36)return; // diagnostic budget through third opening''')
def prepare(U,v,tag):
    root=U/v/'新策略/联试整程';t=root/'整程'/tag;old=root/'A/模型';work=U/'独立诊断'/v/tag/'顺序';m=work/'模型';src=work/'原状态'/tag
    sequence=[i for i in table(t/'finish/trajectory.csv.policy')if i['record']=='turn']
    rev=next(i for i,x in enumerate(sequence) if float(x['command_deg'])<0)
    prior=sequence[rev-1];at=int(prior['index'])
    assert rev>0 and int(sequence[rev]['index'])==at+15 and float(prior['axial_mm'])>=.35
    lock=table(t/'finish/trajectory.csv.lock')
    assert next(q for q in lock if int(q['index'])==at)['exit']=='0'
    assert not any(int(x['index'])<=at and int(x['event'])>0 for x in table(t/'finish/trajectory.csv.events'))
    assert not work.exists() and shutil.disk_usage(U).free>308*2**30
    link=f'finish/trajectory.csv.at_{at}';source={}
    for k in ['start/live.mjb','start/arm.mjb','start/carry.npz','pickup/prefix.json','pickup/depth.npz','harness.json','wire_contact.json','finish/request.json',link]:
        y=src/k;y.parent.mkdir(exist_ok=True,parents=True);source[k]=sha(t/k);y.symlink_to(t/k)
    write(src/'manifest.json',source)
    shutil.copytree(old,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.log','*.pyc'))
    (m/'bin').mkdir()
    for x in (old/'bin').glob('*.bvh'):(m/'bin'/x.name).symlink_to(x)
    spec=read(old.parent/'build.json');assert all(sha(m/k)==h for k,h in spec['source'].items())
    k='finish/continuous.cpp';(m/k).write_text(change((m/k).read_text()));spec['source'][k]=spec['changes'][k]=sha(m/k)
    write(m.parent/'build.json',spec)
    record=dict(version=v,case=tag,station=at,source=sha(Path(__file__)),input=sha(t/'input.json'),
       preset=sha(old.parent/'build.json'),candidate=sha(m.parent/'build.json'),episode=sha(src/'manifest.json'),
       state=source[link],request=source['finish/request.json'],prior=prior,registered=datetime.datetime.now(datetime.timezone.utc).isoformat(),
       question='Does the earlier low-torque advancing stroke justify deferring the already queued recovery? Downstream thrust follows the existing law.',
       criteria='Reproduce the archived trajectory up to selection, then compare entry gain, constraint forces, release under no hand contact and any alarm. Same positive travel and equal points in the sequence reported separately.',
       data_used='post-hoc diagnosis of the added sample',counts_toward_success=False)
    path=report/v/'独立起步'/(tag+'_时序登记.json')
    write(path,record)
    print('registered',at,sha(path),flush=True)
    os.chdir(m);run(m,src,work/'记录',at)
    flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('flush')
    print(table(work/'记录/trace.csv.order'))
if __name__=='__main__':assert __debug__;prepare(Path(sys.argv[1]).resolve(),*sys.argv[2:4])
