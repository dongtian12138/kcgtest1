"""Keep a refusal from a partially executed checkpoint replay. There is
no completed last command or native verdict in this record."""
from 进度 import *
from 试段 import control
from 接触扇区 import get
from scipy.spatial.transform import Rotation
def inspect(v,t,parent,mode,start,end):
    src=D/v/'同抓'/parent/mode/f'{t}_{start}_{end}';r=src/'记录'
    p,g,o=paths(v,t);event=read(src/'登记.json');msg=read(r/'run.json')
    assert not event['scored']and msg['code']<0 and not msg['warnings']
    assert not (O/v/src.relative_to(D/v)).with_suffix('.json').exists()
    assert msg['decision']in ('no separation inside B4 geometric search domain',
          'unresolved physical witness','distributed patch outside local separation test')
    assert event['source_mode']==parent and event['candidate']==mode
    assert event['program']['program']==hashlib.sha256(control(v,mode).encode()).hexdigest()
    assert event['start']==int(start)and event['last']==int(end)
    note=read(r/'receipt.json');assert not note['scored']and note['registration']==sha(src/'登记.json')
    assert note['source']==sha(src/t/'finish'/('trajectory.csv.at_'+start))
    assert event['signals']['finish/trajectory.csv.at_'+start]==note['source']
    data={};streams={}
    for name,w in [('thread.f64',18),('2.f64',22),('trace.csv.guard',78),('trace.csv.poses',31),('trace.csv.sensing',14),('trace.csv.mesh',4)]:
        data[name]=get(v,r/name,w)
        streams[name]=dict(sha=hashlib.sha256(data[name]).hexdigest(),rows=len(data[name]))
    a=data['2.f64'];b=data['thread.f64'];q=data['trace.csv.poses'];z=data['trace.csv.guard']
    phases=lines(r/'trace.csv.forces')
    n=sum(int(j['steps'])for j in phases if int(j['index'])>=0)
    assert n<len(b)==len(a)==len(q) and len(z)>0
    S=np.array(read(p/'pickup/parameters.json')['socket'])[:3,:3]
    tilt=S.T@Rotation.from_quat(np.roll(q[-1,25:29],-1)).as_matrix()[:,2]
    case=dict(scored=False,registration=sha(src/'登记.json'),receipt=sha(r/'receipt.json'),source=sha(Path(__file__)),
        version=v,case=t,location=src.relative_to(D/v).as_posix(),complete=False,steps=len(q),raw=streams,
        unmatched_phase_rows=len(q)-n,last_observed_action=int(z[-1,1]),message=msg['decision'],
        depth_mm=b[-1,16],thread_N=b[-1,9],stop_N=b[-1,10],pins=int(b[-1,13]),gap_mm=b[-1,17],
        fingers_N=a[:,[19,13,7]].max(axis=0).tolist(),plate_max_N=float(a[:,[9,15,21]].max()),
        tilt_deg=np.degrees(np.arctan2(np.linalg.norm(tilt[:2]),tilt[2])),alarms=int((z[:,71]>0).sum()))
    write(O/v/'同抓中止'/(mode+'-'+src.name+'.json'),case)
    print(case['location'],case['message'],len(q),case['last_observed_action'],round(b[-1,16],4))
if __name__=='__main__':assert __debug__;inspect(*sys.argv[1:])
