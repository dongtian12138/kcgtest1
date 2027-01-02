"""Switch the wrist frame once in the next unloaded rewind, for a local
counterfactual. Full-length controllers cannot use this sleeve or any saved
state. Until this rewind, every physical and sensed signal should match."""
from 轴系短段 import *
from 试段 import tool as directly_bounded
from 封存 import sample
from 起点与独立整程 import diff
from 法兰间距 import distance,load
import mujoco as mj
import ctypes
def overlay(v,mode):
    assert mode=='reframe_open'
    code=(cmodel(v)/'finish/continuous.cpp').read_text()
    a='    ClearanceTurn channel(steering);'
    code=once(code,a,a+'''
    // Open-hand counterfactual only, not a live trajectory option.
    const auto entry_axis=channel.incline;
    int change_during=-1;''')
    a='        const double palm0=d->ctrl[7];'
    code=once(code,a,'''        if(change_during<0 && mode==3 && engaged && r[7]!=0. && r[4]==0. &&
           !reg.active && !bridge.bad && flexion::top(bridge.smooth)<bridge.band() &&
           flexion::low(bridge.smooth)>-bridge.band())change_during=j;
'''+a)
    a='                auto target=channel.command(a.goal,blend);'
    return once(code,a,'''                if(change_during>=0){
                    const double u=j==change_during?smooth(age/r[1]):1.;
                    for(int k=3;k<5;++k)channel.incline[k]=entry_axis[k]+u*(steering[k+7]-entry_axis[k]);
                }
'''+a)

def helper(v):
    src=inspect.getsource(directly_bounded)
    scope=dict(directly_bounded.__globals__,control=overlay)
    exec(compile(src,'<late diagnostic build>','exec'),scope)
    return scope['tool'](v,'reframe_open')

def loc(t,j,last):
    tag=Path('交接后段')/f'{t}_{j}_{last}'
    return D/'P77'/tag,(O/'P77'/tag).with_suffix('.json')

def launch(t,j,last):
    v='P77';old='P76';q,g,o=paths(old,t);m=cmodel(v)
    assert (o/'整程.json').exists() and not read(o/'整程.json')['alarms']
    assert 0<last-j<=35 and j>0
    root,report=loc(t,j,last)
    assert not report.exists()and not root.exists()
    ref=read(q/'finish/request.json')
    assert ref['actions'][j][0]==6 and (q/f'finish/trajectory.csv.at_{j}').stat().st_size>8192
    first=q/'finish'
    past=lines(first/'trajectory.csv.policy')
    prior=sum(r['record']=='turn'and float(r['command_deg'])<0 for r in past if int(r['index'])<j)
    start=sum(int(x['steps'])for x in lines(first/'trajectory.csv.forces')if 0<=int(x['index'])<j)
    sys.path[:0]=[str(m/'finish'),str(m)]
    new,method=steering(m,q,'axes')
    correction=np.r_[np.pad(method['original'],(0,10-len(new))),new[6:8]]
    assert correction.shape==(12,)
    lib=helper(v)
    assert read(lib.parent/'build.json')['program']==hashlib.sha256(overlay(v,'reframe_open').encode()).hexdigest()
    ram=Path('/dev/shm')
    safety(D,304.5)
    assert shutil.disk_usage(ram).free>4*2**30
    assert int(next(x for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')).split()[1])>12*2**20
    keys=['input.json','start/live.mjb','start/arm.mjb','start/carry.npz','start/packets.npz','pickup/prefix.json',
          'finish/cable_image.npz','finish/request.json','harness.json','wire_contact.json','pickup/depth.npz',f'finish/trajectory.csv.at_{j}']
    if (q/'orbit.json').exists():keys.append('orbit.json')
    inputs={k:sha(q/k)for k in keys}
    manifest=read(q/'manifest.json');assert all(manifest[k]==h for k,h in inputs.items()if k in manifest)
    record=dict(program=spec(v)['root'],prototype=read(lib.parent/'build.json'),base=old,pre_steps=start,reverse=prior,
        inputs=inputs,policy=method,source=sha(Path(__file__)),parent=sha(o/'登记.json'),controller=sha(m/'finish/continuous.cpp'),
        trial=t,v=v,start=j,last=last,scored=False,from_tray=False,time=now())
    root.mkdir(parents=True);write(root/'登记.json',record)
    data=Path(tempfile.mkdtemp(prefix='axis-j599-',dir=ram))
    write(root/'暂存.json',dict(dir=str(data)))
    external=inspect.getsource(call)
    external=once(external,"    local=dict(__file__=str(src),__name__='pilot',m_path=m)",
      """    obs=once(obs,"steering=np.ascontiguousarray(req['corridor']['parameters'],dtype=np.float64)",
             'steering=np.ascontiguousarray(delivered,dtype=np.float64)')
    local=dict(__file__=str(src),__name__='pilot',m_path=m,delivered=delivered)""")
    scope=dict(call.__globals__,delivered=correction)
    exec(compile(external,'<late regrasp test>','exec'),scope)
    os.environ.update(J35_LAST_SLICE=str(last),J35_SLICE=str(prior))
    print(v,t,j,last,'new orientation deg',np.degrees(new[6:8]),flush=True)
    scope['call'](m,q,data,j,lib)
    assert all(sha(q/k)==h for k,h in inputs.items())
    print(read(data/'run.json')['decision'],flush=True)

if __name__=='__main__':
    assert __debug__;op=sys.argv[1]
    if op=='build':print(helper('P77'))
    elif op=='launch':launch(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
