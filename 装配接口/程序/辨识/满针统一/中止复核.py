"""Non-gradable geometric solver stops. Do not synthesise a normal
result or change the run. Preserve independent streams and the error."""
from 进度 import *
from 展开核查 import checkrun
from 双环境回读 import inspect
from 受力全窗 import worst

def failure(v,t,j):
    p,g,o=paths(v,t);d=p/'finish'
    assert not(p/'result.json').exists()and not(p/'manifest.json').exists()
    s=checkrun(v,t)
    log=p.with_suffix('.log')
    message=log.read_text().strip().splitlines()[-1]
    assert message.startswith('RuntimeError: ')
    rows=lines(d/'trajectory.csv.forces')
    n=sum(int(y['steps'])for y in rows if int(y['index'])>=0)
    assert int(rows[-1]['index'])+1==j
    probe=D/v/'试段/exact'/f'{t}_{j}_{j}';b=probe/'记录'
    original=read(probe/'登记.json')
    assert original['pre_steps']==n and not original['scored'] and original['program']['program']==read(o/'登记.json')['controller']
    assert original['inputs'][f'finish/trajectory.csv.at_{j}']==sha(d/f'trajectory.csv.at_{j}')
    check=read(b/'run.json')
    assert not check['warnings'] and check['code']<0 and message=='RuntimeError: '+check['decision']
    matches={}
    for k,file,w,divide in [('2.f64',g/'2.f64',22,1),('thread.f64',d/'m2_steps.f64',18,1),
         ('trace.csv.guard',d/'trajectory.csv.guard',78,32),('trace.csv.sensing',d/'trajectory.csv.sensing',14,32),
         ('trace.csv.poses',d/'trajectory.csv.poses',31,1),('trace.csv.mesh',d/'trajectory.csv.mesh',4,1)]:
        y=raw(file,w)[n//divide:];z=raw(b/k,w)
        assert len(y)>0 and np.array_equal(y.view('u8'),z.view('u8'))
        matches[k]=dict(rows=len(y),main=sha(file),repeat=sha(b/k))
    assert (p/'digits.f32.fixture').stat().st_size==0
    sensors=[raw(g/(str(k)+'.f64'),22)for k in range(3)]
    assert all(not v[:,[9,15,21]].any()for v in sensors)
    levels=[]
    for who,x in enumerate((19,13,7)):
        a=np.concatenate([np.repeat(q[:,x],s)for q,s in zip(sensors,(4,4,1))])
        levels.append(dict(id='F'+str(who+1),levels=[float(worst(a,h)[0])for h in [0,1,10,100]],
            at=float((a.argmax()+1)/7680.),above30_ms=float((a>30.).sum()/7.68)))
    h=raw(d/'m2_steps.f64',18);last=raw(d/'trajectory.csv.poses',31)[-1]
    from scipy.spatial.transform import Rotation
    base=np.array(read(p/'pickup/parameters.json')['socket'])[:3,:3]
    Z=base.T@Rotation.from_quat(np.roll(last[25:29],-1)).as_matrix()[:,2]
    theta=np.arctan2(np.linalg.norm(Z[:2]),Z[2])
    met=read(o/'登记.json')
    doc=dict(complete=False,native_score=None,trial=t,version=v,assessment='solver_abort',message=message,trajectory=sha(log),
        program=s['program'],controller=met['controller'],config=s['config'],table=s['table'],registered=sha(o/'登记.json'),
        scene=met['scene'],from_tray=s['fresh'],reader=sha(Path(__file__)),full_before_step=n,first_unfinished=j,matched=matches,
        reference=sha(probe/'登记.json'),station=sha(d/f'trajectory.csv.at_{j}'),partial_peak=levels,load_count=len(h),
        first_controller_vote=any(int(q['release'])for q in lines(d/'trajectory.csv.regrasp')),alerts=lines(d/'trajectory.csv.events'),
        partial_end=dict(depth_mm=h[-1,16],time=last[0],thread_N=h[-1,9],tilt_deg=np.degrees(theta),min_gap_mm=h[-1,17],stop_N=h[-1,10],
              loaded_pairs=int(h[-1,13]),net_relative_deg=math.degrees(last[30]-raw(d/'trajectory.csv.poses',31)[n-1,30])),
        environment=inspect(v,t,False),fixture=0,wire_count=(p/'cable_hand.f64').stat().st_size//320)
    assert all(math.isfinite(q)for q in doc['partial_end'].values())
    write(o/'求解中止.json',doc)
    print(t,doc['assessment'],message,doc['partial_end'])
if __name__=='__main__':assert __debug__;failure(*sys.argv[1:3],int(sys.argv[3]))
