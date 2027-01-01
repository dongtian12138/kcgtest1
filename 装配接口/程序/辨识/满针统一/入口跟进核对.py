"""Read-only investigation of initial thread support. Track body angle,
relative spin, ring slide and reactions separately. Do not substitute an
angle-times-lead estimate for any measured position or extend a failed log."""
from 进度 import *
from 接触扇区 import get
from scipy.spatial.transform import Rotation
from 临界复算 import sources
def extract(p,states,thread,rows):
    assert len(states)==len(thread)
    socket=np.array(read(p/'pickup/parameters.json')['socket'])[:3,:3]
    mark=0;out=[]
    for r in rows:
        j=int(r['index']);n=int(r['steps'])
        if j<0:continue
        a=states[mark:mark+n];b=thread[mark:mark+n]
        mark+=n
        if j<25:continue
        assert n==len(b)>0
        R=Rotation.from_quat(np.roll(a[-1,25:29],-1)).as_matrix()
        tilt=np.degrees(np.arccos(np.clip((socket.T@R)[2,2],-1.,1.)))
        out.append(dict(j=j,mode=int(r['act']),steps=n,body_mm=float(b[-1,16]),
           body_angle_deg=float(tilt),play_mm=float(a[-1,29]),spin_deg=float(np.degrees(a[-1,30])),
           work_teeth_max_N=float(b[:,9].max()),work_teeth_min_N=float(b[:,9].min()),
           overlap_max_mm=float(max(0.,-b[:,17].min())),pairs_max=int(b[:,13].max())))
    assert mark==len(states)
    return out
def origin(v,t):
    p,_,o=paths(v,t);d=p/'finish';stop=read(o/'求解中止.json');j=stop['first_unfinished']
    assert stop['native_score']is None and not stop['complete'] and stop['station']==sha(d/f'trajectory.csv.at_{j}')
    phases=lines(d/'trajectory.csv.forces')
    q=raw(d/'trajectory.csv.poses',31);h=raw(d/'m2_steps.f64',18)
    assert len(q)==stop['load_count']==sum(int(x['steps'])for x in phases)+stop['matched']['2.f64']['rows']
    phases+=[dict(index=j,steps=len(q)-stop['full_before_step'],act=6)]
    return extract(p,q,h,phases)
def one(v,t,mode,first,last):
    p,_,_=paths(v,t)
    folder=f'试段/{mode}/{t}_{first}_{last}';d=D/v/folder/'记录'
    f=O/v/(folder+'.json');z=read(f)
    assert not z['score']and not z['plan']['scored']and z['plan']['case']==t
    assert z['inputs']==sha(d.parent/'登记.json') and z['plan']['start']==first
    q=get(v,d/'trace.csv.poses',31);h=get(v,d/'thread.f64',18)
    assert hashlib.sha256(q).hexdigest()==z['streams']['trace.csv.poses']['sha']
    assert hashlib.sha256(h).hexdigest()==z['streams']['thread.f64']['sha']
    rows=lines(d/'trace.csv.forces')
    return dict(source=sha(f),program=z['plan']['program']['program'],config=canonical(z['plan']['inputs']),
          peak=z['peak'],fixture=z['fixture_steps'],alerts=z['alerts'],rows=extract(p,q,h,rows))
def scan(v,t,extended=False):
    winner='extend_entry'
    short=one(v,t,winner,28,33);turns=origin(v,t);p,g,o=paths(v,t)
    report=dict(original=sha(o/'求解中止.json'),reader=sha(Path(__file__)),scored=False,
       original_observed=turns,short=short,
       reaction_alternatives={k:one(v,t,k,58,58)for k in ['light_entry','level_entry']})
    if extended:
        longer=one(v,t,winner,28,63);assert longer['config']==short['config']and longer['program']==short['program']
        shared={}
        for key,width,hop in sources:
            a,b=[get(v,D/v/f'试段/{winner}/{t}_28_{j}/记录'/key,width)for j in (33,63)]
            assert len(a)<len(b)and np.array_equal(a.view('u8'),b[:len(a)].view('u8'))
            shared[key]=len(a)
        report.update(longer=longer,prefix=shared)
    for key in ('original_observed','short','longer'):
        if key in report:
            table=report[key]if key=='original_observed'else report[key]['rows']
            print(key,[(z['j'],round(z['body_mm'],3),round(z['body_angle_deg'],3))for z in table if z['j']in (28,33,43,48,58,63)])
    write(O/v/('入口换抓-'+t+'.json'),report)
if __name__=='__main__':assert __debug__;scan(sys.argv[1],sys.argv[2],'long'in sys.argv)
