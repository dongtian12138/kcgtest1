"""Check the same grip before the first anti-binding command, including
partially terminated logs. All plant fields are read after the run.
A failed trial is never reported as an ordinarily completed stroke.
"""
from 进度 import *
from 试段 import points,control
from 接触扇区 import get
from scipy.spatial.transform import Rotation

def compare(v,t,mode,until):
    p,g,o=paths(v,t)
    original=read(o/'求解中止.json')
    assert original['first_unfinished']==13 and not original['complete']
    idx,= [y for y in read(O/v/'初握十组.json')['records'] if y['trial']==t]
    aroot,d,doc=points(v,t,13,int(until),mode)
    reg=read(aroot/'登记.json');r=read(d/'receipt.json');result=read(d/'run.json')
    assert not reg['scored']and not r['scored']and not result['warnings']
    assert r['registration']==sha(aroot/'登记.json') and r['source']==original['station']
    assert reg['pre_steps']==original['full_before_step'] and reg['program']['program']==hashlib.sha256(control(v,mode).encode()).hexdigest()
    n=idx['step']-reg['pre_steps']
    assert n%32==0
    files={'2.f64':(g/'2.f64',22),'thread.f64':(p/'finish/m2_steps.f64',18)}
    for k,w in [('poses',31),('mesh',4),('guard',78),('sensing',14)]:
        files['trace.csv.'+k]=p/('finish/trajectory.csv.'+k),w
    data={};check={}
    for k,(file,w) in files.items():
        factor=32 if k.endswith(('sensing','guard')) else 1
        h=raw(file,w)[reg['pre_steps']//factor:]
        a=get(v,d/k,w)
        assert original['matched'][k]['main']==sha(file)
        assert len(a)>=len(h)
        change=np.where((h.view('u8')!=a[:len(h)].view('u8')).any(1))[0]
        first=int(change[0])if len(change)else len(h)
        # The guard packet contains the newly issued digit command itself.
        assert first >= n//factor-(1 if k.endswith('guard') else 0)
        data[k]=a
        check[k]=dict(sha=hashlib.sha256(a).hexdigest(),prefix=first,steps=len(a),factor=factor)
    b=data['2.f64'];q=data['thread.f64'];u=data['trace.csv.poses'];y=data['trace.csv.guard']
    assert len(q)==len(b)==len(u) and not np.any(np.isnan(q))
    base=np.array(read(p/'pickup/parameters.json')['socket'])[:3,:3]
    def point(i,start,code,end):
        h=i-1;v=base.T@Rotation.from_quat(np.roll(u[h,25:29],-1)).as_matrix()[:,2]
        return dict(j=code,complete=end,steps=int(i-start),depth_mm=q[h,16],angle_deg=np.degrees(u[h,30]-u[0,30]),
                     thread_N=q[h,9],thread_peak_N=q[start:i,9].max(),gap_min_mm=q[start:i,17].min(),
                     pin_pairs=int(q[h,13]),stop_N=q[h,10],tilt_deg=np.degrees(np.arctan2(np.linalg.norm(v[:2]),v[2])),
                     peaks_N=b[start:i,[19,13,7]].max(axis=0).tolist())
    rows=[];i=0
    for phase in lines(d/'trace.csv.forces'):
        j=int(phase['index'])
        if j<0:continue
        start=i;i+=int(phase['steps']);rows.append(point(i,start,j,True))
    if i<len(q):
        assert result['code']<0 and not doc.is_file()
        rows.append(point(len(q),i,int(y[-1,1]),False))
    else:assert doc.is_file() and not read(doc)['score']
    ledger=dict(scored=False,mode=mode,reference=sha(o/'求解中止.json'),observer=sha(O/v/'初握十组.json'),
        command=idx['step'],source=sha(Path(__file__)),registration=sha(aroot/'登记.json'),receipt=sha(d/'receipt.json'),
        reason=result['decision'],stages=rows,unfinished=len(q)-i,prefix=check,complete=i==len(q),
        main=sha(doc)if doc.exists()else None,
        fixture_N=float(b[:,[9,15,21]].max()),alarms=int(np.count_nonzero(y[:,71]>0)))
    write(O/v/'初握核对'/(aroot.parent.name+'-'+aroot.name+'.json'),ledger)
    print(mode,until,result['decision'],[(r['j'],round(r['thread_N'],2),round(r['tilt_deg'],2),round(r['angle_deg'],2))for r in rows if r['j'] in (13,15,18,28,43)])
if __name__=='__main__':assert __debug__;compare(*sys.argv[1:])
