"""Compare ordered action windows from unrelated live starts using only
complete records. A cumulative force comparison cannot supply a grade."""
from 进度 import *
from 封存 import reference_rows
from 手册量程 import source

def measure(v,t,limit):
    p,g,o=paths(v,t);r=read(o/'登记.json')
    cfg=spec(v);a=read(p/'input.json')
    assert r['program']==cfg['root'] and r['from_tray']
    assert a['scene']==r['scene'] and not any(a[k]for k in ('from_grasp','branch','reuse','parent'))
    rows=[k for k in lines(p/'finish/trajectory.csv.forces')if 0<=int(k['index'])<=limit]
    assert int(rows[-1]['index'])==limit and int(rows[-1]['act'])==6
    steps=sum(int(row['steps'])for row in rows)
    x=reference_rows(v,t,g/'2.f64',22,0,steps)
    assert len(x)==steps and np.max(np.abs(np.diff(x[:,0])-1/7680))<1.e-8
    force=x[:,[19,13,7]]
    acc=np.cumsum(np.vstack((np.zeros((1,3)),force)),axis=0)
    end=rows[-1]
    assert abs(x[-1,0]-float(end['t1']))<1.e-6
    alarm=[a for a in lines(p/'finish/trajectory.csv.events')if int(a['step'])<=steps and int(a['event'])>0]
    manual=source();q=read(p/'finish/request.json')
    assert canonical(q['actions'])==canonical(read(paths('P69',t)[0]/'finish/request.json')['actions'])
    return dict(version=v,trial=t,registration=sha(o/'登记.json'),program=cfg['root'],controller=r['controller'],
        common=canonical([r[k]for k in ['case','scene','task','motion','recipe','harness','contact','assessment']]),
        steps=steps,through=limit,peak_N=force.max(0).tolist(),time_s=float(end['t1']),alerts=alarm,
        over15_s=((force>15).sum(0)/7680.).tolist(),over30_ms=((force>30).sum(0)/7.68).tolist(),
        mean100_N=((acc[768:]-acc[:-768])/768.).max(0).tolist(),depth_mm=float(end['depth1']),
        spin_deg=math.degrees(float(end['spin1'])-float(rows[0]['spin0'])),
        window=hashlib.sha256(x).hexdigest(),origin=sha(p/'input.json'),motion_digest=canonical(rows))
def verify(a,b,t,limit):
    rows=[measure(v,t,limit)for v in (a,b)]
    assert rows[0]['common']==rows[1]['common']
    key=f'{a}_{b}_{t}_to{limit}'
    write(O/b/(key+'.json'),dict(scored=False,scope='handoff-through-drive',reader=sha(Path(__file__)),
          specification=source(),measured=rows))
    for r in rows:print(r['version'],r['through'],r['steps'],np.round(r['over15_s'],2),round(r['depth_mm'],5))
if __name__=='__main__':assert __debug__;verify(*sys.argv[1:4],int(sys.argv[4]))
