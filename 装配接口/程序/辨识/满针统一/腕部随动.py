"""Observe the first supported forward drive. This scan does not run the
controller, reconstruct eligibility or estimate true axial screw progress.
It is a diagnostic of the signals at 240 Hz. Use the registration as-is."""
from 进度 import *
from 封存 import sample
import csv,math
def first(v,t):
    base,_,out=paths(v,t)
    assert read(out/'整程.json')['trial']==t
    pre=base/'finish/trajectory.csv'
    g=sample(v,t,'主试/finish/trajectory.csv.guard',78)
    marks={int(q['index'])+3:q for q in lines(Path(str(pre)+'.datum'))}
    turn=next(q for q in lines(Path(str(pre)+'.engagement')) if int(q['near']) and int(q['index'])in marks and float(marks[int(q['index'])]['operating'])>26.6)
    j=int(turn['index']);m=marks[j]
    assert int(m['success']) and int(m['n'])>=60
    b=np.flatnonzero(g[:,1]==j);x=g[b]
    assert np.all(np.diff(b)==1)and len(x)
    span=float(m['spread_mm']);limit=max(.20,span)
    def error(a):
        angle=np.maximum(0.,a[30]-x[:,30])
        return a[27]-x[:,27]-7.62/(2.*np.pi)*angle
    before=error(g[b[0]-1]);now=error(x[0]);hit=np.flatnonzero(now>limit)
    return dict(version=v,case=t,turn=j,frames=len(b),dispersion_mm=span,tolerance_mm=limit,
       start_Z_mm=float(x[0,27]),end_Z_mm=float(x[-1,27]),wrist_deg=math.degrees(x[0,30]-x[-1,30]),
       max_extra_mm=float(now.max()),max_from_last_packet_mm=float(before.max()),
       n_above=int(len(hit)),onset_seconds=float(x[hit[0],3])if len(hit)else None,
       packet_sha=hashlib.sha256(x).hexdigest(),report=sha(out/'整程.json'))
def run(key,*names):
    rows=[first(*n.split('/')) for n in names]
    p=O/key/'初握轴移.json'
    write(p,dict(method=sha(Path(__file__)),scored=False,observations=rows))
    with p.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    for r in rows:print(r['version'],r['case'],r['turn'],*np.round([r['dispersion_mm'],r['max_extra_mm'],r['max_from_last_packet_mm'],r['onset_seconds']or 0],4))
if __name__=='__main__':assert __debug__;run(*sys.argv[1:])
