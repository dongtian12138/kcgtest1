"""Audit the time at which the encoder first detects a descent during
upper-band release. Exposure and sign are computed before using any
contact records. The first zero load sample is a diagnostic only."""
from 进度 import *
from 封存 import sample
from 接触扇区 import get
def readback(x,j):
    prior=x[x[:,1]==j-1];current=x[x[:,1]==j]
    assert len(prior)>0 and len(current)>0 and np.all(current[:,2]==2)
    z0=current[0,27];sag=z0-current[:,27]
    def first(a):
        match=np.flatnonzero(sag>=a-1.e-8)
        return float(current[match[0],3])if len(match)else None
    return dict(open=j,challenge=bool(np.max(prior[:,6])>0),start=float(z0),
          min_z=float(current[:,27].min()),max_drop_mm=float(sag.max()),first_bin=first(.1),second_bin=first(.2),
          drop_450ms=float(sag[current[:,3]<=.45].max()),drop_580ms=float(sag[current[:,3]<=.58].max()),
          max_risk_N=float(np.max(current[:,58:61])),events=int((current[:,71]>0).sum()))
def all_main(v,t):
    p,g,o=paths(v,t);file=p/'finish/trajectory.csv.datum'
    rows=[a for a in lines(file)if float(a['operating'])>26.6 and int(a['reject'])==0]
    b=sample(v,t,'主试/finish/trajectory.csv.guard',78)
    assert hashlib.sha256(b).hexdigest()==read(p/'manifest.json')['finish/trajectory.csv.guard']
    cases=[readback(b,int(a['index'])+6) for a in rows if int(a['index'])+6<=b[-1,1]]
    return dict(v=v,t=t,primary=sha(o/'整程.json'),read=sha(file),rows=cases)
def local(v,t,s,j):
    record=D/v/s/'记录'
    doc=read(O/v/(s+'.json'));assert not doc.get('score',doc.get('scored',True))
    e=read(record.parent/'登记.json');assert not e['scored']
    marks=lines(record/'trace.csv.forces');active=next(a for a in marks if int(a['index'])==j)
    low=sum(int(y['steps'])for y in marks if 0<=int(y['index'])<j)
    y=get(v,record/'2.f64',22);x=get(v,record/'trace.csv.guard',78)
    p=readback(x,j)
    assert len(y)==sum(int(y['steps'])for y in marks if int(y['index'])>=0)
    f=y[low:low+int(active['steps'])]
    weights=f[:,[16,10,4]]
    stamps=np.flatnonzero((weights>0).any(1))
    event=lines(record/'trace.csv.events')
    tripped=sum(int(r['event'])>0 for r in event)
    rel=O/v/'分段余量'/('-'.join(s.split('/'))+'.json')
    metric=read(rel);assert metric['evidence']==sha(record.parent/'登记.json') and metric['trace']==sha(O/v/(s+'.json'))
    return dict(source=s,log=sha(O/v/(s+'.json')),budget_lower_mm=metric['lower_mm'],upper_mm=metric['minimum_sample_mm'],
           open=p,last_loaded_s=(int(stamps[-1])+1)/7680 if len(stamps)else None,
           stroke_peak_N=f[:,[19,13,7]].max(0).tolist(),alarms=tripped,
           fixture=int(np.sum(np.any(y[:,[21,15,9]]>0,axis=1))),physical_end_mm=float(marks[-1]['depth1']))
def main():
    profiles=[('P69',1),('P69',5),('P69',9),('P69',13),('P69',17),('P62',3),('P70',19)]
    rows=[all_main(v,f'C_L{i:02d}') for v,i in profiles]
    x=dict(offline=True,study=rows,script=sha(Path(__file__)))
    write(O/'P70/张指观测.json',x)
    for r in rows:print(r['v'],r['t'],[(b['open'],round(b['max_drop_mm'],2))for b in r['rows']if not b['challenge']])
if __name__=='__main__':
    assert __debug__;main()
