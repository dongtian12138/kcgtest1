"""Read complete rows only. No values are available to the controller."""
from 公用 import *
import numpy as np
def lines(f):
    if not f.exists():return []
    with f.open()as fd:return [x for x in csv.DictReader(fd) if None not in x.values()]
def raw(f,w,item=8):
    if not f.exists()or not f.stat().st_size//w//item:return np.zeros((0,w))
    return np.memmap(f,dtype='<f'+str(item),mode='r',shape=(f.stat().st_size//w//item,w))
def status(x,g=None,outline=False):
    k=x/'finish'if g else x
    meter=g or x
    c=k/('trajectory.csv'if g else 'trace.csv')
    label=lambda a:lines(c.with_suffix('.csv.'+a))
    events=label('events');rows=label('forces');qual=label('qualification');lock=label('lock')
    p=raw(k/('m2_steps.f64'if g else 'thread.f64'),18)
    q=raw(meter/'2.f64',22)
    n=min(len(p),len(q))
    hist=x.with_suffix('.ndjson')
    wall=0.
    if hist.exists():
        h=hist.read_text().strip().splitlines()
        if h:wall=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(json.loads(h[0])[0])).total_seconds()
    if not n:
        entry=x/'start/entry.csv';v=x/'result.json'
        if entry.exists():
            with entry.open('rb')as f:
                f.seek(max(0,entry.stat().st_size-6000))
                rec=f.read().decode(errors='ignore').splitlines()
                if len(rec)>=2:print(x.name,'seek',rec[-2][:36]);return
        if v.exists():print(x.name,read(v)['outcome']);return
        print(x.name,'running pickup');return
    d0=rows[-1] if rows else {}
    act=int(d0.get('index',-1))
    a=qual[-1]if qual else {}
    prefix=round(n/7680,1);last=p[n-1]
    print(x.name if g else x.parent.name,round(wall/60,1)if wall else '', 'fin_s',prefix,'op',act,'depth',round(last[16],5),'Nseat',round(last[10],2),
          'pairs',d0.get('min_pins','?'),'max1s',round(max(q[max(0,n-7680):n,7:20:6].max(0)),2),'alarms',sum(int(r['event'])>0 for r in events),'ready',sum(int(r['release'])for r in label('regrasp')),
          'M',round(max(float(a.get(k,0))for k in ('approach_peak_Nm','pulse_peak_Nm')),3))
    if outline and rows:
        start=0;seq=[]
        for r in rows:
            j=int(r['index']);n0=int(r['steps']);end=start+n0
            if int(r['act']) in [6,5] and n0:
                forces=q[start:end]
                if len(forces):
                    m=forces[:,8:21:6].sum(1)*.001
                    if len(m)>768:
                        top=np.cumsum(np.r_[0,m]);moment=(top[768:]-top[:-768]).max()/768
                    else:moment=float(m.mean())
                    seq.append([j,int(r['act']),round(float(r['depth1']),5),
                       round(float(r['depth1'])-float(r['depth0']),5),
                       round(math.degrees(float(r['spin1'])-float(r['spin0'])),3),r['min_pins'],round(float(r['max_stop']),1),
                       round(forces[:,7:20:6].max(),2),round(moment,3)])
            if j>=0:start=end
        for rec in seq[-6:]:print(*rec)
def main(v):
    root=D/v
    for p in sorted((root/'整程').glob('C_L??')):status(p,p.with_name(p.name+'-meter'),'-a'in sys.argv)
    for p in sorted((root/'延长').glob('C_L??/2.f64')):print('hold',p.parent.name,round(p.stat().st_size/176/7680,2))
if __name__=='__main__':
    for a in sys.argv[1:]:
        if not a.startswith('-'):main(a)
