"""Record the first 128-group crossing separately from sustained support.
This is read-only. The validity of seating is always judged by the
original mechanical ledger and the complete final release window."""
from 进度 import *
def audit(v,t,phase):
    p,g,o=paths(v,t)
    f=p/'finish'
    groups=lines(f/'trajectory.csv.forces')
    chosen=[a for a in groups if 0<=int(a['index'])<=phase]
    assert chosen and int(chosen[-1]['index'])==phase
    count=sum(int(a['steps'])for a in chosen)
    a=raw(f/'m2_steps.f64',18)[:count]
    b=raw(g/'2.f64',22)[:count]
    assert count==len(a)==len(b)
    steps=np.cumsum([int(q['steps'])for q in chosen]);mask=a[:,13]
    assert np.equal(mask,np.rint(mask)).all() and mask.min()>=0 and mask.max()<=128
    def hit(i):
        row=chosen[np.searchsorted(steps,i,side='right')]
        return dict(action=int(row['index']),step=int(i),seconds=float(b[i,0]),groups=int(mask[i]),depth=float(a[i,16]),reaction=float(a[i,10]))
    def digest(x):
        return hashlib.sha256(memoryview(x).cast('B')).hexdigest()
    report=dict(version=v,case=t,hz=7680,last_action=phase,steps=count,peak_count=int(mask.max()),begin=hit(0),end=hit(count-1),
         highrate=digest(a),wrenches=digest(b),program=sha(Path(__file__)),purpose='coverage during approach, no electrical inference or eligibility')
    if (mask>0).any():report['first_pin']=hit(np.flatnonzero(mask>0)[0])
    if (mask==128).any():
        k=np.flatnonzero(mask==128)[0];bad=k+np.flatnonzero(mask[k:]<128)
        later=bad[-1]+1 if len(bad)else k
        gaps=[]
        for chunk in np.split(bad,np.where(np.diff(bad)!=1)[0]+1):
            if len(chunk):gaps.append(dict(start=hit(chunk[0]),last=hit(chunk[-1]),minimum=int(mask[chunk].min()),ms=len(chunk)/7.68))
        report.update(first_128=hit(k),below_after_first=len(bad),loss_ms=len(bad)/7.68,
          sustained=hit(later)if later<count else None,gaps=gaps,in_range=int((mask[k:]==128).sum()))
    write(o/('针组覆盖-'+str(phase)+'.json'),report)
    print(v,t,phase,report.get('first_128'),report.get('sustained'),report.get('loss_ms'))
if __name__=='__main__':assert __debug__;audit(*sys.argv[1:3],int(sys.argv[3]))
