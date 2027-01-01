"""Retrospective check of the changed condition on delivered packets.
Only notices where two codes might choose different actions. Never
transfers a success, initializes a simulation, or predicts a final grade."""
from 进度 import *
from 封存 import sample
from 受载换相 import return_control
def inspect(v,t):
    def drv(v):return (cmodel(v)/'finish/continuous.cpp').read_text()
    assert return_control(drv('P69'),'support_effort')==drv('P70')
    assert v in ('P67','P68','P69','P70')
    current=drv(v);assert 'const int phase=mode==6 ? 0 : j-release.station;' in current
    p,g,o=paths(v,t)
    pre=read(o/'实际装载.json');ctrl=read(o/'登记.json')
    assert pre['fresh'] and ctrl['from_tray'] and sha(p/'manifest.json')==pre['manifest']
    reg=read(p/'manifest.json');key='finish/trajectory.csv.allocation'
    samples=sample(v,t,'主试/'+key,24)
    assert len(samples)>0 and hashlib.sha256(samples).hexdigest()==reg[key]
    assert (np.diff(samples[:,0])==32).all()
    def load(x):return lines(p/('finish/trajectory.csv.'+x))
    mark=load('datum');assessment=load('qualification');indices=[int(r['index'])for r in load('forces')if int(r['act'])==6]
    # The previous block is sampled *before* clamp.begin overwrites the
    # flag; the high buffer counts all deliveries in the preceding mode 6.
    grp=[];previous=None;last=None
    for j in indices:
        a,b=np.searchsorted(samples[:,1],[j,j+1]);assert a>0 and a<b and np.all(samples[a:b,2]==6.)
        on=bool(samples[a,21]);assert (samples[a:b,21]==on).all()
        prior=bool(samples[a-1,21])
        if previous is not None:assert prior==previous['supported']
        r=next((r for r in reversed(mark) if int(r['index'])<j and int(r['success'])),None)
        if r:last=r
        repeated=prior and previous is not None and previous['observations']>=24
        y=float(last['advance']) if last else None
        raw=float(last['reference'])-float(last['observed']) if last else None
        flat=last is not None and float(last['operating'])in (26.6,27.8) and int(float(last['near']))==1
        entry=bool(repeated and flat and on)
        # Actual P70 response also requires grip and current bridge evidence.
        # Report a superset of times at which different control was possible.
        transfer=bool(entry and y<14.605-7.85)
        force=bool(entry and raw<14.605-7.85)
        previous=dict(index=j,observations=int(b-a),prior=prior,supported=on,
            upper_band=flat,advance_mm=y,raw_mm=raw,returning=bool(repeated),
            may_change_lateral_or_relief=transfer,may_change_preload=force)
        grp.append(previous)
    events=[k['index'] for k in grp if k['may_change_lateral_or_relief']or k['may_change_preload']]
    doc=dict(scope='recorded decision inputs only',v=v,t=t,scored=False,registration=sha(o/'登记.json'),ledger=reg[key],
        reported=sha(o/'整程.json'),checker=sha(Path(__file__)),programs=[sha(cmodel(k)/'finish/continuous.cpp')for k in ['P69','P70']],
        possible=events,steps=grp)
    write(o/'回握条件核对.json',doc)
    print(v,t,events)
if __name__=='__main__':
    assert __debug__
    for item in sys.argv[1:]:inspect(*item.split('/'))
