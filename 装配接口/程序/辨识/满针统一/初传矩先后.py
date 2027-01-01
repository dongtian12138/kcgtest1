"""Contact redistribution relative to the onset of torque transfer.
Use a single established service reference on both time scales. No
post-processed torque, true depth or orbital flag enters control."""
from 进度 import *
from 封存 import reference_rows
def analyze(entry):
    v,t=entry['version'],entry['t'];p,g,o=paths(v,t);d=p/'finish'
    n=entry['analyzed']
    x=reference_rows(v,t,d/'trajectory.csv.guard',78,0,n)
    a=reference_rows(v,t,d/'trajectory.csv.allocation',24,0,n)
    assert len(x)==len(a)==n and hashlib.sha256(x.tobytes()).hexdigest()==entry['input']
    tests=[]
    for r in entry['probes']:
        j=r['j'];idx=np.flatnonzero(x[:,1]==j)
        reg,=[g for g in lines(d/'trajectory.csv.lock')if g['index']==str(j)]
        zero=float(reg['open_Nm']);sm=float(reg['sigma_Nm'])
        low=x[idx,36]*.001-zero
        raw=low+10.8*.001*(x[idx,36]-x[idx-1,36])
        force=np.maximum(raw[5:]-3.*sm,np.lib.stride_tricks.sliding_window_view(raw,6).mean(axis=1))
        high=np.r_[np.zeros(23),np.maximum.accumulate(np.lib.stride_tricks.sliding_window_view(low,24).mean(axis=1))]
        change=x[idx,13:16]-x[idx,16:19]
        change[1:]=.5*(change[1:]+change[:-1]);change[0]*=.5
        fr=np.minimum(change.max(axis=1),-change.min(axis=1))/a[idx,19]
        room=np.clip(2.-fr,0.,1.)
        target=.55+3.*sm
        entry0=None;effect=None;before=None;prior=1.;old=1.
        for i in range(5,len(low)):
            ahead=force[i-5]>low[i]+3.*sm
            old=min(old,room[i]) if ahead else room[i]
            if before is None and old<room[i]:before=int(x[idx[i],0])
            if entry0 is None and room[i]<1. and force[i-5]>target and high[i]<target and ahead:
                entry0=dict(step=int(x[idx[i],0]),fast=force[i-5],slow=low[i],high=high[i],normed=fr[i])
            prior=min(prior,room[i]) if ahead and entry0 is not None else room[i]
            if effect is None and prior<room[i]:effect=int(x[idx[i],0])
        assert before==r['first']['step'],(t,j,before,r['first']['step'])
        tests.append(dict(v=v,t=t,j=j,threshold=target,first=entry0,change_new=effect,change_old=before))
        print(t,j,round(target,3),before,effect)
    return tests
if __name__=='__main__':
    assert __debug__
    src=O/'P73/接触转移筛查.json'
    tests=[x for r in read(src)['sample']for x in analyze(r)]
    write(O/'P73/初传矩先后.json',dict(graded=False,observed_only=True,input=sha(src),code=sha(Path(__file__)),tests=tests))
