"""Measure distal-link clearance through the requested regrasp or
recovery interval even when no proof pulse was allowed. The original
native estimator and its grouping budget are not modified."""
from 步间界限 import *
def audit(v,t,s,lo,hi):
    store=D/v/s;d=store/'记录';ev=O/v/(s+'.json')
    registration=read(store/'登记.json');res=read(ev)
    assert not registration['scored'] and not read(d/'run.json')['warnings']
    if s.startswith('接续试段/'):
        assert res['registration']==sha(store/'登记.json')and registration['trial']==t
    else:assert registration==res.get('entry',res.get('plan'))and registration['case']==t
    screen=O/v/'分段余量'/('-'.join(s.split('/'))+'.json')
    assert read(screen)['trace']==sha(ev)
    u=get(v,d/'trace.csv.poses',31);a=get(v,d/'2.f64',22)
    xs=[x for x in lines(d/'trace.csv.forces')if int(x['index'])>=0]
    count=np.r_[0,np.cumsum([int(x['steps'])for x in xs])]
    assert count[-1]==len(u)==len(a)
    ids=[int(x['index'])for x in xs]
    i=max(int(count[ids.index(lo)])-1,0);j=min(len(u),int(count[ids.index(hi)+1])+1)
    assert j-i>2 and np.max(abs(np.diff(u[i:j,0])-1./7680))<1.e-9
    path=paths(v,t)[0];m=mj.MjModel.from_binary_path(str(path/'start/live.mjb'));state=mj.MjData(m)
    load(m,state,path)
    q=u[i:j,1:];R,n,parts=distance(m,state,q)
    low=R[:,:,0];step,k=np.unravel_index(np.argmin(low),low.shape)
    box=bounded(m,state,q,low)
    a0=ids[np.searchsorted(count,i+step,side='right')-1]
    out=dict(v=v,t=t,case=s,scored=False,pilot=sha(ev),screen=sha(screen),
        start=lo,end=hi,poses=len(q),pairs=n,min_action=a0,group=int(k),sample_mm=low.min(0).tolist(),
        time_s=float(u[i+step,0]),bounds=box,geometry_step_count=int((low<0.).any(1).sum()),
        flange_contact_steps=int((a[i:j,[9,15,21]]>0).any(1).sum()),
        sampling=hashlib.sha256(u[i:j].tobytes()).hexdigest(),observer=sha(Path(__file__)),
        kernel=sha(HERE/'法兰间距.cpp'),bounds_code=sha(HERE/'步间界限.py'))
    write(O/v/'重握几何'/('-'.join(s.split('/'))+f'-{lo}-{hi}.json'),out)
    print(t,s,a0,len(q),float(low.min()),min(box['min_lower_bound_mm']),box['unresolved_steps'],out['flange_contact_steps'])
if __name__=='__main__':assert __debug__;audit(*sys.argv[1:4],*map(int,sys.argv[4:]))
