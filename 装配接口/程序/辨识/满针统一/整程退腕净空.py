"""A supplementary, read-only finite-flange calculation at the releases
of a single independent whole trial. Official scores do not depend on it.
"""
from 法兰间距 import *
from 封存 import reference_rows
from 退腕复验 import gap
from 步间界限 import bounded
def detail(v,t):
    p,g,o=paths(v,t);base=p/'finish';doc=read(o/'整程.json')
    marks=lines(base/'trajectory.csv.transfer_state')
    manifest=read(o/'实际装载.json')
    assert doc['trial']==t and manifest['fresh'] and manifest['manifest']==sha(p/'manifest.json')
    z=read(o/'登记.json')
    assert z['from_tray'] and z['program']==manifest['program']
    n=doc['steps_7680']
    assert (p/'digits.f32.fixture').stat().st_size==144*doc['fixture_count']
    # The main trajectory starts at the very first physical step of
    # finish. Its tick zero is the servo handoff, not the pilot start.
    dest=o/'卸力法兰.json'
    events=[(int(k['index'])-3,int(k['hit'])-1)for k in marks if int(k['hit'])>0]
    if not events:
        print(v,t,'no drain');return
    model=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));data=mj.MjData(model);load(model,data,p)
    off=max(1,min(h for _,h in events)-768)
    last=min(n,max(h for _,h in events)+4608)
    pos=reference_rows(v,t,base/'trajectory.csv.poses',31,off-1,last-1)
    force=reference_rows(v,t,g/'2.f64',22,off,last)
    assert len(pos)==len(force)==last-off and np.max(abs(force[:,0]-pos[:,0]-1./7680))<1.e-8
    hitset={a['turn'] for a in doc['openings']if a['permit']}
    outcome=[]
    for turn,h in events:
        l=max(off,h-768)-off;r=min(n,h+4608)-off
        if r<=l:continue
        R,calls,ng=distance(model,data,pos[l:r,1:])
        margin=R[:,:,0];loads=force[l:r][:,[21,15,9]]
        assert not np.any(loads[margin>1.e-5]>0.)
        near=[]
        for f,k in enumerate(margin.argmin(0)):
            a,b=map(int,R[k,f,1:])
            if a<0:near.append(dict(clipped_lower_mm=1.));continue
            ids=[model.geom(a).name,model.geom(b).name]
            w=gap(model,data,pos[l+k,1:],ids)
            assert abs(w-margin[k,f])<2.e-6,(v,t,turn,w,margin[k,f])
            near.append(dict(mm=float(margin[k,f]),independent_mm=w,faces=ids,after_ms=(k+l+off-h)/7.68))
        sweep=bounded(model,data,pos[l:r,1:],margin)
        outcome.append(dict(conditional=sweep,turn=turn,final=turn in hitset,trigger=h+1,first_step=off+l+1,steps=r-l,pieces=ng,plates=256,
            signed_min_mm=margin.min(0).tolist(),pairs=near,overlap_steps=int((margin<0).any(1).sum()),
            force_steps=int((loads>0).any(1).sum()),unclipped_candidates=calls))
    if doc['short_verified']:
        assert sum(k['final'] for k in outcome)==1 and not doc['fixture_count']
        assert all(not k['force_steps']for k in outcome)
    write(dest,dict(script=sha(Path(__file__)),finite=sha(HERE/'法兰间距.cpp'),hull=sha(HERE/'有限面间隙.hpp'),
          bound_reader=sha(HERE/'步间界限.py'),crosscheck=sha(HERE/'退腕复验.py'),official=sha(o/'整程.json'),registration=sha(o/'登记.json'),
          user='analysis_only',version=v,case=t,clipped_mm=1.,order=['F1','F2','F3'],rows=outcome))
    for x in outcome:print(v,t,x['turn'],x['final'],np.round(x['signed_min_mm'],5),x['overlap_steps'],x['force_steps'])
if __name__=='__main__':assert __debug__;detail(*sys.argv[1:])
