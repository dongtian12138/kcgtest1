"""Recompute L's return response and its uncertainty from the delivered
240 Hz packets. Use no contact label in an input window. The archived
physical response can be inspected separately after recomputation.
"""
from pathlib import Path
import argparse,sys,json,math,csv
import numpy as np
from 整程 import read,sha
def run(r,ev):
    key=r.name+'.json';rule=read(ev/'撤手条件'/key);a=rule['actual']
    assert a['result']==sha(r/'result.json') and a['manifest']==sha(r/'manifest.json')
    m=read(r/'manifest.json')
    paths={}
    for f in ('reserve','guard','sensing','qualification'):
        b='finish/trajectory.csv.'+f
        paths[f]=r/b;assert m[b]==sha(r/b)
    g=np.memmap(paths['guard'],'<f8','r').reshape(-1,78)
    s=np.memmap(paths['sensing'],'<f8','r').reshape(-1,14)
    assert np.array_equal(g[:,:2],s[:,:2])and np.all(np.diff(g[:,0])==32)
    ref=(.45-.00762/(math.tau*.020))*20/(1.+.45*.00762/(math.tau*.020))
    assert abs(a['reference_mm']-ref)<1.e-8
    approved={u['turn']:u for u in a['approved']}
    with paths['reserve'].open()as f:lines=list(csv.DictReader(f))
    with paths['qualification'].open()as f:votes={int(b['turn']):b for b in csv.DictReader(f)}
    windows=[];bound=0.
    for x in lines:
        if int(x['valid'])!=1:continue
        i=int(x['index']);k=int(x['turn'])
        assert int(x['active'])==1 and int(x['alarm'])==0
        # The first brake sample block can be replaced up to ten times
        # by later 24-packet blocks while the servo target is held.
        if k not in votes:
            assert k not in approved
            continue
        extra=int(votes[k]['settle_blocks']);assert 0<=extra<=10
        count=600+24*extra
        ids=np.flatnonzero(g[:,1]==i)
        assert len(ids)>=count and np.all(g[ids[:count],2]==5) and np.all(g[ids[:count],6]>0)
        before=np.flatnonzero((g[:,5]==1)&(g[:,1]<i))
        zero=before[g[before,1]==g[before[-1],1]]
        assert len(zero)>=20 and np.all(np.diff(zero)==1)
        shift=np.mean(s[zero,2:4],axis=0)
        sf,sm=np.maximum([.05,.005],np.std(s[zero,2:4],axis=0,ddof=1))
        packets=s[ids[:count],2:6].copy();packets[:,:2]-=shift
        f,t=packets[180:360,:2].mean(0);F,T=packets[-24:,:2].mean(0)
        assert F>3.*sf
        lever=-1000.*T/F;spread=3.*(1000.*sm+abs(lever)*sf)/(F-3.*sf)
        excess=lever-spread-ref
        work=float(np.sum(-np.diff(packets[:,3])*np.pi/180.*.5*(packets[:-1,1]+packets[1:,1])))
        u=dict(braked_N=F,braked_Nm=T,drive_N=f,drive_Nm=t,lever_mm=lever,
               spread_mm=spread,excess_mm=excess,net_work_J=work)
        errs={n:abs(v-float(x[n]))for n,v in u.items()}
        for n,y in errs.items():assert y<2.e-8*max(1.,abs(u[n])),(r.name,n,y,x[n],u[n])
        assert (excess>0)==bool(int(x['positive']))
        if k in approved:
            for n in ('lever_mm','excess_mm'):assert abs(u[n]-approved[k][n])<2.e-8
        bound=max(bound,*errs.values())
        def interval(v):
            return dict(first=int(s[v[0],0]),last=int(s[v[-1],0]),packets=len(v))
        windows.append(dict(turn=k,probe=i,used_for_approval=k in approved,
           unloaded=interval(zero),moving=interval(ids[180:360]),brake=interval(ids[count-24:count]),settle_blocks=extra,packets=count,
           offset_N_Nm=shift.tolist(),sigma_N=sf,sigma_Nm=sm,positive=bool(excess>0),**u))
    matched=[b for b in windows if b['used_for_approval']]
    assert len(matched)==len(approved)
    out=ev/'回矩窗口';out.mkdir(exist_ok=True,parents=True)
    h=dict(name=r.name,result=a['result'],manifest=a['manifest'],model=rule['model'],program=sha(Path(__file__)),
           approved=sha(ev/'撤手条件'/key),registration={k:sha(p)for k,p in paths.items()},
           source=a['rule'],packets_Hz=240,reference_mm=ref,authority=len(matched),windows=windows,
           max_abs_reconstruction_error=bound,scope='L return lever and work from wrist and roll packets. No internal contact information or new score.')
    tmp=out/(key+'.part');tmp.write_text(json.dumps(h,ensure_ascii=False,allow_nan=False,indent=1)+'\n');tmp.replace(out/key)
    print(r.name,len(windows),len(matched),bound,flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('trial',type=Path);a.add_argument('evidence',type=Path)
    d=a.parse_args();run(d.trial.resolve(),d.evidence.resolve())
