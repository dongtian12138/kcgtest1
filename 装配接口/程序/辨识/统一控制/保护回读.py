"""Count force-guard entries and active control packets separately. The onset
field in the first receipt is retained so its meaning can be checked directly.
Either intact trial files or a previously verified cold store can be used.
"""
import sys,io,json,hashlib
from pathlib import Path
import numpy as np
from 比对实参 import write,read,sha,report,root
def sample(p,archive,key,w):
    if p.exists():return np.memmap(p,'<f8',mode='r').reshape(-1,w)
    sys.path.insert(0,str(root.parent/'管理'))
    from 统一结果封存 import unpack
    leaf=read(archive)[key];buf=io.BytesIO();unpack(leaf,buf)
    return np.frombuffer(buf.getbuffer(),'<f8').reshape(-1,w)
def data_hash(x):return hashlib.sha256(x.view('u1')).hexdigest()
def guard(U,v,tag):
    folder=report/v/'地面';j=tag+'.json';s=read(folder/'整程'/j);p=read(folder/'指令与驱动'/j)
    t=U/v/'新策略/联试整程/整程'/tag;path=t/'finish/trajectory.csv.guard';cold=U/v/'冷存'/tag/'索引.json'
    x=sample(path,cold,'主试/finish/trajectory.csv.guard',78)
    assert s['receipt']['trial_manifest']==sha(t/'manifest.json')==p['trial']and len(x)==s['receipt']['late']//32
    assert data_hash(x)==p['verified_files']['finish/trajectory.csv.guard']==read(t/'manifest.json')['finish/trajectory.csv.guard']
    assert np.all(np.diff(x[:,0])==32.)and np.isin(x[:,70],[0.,1.]).all()
    active=x[:,70]>0;onset=x[:,71]>0;reset=x[:,71]<0
    ev=[(int(q['step']),int(q['event']))for q in s.get('events',[])]
    assert ev==[(int(row[0]),int(row[71]))for row in x[onset|reset]]
    assert np.diff(np.r_[0.,x[:,70]]).tolist()==(onset.astype(int)-reset.astype(int)).tolist()
    assert int(onset.sum())==sum(y['flag_packets']for y in p['stages'])
    ranges=[]
    for i in np.unique(x[active|onset|reset,1]):
        selected=x[:,1]==i;amount=int((active&selected).sum());u=x[selected]
        ranges.append(dict(index=int(i),mode=int(u[0,2]),active_packets=amount,active_packet_seconds=amount/240,
             onsets=int((selected&onset).sum()),resets=int((selected&reset).sum())))
    record=dict(code=sha(Path(__file__)),verified=data_hash(x),evidence=sha(folder/'指令与驱动'/j),total=len(x),
         active_col_zero_based=70,event_col_zero_based=71,rate_hz=240,active_packets=int(active.sum()),
         active_packet_seconds=float(active.sum()/240.),onsets=int(onset.sum()),resets=int(reset.sum()),latched_at_end=bool(active[-1]),
         prior_flag_packets='positive event codes, not dwell duration',phases=ranges)
    write(folder/'保护回读'/j,record)
    print(v,tag,'onsets',record['onsets'],'resets',record['resets'],'active',record['active_packets'],'phases',len(ranges))
def counterfactual(U,v,tag):
    directory=report/v/'同握'/tag;first=directory/'同起点记录.json';a=read(first);rows=[]
    for delta in a['matched_prefixes']:
        x,y=delta['pair'];p0,p1=[U/'同握'/v/tag/key/'记录'for key in (x,y)]
        def values(path,k,w):return sample(path/k,path/'冷存索引.json',k,w)
        q,h=[values(p,'trace.csv.guard',78)for p in (p0,p1)]
        k=delta['identical_inputs']-1
        assert np.array_equal(q[:k+1,:43],h[:k+1,:43])
        assert np.array_equal(q[:k,64:67],h[:k,64:67])and not np.array_equal(q[k,64:67],h[k,64:67])
        n=int(q[k,0])-a['station_start'];assert n==delta['before']+1
        witness={}
        for name,w in [('thread.f64',18),('trace.csv.poses',31),('trace.csv.mesh',4),('2.f64',22),('pressure.f64',12),('bearing.f64',9)]:
            old,updated=[values(p,name,w)for p in (p0,p1)]
            assert data_hash(old[:n-1])==delta['same_outputs'][name]
            differ=np.flatnonzero(np.any(old[:min(len(old),len(updated))]!=updated[:min(len(old),len(updated))],axis=1))
            good=int(differ[0]) if len(differ) else min(len(old),len(updated))
            assert good>=n,(name,good,n)
            assert data_hash(old[:n])==data_hash(updated[:n])
            witness[name]=dict(identical_prefix=good,digest_through_command=data_hash(old[:n]))
        rows.append(dict(pair=[x,y],step=int(q[k,0]),through=n,streams=witness))
        print(v,tag,x,y,n,'min equal',min(i['identical_prefix']for i in witness.values()))
    write(directory/'首条异令.json',dict(source=sha(first),code=sha(Path(__file__)),comparisons=rows))
if __name__=='__main__':
    assert __debug__;U=Path(sys.argv[1])
    if sys.argv[2]=='pairs':
        for s,k in [('V7','A_L05'),('V8','A_L01')]:counterfactual(U,s,k)
    else:
        for v in sys.argv[2:]:
            for p in sorted((report/v/'地面/指令与驱动').glob('*.json')):guard(U,v,p.stem)
