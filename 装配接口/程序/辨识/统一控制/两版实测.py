"""Compare real sensor bytes and recorded commands only after the trial.
No simulation state ever flows to the next run. Repeated inputs are not
counted as independent samples of population performance."""
from pathlib import Path
import numpy as np,sys,hashlib,json,csv
from 比对实参 import sha,read,write,report,canonical,diff
here=Path(__file__).resolve().parent
def common(a,b):
    assert a.shape[1:]==b.shape[1:] and a.dtype==b.dtype
    n=min(len(a),len(b));q=a[:n].view('u1').reshape(n,-1);h=b[:n].view('u1').reshape(n,-1)
    miss=np.flatnonzero((q!=h).any(1));matching=int(miss[0])if len(miss)else n
    cols=np.flatnonzero(a[matching]!=b[matching]).tolist()if len(miss)else []
    return dict(equal=not len(miss)and len(a)==len(b),before=len(a),after=len(b),identical_first=matching,
        first_different_columns=cols,prefix=hashlib.sha256(q[:matching].tobytes()).hexdigest())
def review(U,tag):
    cases=[U/v/'新策略/联试整程/整程'/tag for v in ('V7','V8')]
    data=[read(q/'input.json')for q in cases]
    assert all(not any(t[k]for k in ['reuse','branch','from_grasp','parent','pickup_only','entry_only'])for t in data)
    assert all(data[0][k]==data[1][k]for k in data[0]if k not in ('settings','source'))
    assert data[0]['settings']['cell']==data[1]['settings']['cell']
    src=[s['source'] for s in data];assert set(src[0])==set(src[1])
    keys=sorted(k for k in src[0]if src[0][k]!=src[1][k])
    assert keys==['challenge/study.py','run.py']
    seen={};hands=[]
    for name in ['pickup/coordinates.npz','pickup/state.npz','pickup/depth.npz','harness.json','wire_contact.json']:
        h=[sha(p/name) for p in cases];assert h[0]==h[1],name;seen[name]=h[0]
    with np.load(cases[0]/'pickup/coordinates.npz')as x:
        n=sum(len(x[k])for k in x.files)
    for p in cases:
        with (p/'pickup/history.csv').open()as f:hands.append([{k:q for k,q in x.items()if k!='wall'}for x in csv.DictReader(f)])
    assert hands[0]==hands[1]and n==int(sum(float(r['steps'])for r in hands[0]))
    detail={}
    if all((p/'start/packets.npz').is_file()for p in cases):
        with np.load(cases[0]/'start/packets.npz')as a,np.load(cases[1]/'start/packets.npz')as b:
            for k in ['samples','actions']:detail[k]=common(a[k],b[k])
            action=detail['actions'];pos=action['identical_first']
            if action['first_different_columns']:
                action['at_index']=pos
                action['delta']=(b['actions'][pos]-a['actions'][pos]).tolist()
                action['same_input_through_command']=pos<detail['samples']['identical_first']
        with np.load(cases[0]/'start/tap.npz')as a,np.load(cases[1]/'start/tap.npz')as b:
            assert np.array_equal(a['columns'],b['columns'])
            detail['tap']=common(a['values'],b['values'])
        if all((p/'finish/request.json').is_file()for p in cases):
            plans=[read(p/'finish/request.json')for p in cases]
            assert plans[0]['lib']==plans[1]['lib']
            detail['plans']=[dict(library=x['lib'],command=canonical(x['actions']),corridor=canonical(x['corridor']),n=len(x['actions']))for x in plans]
    p=dict(code=sha(Path(__file__)),case=tag,records=[sha(r/'input.json')for r in cases],difference=diff(*[t['settings']for t in data]),
        controller_files=keys,pickup=seen,stages=len(hands[0]),steps=n,recorded=detail,assembly_result_assigned=False)
    write(report/'同来料'/(tag+'.json'),p)
    print(tag,n,{k:x.get('identical_first')for k,x in detail.items()if k!='plans'})
def repeat(U,ver):
    tag='A_L09';e=U/ver/'新策略/联试整程';r=e/'整程'/tag;prior=U.parent/'联试整程';old=prior/'整程'/tag
    now=report/ver/'地面/整程/A_L09.json'
    assert read(now)['receipt']['trial_manifest']==sha(r/'manifest.json')
    inv=prior/'原始流存档/A_L09/inventory.json';reference=read(inv)
    match={}
    for k,v in reference.items():
        p=e/'整程'/k
        assert p.exists(),k
        x=sha(p)
        match[k]=dict(previous=v['sha'],now=x,equal=v['sha']==x,bytes=p.stat().st_size)
    extra={}
    for k in ['pickup/depth.npz','pickup/coordinates.npz','pickup/state.npz','start/poses.npy','start/packets.npz','start/tap.npz',
              'start/entry.csv','start/carry.npz','finish/trajectory.csv.forces','finish/trajectory.csv.gap','finish/trajectory.csv.regrasp']:
        h=sha(old/k);a=sha(r/k)
        extra[k]=dict(previous=h,now=a,equal=h==a)
    archive=read(old/'manifest.json');latest=read(r/'manifest.json')
    stations=sorted(k for k in archive if k.startswith('finish/trajectory.csv.at_'))
    same=[k for k in stations if latest.get(k)==archive[k]]
    result=dict(tag=tag,version=ver,program=sha(Path(__file__)),original=sha(old/'manifest.json'),trial=sha(r/'manifest.json'),study=sha(now),
        raw=match,other=extra,stations=stations,same_stations=same,reference=sha(inv),
        same_physics=all(x['equal']for x in list(match.values())+list(extra.values()))and stations==same,
        study_only=True,used_old_state=False)
    write(report/ver/'地面/重复性/A_L09.json',result)
    print(ver,result['same_physics'],'steps',read(now)['steps'],'raw',sum(x['equal']for x in match.values()),'states',len(same))
if __name__=='__main__':
    assert __debug__
    U=Path(sys.argv[1]).resolve()
    if len(sys.argv)==3:repeat(U,sys.argv[2])
    else:
        for key in ['A_L01','A_L05','A_L09']:review(U,key)
