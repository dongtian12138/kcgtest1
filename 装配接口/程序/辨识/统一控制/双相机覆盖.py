"""Replay each saved view without rendering or changing the decision.
Count rear-face support sectors before considering release. No encoder,
ground-truth plug pose or force enters the depth pipeline."""
from pathlib import Path
import sys,json
import numpy as np
from 比对实参 import read,write,sha,report
def replay(U,v,t):
    e=U/v/'新策略/联试整程';m=e/'A/模型';p=e/'整程'/t;out=report/v/'地面';f=out/'整程'/(t+'.json')
    rec=read(f);photos=p.with_name(t+'-meter')/'camera';log=photos/'optics.jsonl'
    assert sha(p/'manifest.json')==rec['receipt']['trial_manifest']
    src=read(p/'input.json')['source'];full=read(m.parent/'build.json')['source']
    checked={k:sha(m/k) for k in ('twin/route.py','twin/estimate.py','finish/后环测高.py','finish/视觉止口.py',
        'finish/双侧余隙.py','finish/光学接口.py','finish/protocol.json')}
    assert all(full[k]==val and src.get(k,val)==val for k,val in checked.items())
    sys.path[:0]=[str(m/'finish'),str(m)]
    from 后环测高 import measure
    from 视觉止口 import assess
    from 双侧余隙 import test
    from twin.estimate import fit_rim
    from twin.route import CENTER
    events={int(q['open']):q for q in rec['regrasp'] if q['views']!='-2'}
    assert {int(k.stem.split('_')[-1])for k in photos.glob('exposure_*.npz')}==set(events)
    ref=p/'pickup/depth.npz';assert sha(ref)==read(p/'manifest.json')['pickup/depth.npz']
    with np.load(ref)as a:empty=[a['fixture_'+k] for k in ('z','rays','matrix')]
    readings=[]
    for line in log.read_text().splitlines()if log.exists()else []:
        sample=json.loads(line);i=sample['read'];q=events[i];image=photos/('exposure_'+str(i)+'.npz')
        meta=read(m/'finish/protocol.json')['inputs']
        config,=[item['camera']for item in meta.values()if item['tag']==sample['mode']]
        with np.load(image)as f0:
            r={cam:[f0[cam+'_'+k]for k in ('z','rays','matrix')]for cam in ('wrist','fixed')}
        a=assess(empty,r,CENTER,fit_rim,sample['profile'],config)
        old,clear,new=test(a,config[1])
        assert (old,clear,new)==tuple(sample[k]for k in ('prior','clear','compatible'))
        assert new==bool(int(q['views']))
        assert all((a['readings'][k]['status'],a['readings'][k].get('reason'))==
           (sample['evidence']['readings'][k]['status'],sample['evidence']['readings'][k].get('reason'))for k in r)
        views={}
        for cam,cloud in r.items():
            diag={};ret=measure(empty,cloud,CENTER,sample['profile'][0],fit_rim,diag)
            count=diag.get('inlier_counts')
            spread=sum(x>=4 for x in count) if count is not None else None
            if ret['why']=='insufficient angular coverage':assert spread is not None and spread<8
            if ret['why']=='plane fit':assert spread==ret['sectors']>=8
            b=a['readings'][cam];expected=sample['evidence']['readings'][cam]
            for k in ('minimum_mm','center_mm','flange_samples','rear_samples'):
                if k in b:assert abs(b[k]-expected[k])<1.e-8
            views[cam]=dict(counts=count,sectors=spread,pixels=ret['pixels'],diagnostic=ret['why'],check=b)
        readings.append(dict(open=i,clock=sample['clock'],frame=sha(image),grip_mechanical=bool(int(q['work'])),
            prior_open_ok=bool(int(q['repeat'])),clear=clear,compatible=new,views=views))
        print(t,i,*(views[k]['sectors']for k in r),new,views['fixed']['counts'],flush=True)
    assert sorted(events)==[x['open']for x in readings]
    write(out/'双相机覆盖'/(t+'.json'),dict(code=sha(Path(__file__)),trial=sha(f),tag=t,version=v,config=checked,empty=sha(ref),
        record=sha(log)if log.exists()else None,min_sectors=8,min_points=4,sectors=12,checks=readings,
        note='Unknown is inconclusive. A compatible pair can only remove an optical veto. No trial is rescored.'))
if __name__=='__main__':
    assert __debug__
    for t in sys.argv[3:]:replay(Path(sys.argv[1]).resolve(),sys.argv[2],t)
