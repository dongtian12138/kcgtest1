"""Verify exterior registration against old exposures, then blind-pair
the separate 4 Hz estimates. Uses archives only, no simulation actuation.
"""
from pathlib import Path
import sys,inspect,numpy as np,json,time,math,os
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 腕机估角 import sha,read,points,readimg,wrap
from 外环配准 import angle
def prior(z,v,tag):
    t=z/'记录'/tag;model=z/'构建'/tag.split('_')[0]/'模型'
    sys.path[:0]=[str(model/'finish'),str(model)]
    from twin import rays
    from twin.route import CENTER
    from twin.estimate import fit_rim
    data=read(t/'input.json')['source']
    assert sha(model/'data/surfaces.npz')==data['data/surfaces.npz'] and sha(model/'twin/rays.py')==data['twin/rays.py']
    with np.load(t/'pickup/depth.npz')as x:empty=[x['fixture_'+k]for k in ['z','rays','matrix']]
    O,B,_,_=fit_rim(points(empty,CENTER),True);axes=np.eye(4);axes[:3,:3]=B;axes[:3,3]=O
    rays.usd('nut');length=31. if tag.startswith('TE')else 30.31
    out=v/'随环/同图';out.mkdir(exist_ok=True,parents=True)
    for f in sorted((v/'腕机角度').glob(tag+'_*.json')):
        before=read(f);views=[]
        for k in before['input_records']:
            p=z/'新策略/测角'/tag/before['branch']/k['sample']
            assert sha(p)==k['sha'] and before['blank']==sha(t/'pickup/depth.npz')
            img=readimg(p);start=time.perf_counter()
            a=angle(img,empty,CENTER,axes,length,fit_rim,rays)
            views.append(dict(observation=a,time_s=k['time_s'],input=k['sha'],elapsed_s=time.perf_counter()-start))
        eligible=lambda obs:sum(y.get('sector_delta',10)<=.5 for y in obs)
        u=[k['observation']for k in views]
        d=eligible(u)
        if all('angle'in y for y in u):s=float(np.sum(wrap(np.diff([y['angle']for y in u]))))
        else:s=None
        old=eligible([k['estimate']for k in before['input_records']])
        truth=next(item for item in read(v/'实测时刻对照.json')if item['source']==sha(f))
        err=(s-truth['true_ring_deg'])if s is not None else None
        doc=dict(scored=False,active=False,program=sha(Path(__file__)),method=sha(here/'外环配准.py'),label=tag,archive=sha(f),
                 check=sha(v/'实测时刻对照.json'),previous=old,usable=d,total=len(u),all_usable=d==len(u),
                 frames=views,estimated=s,reference=truth['true_ring_deg'],error=err,original_error=truth['error_deg'],aliased=truth['alias'])
        (out/f.name).write_text(json.dumps(doc,indent=1,allow_nan=False)+'\n')
        print(f.name,len(u),old,d,'err',round(truth['error_deg'],3)if truth['error_deg']is not None else '-',round(err,3)if err is not None else '-')
def matched(z,v,what):
    import 随环落点 as a
    # Repeat exactly the same schedule with a new estimator. Pairwise
    # verification of pixel and timing identity precedes any comparison.
    src=inspect.getsource(a.replay);assert src.count("out=v/'随环'")==1
    src=src.replace("out=v/'随环'","out=v/'随环/校准'")
    env=dict(vars(a),scan=angle)
    exec(compile(src,'<reproject>','exec'),env)
    env['replay'](z,v,what)
    f=v/'随环'/(what+'.json');p=f.parent/'校准'/f.name
    before=read(f);after=read(p)
    assert all(before[k]==after[k]for k in ('source','wire','guard','part','motion','asset','renderer','program'))
    for x,y in zip(before['records'],after['records'],strict=True):
        for r,s in zip(x['views']+[x['opened']],y['views']+[y['opened']],strict=True):
            assert all(r[k]==s[k]for k in ['step','clock_s','lag_ms','seed_index','inputs'])
    after['original_method']=after.pop('observation')
    after.update(observation=sha(here/'外环配准.py'),rerender=sha(Path(__file__)),identical_inputs_to=sha(f))
    p.write_text(json.dumps(after,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__;which=sys.argv[3]
    (prior if '_L'in which else matched)(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),which)
