"""Does a fully independent fresh integration revisit the high-load
station? Store differences instead of changing or replacing a verdict.
Measurements and prototype identities are kept separate, even if equal.
"""
from 进度 import *
from 接触扇区 import get
from 临界复算 import sources
from 封存 import reference_rows
def compare(v,t,old,mode,first,last):
    p,g,o=paths(v,t)
    b,a,r=paths(old,t)
    name=Path('试段')/mode/f'{t}_{first}_{last}'
    pilot=D/old/name/'记录';doc=(O/old/name).with_suffix('.json');ref=read(doc)
    data=read(o/'实际装载.json');score=read(o/'整程.json')
    reg=read(o/'登记.json');source=read(r/'登记.json')
    assert reg['from_tray'] and data['fresh'] and not ref['score']
    assert ref['inputs']==sha(pilot.parent/'登记.json')and ref['plan']['pre_steps']>0
    assert reg['controller']==spec(v)['assembly']['finish/continuous.cpp']
    assert sha(p/'manifest.json')==data['manifest']
    assert reg['original']==source['original']and reg['harness']==source['harness']
    assert reg['recipe']==source['recipe'] and reg['scene']==source['scene']
    loc=ref['plan']['pre_steps'];n=ref['count']
    inputs={}
    for f in ['input.json','start/carry.npz','start/entry.csv','pickup/depth.npz','harness.json']:
        l=p/f;h=b/f
        if l.exists()and h.exists():inputs[f]=sha(l)==sha(h)
    probes={}
    for x in (b/'finish').glob('trajectory.csv.at_*'):
        if not x.name.split('_')[-1].isdigit():continue
        dst=p/'finish'/x.name
        if dst.exists():probes[x.name]=sha(x)==sha(dst)
    def common(x,y):
        n=min(len(x),len(y))
        for j in range(0,n,32768):
            end=min(j+32768,n)
            indices=np.flatnonzero((x[j:end].view('u8')!=y[j:end].view('u8')).any(1))
            if len(indices):return int(indices[0])+j
        return n
    checks={}
    for k,w,s in sources:
        item='m2_steps.f64' if k=='thread.f64' else k.replace('trace','trajectory')
        path=lambda h,r:h/k if k=='2.f64'else r/'finish'/item
        y=get(old,pilot/k,w)
        assert hashlib.sha256(memoryview(y)).hexdigest()==ref['streams'][k]['sha']
        original=reference_rows(old,t,path(a,b),w,0,loc//s)
        new=reference_rows(v,t,path(g,p),w,0,10**8)
        assert len(original)==loc//s and len(y)==(loc+n)//s-len(original)
        same=common(original,new)
        match=common(y,new[loc//s:])if same==loc//s else 0
        checks[k]=dict(earlier=same,earlier_length=loc//s,trial=match,trial_length=len(y),length=len(new),
           matches=bool(same==loc//s and match==len(y) and match+same==len(new)),reference=ref['streams'][k]['sha'])
        del new,original,y
    out=dict(v=v,tag=t,prototype_controller=ref['plan']['program']['program'],active_driver=reg['controller'],
       same_driver=ref['plan']['program']['program']==reg['controller'],frozen=sha(o/'登记.json'),official=data['manifest'],
       prototype=sha(doc),earlier=sha(r/'登记.json'),inputs=inputs,launch_anchors=probes,cropped_from=loc,prototype_length=n,checks=checks,
       native=score['original'],all_same=all(x['matches']for x in checks.values()),source=sha(Path(__file__)),used_in_control=False)
    write(o/'原型与整程.json',out)
    print(v,t,'continuous',out['all_same'],'program equal',out['same_driver'],[(s['earlier'],s['trial'])for s in checks.values()])
if __name__=='__main__':assert __debug__;compare(*sys.argv[1:5],*map(int,sys.argv[5:]))
