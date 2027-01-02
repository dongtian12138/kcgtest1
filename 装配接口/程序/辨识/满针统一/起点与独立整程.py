"""Compare a completed independent trial with an earlier controller test.
Never feed the comparison, or any part of the test, into the main trial.
Report mismatches as such. No substitution and no grade changes.
"""
from 进度 import *
from 接触扇区 import get
from 临界复算 import sources
from 封存 import reference_rows
def diff(a,b):
    n=min(len(a),len(b))
    for i in range(0,n,32768):
        j=min(n,i+32768)
        e=np.flatnonzero((a[i:j].view('u8')!=b[i:j].view('u8')).any(1))
        if len(e):return i+int(e[0])
    return n
def controller_difference(cfg,src,prog):
    # The same continuous.cpp can be compiled against a different
    # pressure law. A driver hash alone does not identify the algorithm.
    requested=cfg['assembly']
    measured=dict(src)
    measured['finish/continuous.cpp']=prog['program']
    measured['control/load_guard.hpp']=prog.get('regulator',src['control/load_guard.hpp'])
    measured.update(prog.get('optics',{}))
    if 'isolated_contact' in prog:
        header=prog['isolated_contact']
        assert header['base']==src['finish/plant.hpp']
        measured['finish/plant.hpp']=header['variant']

    keys=('finish/continuous.cpp','control/load_guard.hpp','control/wrench.hpp',
          'control/traction.hpp','finish/plant.hpp','physics/coupling.hpp',
          'physics/rod.hpp','finish/evaluate.py','physics/root_bridge.hpp',
          'finish/光学接口.py','finish/外环角观测.py','finish/cable_view.py')
    return {k:measured.get(k)for k in keys if requested.get(k)!=measured.get(k)}

def verify(v,t):
    home=O/v
    cfg=spec(v)
    p,g,o=paths(v,t)
    full=read(o/'实际装载.json')
    assert full['fresh'] and full['manifest']==sha(p/'manifest.json')
    report=read(o/'整程.json')
    x=read(o/'登记.json')
    assert x['from_tray'] and x['controller']==cfg['assembly']['finish/continuous.cpp']
    runs=[];separate=[]
    hist=lines(p/'finish/trajectory.csv.forces')
    for group in ('同抓','试段'):
        for p0 in sorted(O.glob('P*/'+group+'/**/'+t+'_*.json')):
            if not p0.stem.startswith(t+'_'):continue
            doc=read(p0);meta=doc.get('entry',doc.get('plan',{}))
            if meta.get('program',{}).get('program')!=x['controller']:continue
            previous=p0.relative_to(O).parts[0]
            start,end=meta['start'],meta.get('last',meta.get('end'))
            if start<0 or not any(int(r['index'])==start for r in hist):continue
            assert not meta['scored'] and not doc.get('score',doc.get('scored',True))
            pilot=D/p0.relative_to(O).with_suffix('')/'记录'
            assert sha(pilot.parent/'登记.json')==read(pilot/'receipt.json')['registration']
            reg=read(O/previous/'记录'/t/'登记.json')
            assert reg['case']==x['case']and reg['harness']==x['harness']and reg['recipe']==x['recipe']
            prog=meta['program'];src=spec(previous)['assembly']
            changed=controller_difference(cfg,src,prog)
            if changed:
                separate.append(dict(archived=p0.relative_to(O).as_posix(),evidence=sha(p0),differences=changed))
                continue
            m=sum(int(a['steps'])for a in hist if 0<=int(a['index'])<start)
            size=int(doc.get('count',doc.get('steps')))
            pairs={}
            for name,w,hop in sources:
                file=(g/'2.f64') if name=='2.f64'else p/'finish'/('m2_steps.f64'if name=='thread.f64'else name.replace('trace','trajectory'))
                old=get(previous,pilot/name,w)
                new=reference_rows(v,t,file,w,m//hop,(m+size)//hop)
                j=diff(old,new)
                pairs[name]=dict(in_trial=len(old),in_fresh=len(new),common=j,identical=j==len(old)==len(new),
                    trial_hash=hashlib.sha256(memoryview(old)).hexdigest(),run_hash=hashlib.sha256(memoryview(new)).hexdigest())
                del old,new
            point=p/f'finish/trajectory.csv.at_{start}'
            A=meta.get('signals',meta.get('inputs',{})).get(f'finish/trajectory.csv.at_{start}')
            runs.append(dict(archived=p0.relative_to(O).as_posix(),evidence=sha(p0),parent=previous,start=start,end=end,
                        start_step=m,count=size,station_equal=(sha(point)==A if point.is_file()and A else None),
                        comparison=pairs,identical=all(r['identical']for r in pairs.values())))
    write(o/'同控制器轨迹评价.json',dict(official=sha(o/'整程.json'),method=sha(Path(__file__)),control=x['controller'],
             program=x['program'],fresh=True,solver_steps=report['steps'],sources=runs,other_builds=separate,evaluation_only=True))
    print(v,t,'pilot agreements',[(x['start'],x['count'],x['identical'])for x in runs])
if __name__=='__main__':assert __debug__;verify(*sys.argv[1:])
