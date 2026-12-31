"""Pair the unscored diagnostic with its own source and actual actuator
stream. Keep its label separate from any subsequently scored trial."""
from 公用 import *
from 进度 import lines
def validate(v,t,earlier,method,a,last,seal=False):
    raw=D/earlier/'试段'/method/(t+f'_{a}_{last}')/'记录'
    file=O/earlier/'试段'/method/(t+f'_{a}_{last}.json')
    q=read(file)
    p,g,o=paths(v,t)
    assert not q['score']and read(O/v/'定版.json')['assembly']['finish/continuous.cpp']==q['plan']['program']['program']
    declared=read(O/v/'定版.json')['assembly'];stock=read(O/earlier/'定版.json')['assembly']
    expected=q['plan']['program'].get('regulator',stock['control/load_guard.hpp'])
    assert declared['control/load_guard.hpp']==expected
    for key in ('data/grasp.xml','physics/coupling.hpp','finish/insert_load.hpp','finish/plant.hpp','finish/evaluate.py'):
        assert declared[key]==stock[key]
    ledger=lines(p/'finish/trajectory.csv.forces')
    first=sum(int(i['steps'])for i in ledger if 0<=int(i['index'])<a)
    prior=q['plan']['pre_steps']
    assert prior==first
    # Byte extents use a single continuous 240 Hz controller clock.
    pairs={};names=[('2.f64',g/'2.f64',22,1),('thread.f64',p/'finish/m2_steps.f64',18,1),
                  *[('trace.csv.'+k,p/'finish'/('trajectory.csv.'+k),w,s)for k,w,s in [('guard',78,32),('sensing',14,32),('poses',31,1),('mesh',4,1)]]]
    for old,b,w,s in names:
        f=q['streams'][old];extent=f['rows']*w*8;offset=(first//s)*w*8
        if b.stat().st_size<offset+extent:
            if not seal:print('pending',old);return
            current=None
        else:
            h=hashlib.sha256();n=extent
            with b.open('rb')as x:
                x.seek(offset)
                while n>0:
                    z=x.read(min(n,2**20));assert z
                    h.update(z);n-=len(z)
            current=h.hexdigest()
        pairs[old]=dict(actual=current,preview=f['sha'],same=current==f['sha'],rows=f['rows'])
    stamp=dict(prior=earlier,method=method,tag=t,variant=v,evidence=sha(file),compared=pairs,first=first,n=q['count'],
          motor_source=sha(cmodel(v)/'finish/continuous.cpp'),dynamics=sha(B/'finish/plant.hpp'),
          manifest=sha(p/'manifest.json')if seal else None,code=sha(Path(__file__)),scored=False)
    write(o/('短段对照-'+str(a)+'-'+str(last)+'.json'),stamp)
    print(v,t,q['count'],sum(r['same']for r in pairs.values()),'of',len(pairs))
if __name__=='__main__':
    assert __debug__;validate(*sys.argv[1:5],int(sys.argv[5]),int(sys.argv[6]),'final'in sys.argv)
