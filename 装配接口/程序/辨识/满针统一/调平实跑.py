"""After the primary has been graded, compare its entire final grasp with
the ungraded P60 pilot. Physical integration and the original verdict stay
independent. Report the implementation difference even for matching traces."""
from 进度 import *
from 起点与独立整程 import diff,controller_difference
from 接触扇区 import get
from 临界复算 import sources
from 封存 import reference_rows
from 控制身份 import registered,identity

def check(v):
    tag='C_L09';p,g,o=paths(v,tag);r=read(o/'实际装载.json')
    assert r['fresh'] and r['manifest']==sha(p/'manifest.json')
    ds='同抓/phase_grid/pivot_rim/C_L09_208_213'
    d=D/'P60'/ds/'记录';q=O/'P60'/(ds+'.json')
    pilot=read(q);old=read(O/'P68/正旋至撤手.json')
    assert not pilot['scored']and not old['official']and old['source']==sha(q)
    assert sha(d/'receipt.json')==pilot['receipt'] and pilot['entry']==read(d.parent/'登记.json')
    assert registered('P68')==identity('P60',pilot['entry']['program'])
    changes=controller_difference(spec(v),spec('P60')['assembly'],pilot['entry']['program'])
    if v=='P68':assert set(changes)=={'physics/coupling.hpp'}
    rows=[x for x in lines(p/'finish/trajectory.csv.forces')if int(x['index'])>=0]
    before=sum(int(x['steps'])for x in rows if int(x['index'])<208);total=sum(int(x['steps'])for x in rows)
    assert total==read(o/'整程.json')['steps_7680']
    suffix={}
    for key,width,hop in sources:
        u=get('P60',d/key,width)
        y=g/key if key=='2.f64'else p/'finish'/('m2_steps.f64' if key=='thread.f64'else key.replace('trace','trajectory'))
        a=reference_rows(v,tag,y,width,before//hop,total//hop)
        assert len(a)==total//hop-before//hop
        prefix=diff(u,a)
        suffix[key]=dict(primary=len(a),pilot=len(u),common=prefix,complete=prefix==len(a)==len(u),
           sample_sha=hashlib.sha256(u).hexdigest(),full_sha=hashlib.sha256(a).hexdigest())
    status=dict(version=v,trial=tag,reader=sha(Path(__file__)),fresh=r['manifest'],pilot=sha(q),entry=sha(o/'登记.json'),
        rollout=sha(o/'整程.json'),observed_physics=total-before,earlier_physics=before,
        pilot_and_actual_differences=changes,comparison=suffix,score=False,
        complete_match=all(a['complete'] for a in suffix.values()))
    write(o/'正旋到撤手复现.json',status)
    print(v,tag,total-before,status['complete_match'],[(k,x['common'])for k,x in suffix.items()])
if __name__=='__main__':
    assert __debug__;check(sys.argv[1])
