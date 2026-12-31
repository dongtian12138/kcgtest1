"""Read the original L scenario matrix. This only registers the
comparison axes, not a trajectory and never a result."""
from 台位 import *
def matrix(v):
    doc=spec(v)
    items=[];protocol=read(L/'条件/协议.json')
    for i in range(1,33):
        name='C_L%02d'%i
        lab,quality,key,path,b=item(name)
        ctl=tomllib.loads(configuration(v,name));task=b['settings']['cell']
        assert ctl['cell']==task and task['ring_grip_mu']==.45
        assert task['finger_cap_nm']==4.0
        h=read(path/'harness.json')
        assert h['core_count']==32 and h['nodes']==33 and h['bridge_hz']==1000
        measured=protocol['inputs'][quality]
        assert ctl['seek']['white_force']==measured['sigma_N']
        assert doc['assembly']['finish/evaluate.py']==b['source']['finish/evaluate.py']
        # Factor the acquisition setting out before comparing algorithm
        # configuration. Keep both the original input and its noise level.
        prior=canonical(ctl)
        del ctl['cell'];sigma=ctl['seek'].pop('white_force')
        items.append(dict(label=name,lab=lab,quality=quality,supply=key,mode=b['scene']['mode'],
            noise=sigma,baseline=sha(path/'input.json'),preset=task,harness=sha(path/'harness.json'),
            instruction=canonical(ctl),full=prior))
    assert len({i['instruction'] for i in items})==1
    assert len({i['harness'] for i in items})==1
    for j in range(0,len(items),4):
        a=items[j:j+4]
        assert len({x['supply'] for x in a})==1
        assert a[0]['full']==a[2]['full']and a[1]['full']==a[3]['full']
        assert len({(x['quality'],x['lab'])for x in a})==4
    out=dict(planning_only=True,code=doc['root'],regulator=doc['assembly']['control/load_guard.hpp'],
        drive=doc['assembly']['finish/continuous.cpp'],key_search=doc['assembly']['twin/sequence.py'],
        settings=doc['settings'],matrix=items,report=sha(Path(__file__)))
    write(O/v/'配对条件.json',out)
    print(v,'groups',len(items)//4,'control',items[0]['instruction'],'external tasks',len({canonical(x['preset'])for x in items}))
if __name__=='__main__':assert __debug__;matrix(sys.argv[1])
