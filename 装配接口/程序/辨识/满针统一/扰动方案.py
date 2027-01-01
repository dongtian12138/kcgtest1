"""Record the extra validation groups before any P76 challenge is seen.
This is a read-only plan, not a queue or an instruction to submit a batch."""
from 台位 import *
from 独立来料 import verify,templates,frozen

def prepare(v):
    out=O/v/'补充核验方案.json';doc=spec(v)
    if out.exists():
        a=read(out)
        assert a['source']==sha(Path(__file__)) and a['algorithm']==doc['root']
        return a
    prior=read(O/v/'独立供件预登记.json')
    assert prior['stage']=='configuration_only' and prior['proposal']==sha(frozen)
    unseen=verify()
    assert not [p for p in O.glob('P*/记录/C_H*/登记.json')]
    assert not [p for p in (O/v/'记录').glob('C_L??/登记.json') if int(p.parent.name[-2:])%2==0]
    protocol=cmodel(v)/'finish/protocol.json'
    assert sha(protocol)==doc['assembly']['finish/protocol.json']
    sensors=read(protocol)['inputs']
    assert sensors==read(L/'条件/协议.json')['inputs']
    pairs=[]
    for kind,left,right in [('fresh','C_H01','C_H03'),('preset','C_L10','C_L12'),
        ('edge','C_L14','C_L16'),('normal_sector','C_L02','C_L04')]:
        scene=[];inputs=[]
        for t in (left,right):
            r,cfg,c,old=target(v,t)
            assert r['program']==doc['root']and r['controller']==doc['assembly']['finish/continuous.cpp']
            row=sensors[r['quality']]
            if kind=='fresh':
                assert t in templates and r['scene']['id']==unseen['selected'] and r['quality']=='原条件'
                before=None
            else:
                base='C_L%02d'%(int(t[3:])-1)
                previous,text,raw,_=target(v,base)
                assert r['quality']!='原条件'and previous['quality']=='原条件'
                assert previous['scene']==dict(r['scene'],condition=sensors['原条件']['tag'])
                assert raw==c and previous['harness']==r['harness']
                original=tomllib.loads(text);changed=tomllib.loads(cfg)
                changed['seek']['white_force']=original['seek']['white_force']
                assert original==changed
                before=base
            inputs.append(cfg)
            scene.append(dict(tag=t,compare=before,id=r['scene']['id'],lab=r['lab'],scene=r['scene'],source=r['original'],
                      setup=r['recipe'],sensor=row,verdict=r['assessment'],harness=r['harness']))
        assert inputs[0]==inputs[1] and {r['lab']for r in scene}=={'地面','轨道'}
        pairs.append(dict(group=kind,conditions=scene))
    assert {a.parent.name for a in (O/v/'记录').glob('C_L*/登记.json')}<=set('C_L%02d'%i for i in range(1,20,2))
    a=dict(algorithm=doc['root'],selected=unseen['selected'],holdout_inventory=sha(frozen),protocol=sha(protocol),
         at=now(),source=sha(Path(__file__)),controller=doc['assembly']['finish/continuous.cpp'],
         primary=['C_L%02d'%i for i in range(1,20,2)],extras=pairs,scored=False,commands_submitted=0)
    write(out,a);return a
if __name__=='__main__':
    assert __debug__
    a=prepare(sys.argv[1]);print(a['at'],a['selected'],len(a['extras']))
