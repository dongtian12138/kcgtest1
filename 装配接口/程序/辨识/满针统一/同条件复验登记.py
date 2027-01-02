"""Fresh launches on controls already observed in another version are
retests, not new independent supplies. Seal scenarios before the first
launch, and check all settings against the original experiment plan."""
from 台位 import *
from 独立来料 import verify,frozen
def plan(v,old):
    assert int(v[1:])>int(old[1:])
    out=O/v/'补充核验方案.json';lock=spec(v)
    source=O/old/'补充核验方案.json';a=read(source)
    if out.is_file():
        p=read(out)
        assert p['algorithm']==lock['root']and p['previous_plan']==sha(source)
        print('frozen retest',p['at']);return
    assert not list((O/v/'记录').glob('*/登记.json'))and not (D/v/'整程').exists()
    assert a['algorithm']==spec(old)['root']and a['holdout_inventory']==sha(frozen)
    assert sha(cmodel(v)/'finish/protocol.json')==a['protocol']
    assert read(O/v/'独立供件预登记.json')['proposal']==sha(frozen)
    fresh=verify();assert a['selected']==fresh['selected']
    base=read(O/old/'配对条件.json')['matrix']
    assert read(O/v/'配对条件.json')['matrix']==base
    seen={}
    for case in a['extras']:
        for row in case['conditions']:
            t=row['tag'];r,s,c,d=target(v,t);b,h,k,p=target(old,t)
            assert s==h and c==k and d==p
            for key in ('lab','case','quality','scene','task','motion','guard','original','nominal','harness','log','assessment','rig','contact','recipe'):
                if key=='guard':continue # The regulator is part of the candidate, not the scene.
                assert b[key]==r[key],(key,b[key],r[key])
            assert row['setup']==r['recipe']and row['scene']==r['scene']and row['id']==c['id']
            one=O/old/'记录'/t
            seen[t]=dict(previous_start=sha(one/'登记.json') if (one/'登记.json').exists()else None,
                         previous_outcome=sha(one/'整程.json')if (one/'整程.json').exists()else None)
        if case['group']=='fresh':
            case['group']='retest';assert all(seen[q['tag']]['previous_outcome']for q in case['conditions'])
    record=dict(a,algorithm=lock['root'],at=now(),source=sha(Path(__file__)),controller=lock['assembly']['finish/continuous.cpp'],
                previous=old,previous_plan=sha(source),prior=seen,untouched_holdout=False,commands_submitted=0)
    write(out,record)
    lines=[f'# {v} 的复验范围','',
        f'从 {old} 沿用相同的满针机械模型、环境、传感器、外部角程和评分程序。五种原始供件在两种环境各设一次托盘起步试验。每一轮独立记录，已知困难的供件优先。试验程序不读旧轨迹，旧版结果不累计至本版。','',
        '1485 在上一版本已经实跑并用于分析故障，单列为复验。另列联合腕力和相机测量扰动。这份清单给出预先固定的对照条件，所有实跑状态以登记和结果为准。','',
        '[配置登记](补充核验方案.json) · [完整条件](配对条件.json)','']
    (out.parent/'补充核验方案.md').write_text('\n'.join(lines))
    print(v,'registered candidate only',len(a['primary']),len(a['extras']))
if __name__=='__main__':assert __debug__;plan(*sys.argv[1:])
