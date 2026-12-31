"""Promote one reviewed motion and finger law, never a trajectory. Check
both source hashes before compiling a new isolated full-length program."""
from 公用 import *
def data(v):
    z=read(O/v/'控制来源.json')
    assert z['name']==v and z['model']=='S4-C' and z['source']==sha(O/'P02/定版.json')
    assert sha(S4/'验证/限扭/C_150.json')==z['benchmark']
    return z
def issue(v,mode,*paths):
    assert mode.isidentifier()and v.startswith('P')and int(v[1:])>=3
    f=O/v/'控制来源.json'
    assert not f.exists()and not (D/v/'整程').exists()
    refpath=S4/'验证/限扭/C_150.json'
    cap=read(refpath)
    assert cap['held'] and cap['min_pairs']==128 and cap['cap_Nm']==1.5
    assert sha(refpath)+'  验证/限扭/C_150.json'in (S4/'校验.sha256').read_text().splitlines()
    proto=D/'P02/短测库'/mode
    build=read(proto/'build.json')
    assert sha(proto/'slice.so')==build['binary']and build['base']==sha(O/'P02/定版.json')
    guard=build.get('regulator',sha(cmodel('P02')/'control/load_guard.hpp'))
    reviews={}
    for item in paths:
        q=O/'P02'/item
        assert q.resolve()==q and q.is_relative_to(O/'P02') and q.suffix=='.json'
        x=read(q);reviews[item]=sha(q)
        assert not x.get('scored',False)and not x.get('score',False)
        if 'plan'in x and 'program'in x['plan']:assert build==x['plan']['program']
        elif 'entry'in x:assert build==x['entry']['program']
        else:raise ValueError('no bounded experiment')
    assert reviews
    z=dict(name=v,model='S4-C',assay='P02',method=mode,benchmark=sha(refpath),bench_Nm=cap['cap_Nm'],
        recovery=ref(),source=sha(O/'P02/定版.json'),continuous=build['program'],supervisor=guard,
        reviewed=reviews,short_score=False,launch='tray',created=now(),program=sha(Path(__file__)))
    write(f,z)
    from 构建 import generate
    q=generate(v)
    for item in ['finish/continuous.cpp','control/load_guard.hpp']:
        assert not any(key in q[item]for key in ['C_L','trial.id','trial.scene','trial.supply','J35_SLICE','J35_LAST_SLICE'])
    print(v,mode,z['continuous'],z['supervisor'])
def promote(v,base):
    from 指令 import trial
    from 调度 import shape
    from 持握 import change_pinch
    pick=data(v)
    src='finish/continuous.cpp';sup='control/load_guard.hpp'
    s=trial('P01','reserve_load',base[src])
    assert s==(cmodel('P02')/src).read_text()and base[sup]==(cmodel('P02')/sup).read_text()
    base[src]=shape(pick['method'],s)
    base[sup]=change_pinch(pick['method'],base[sup])
    assert hashlib.sha256(base[src].encode()).hexdigest()==pick['continuous']
    assert hashlib.sha256(base[sup].encode()).hexdigest()==pick['supervisor']
if __name__=='__main__':assert __debug__;issue(*sys.argv[1:])
