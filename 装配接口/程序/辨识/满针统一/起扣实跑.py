"""Compare *measured* step streams of an independent launch to a pilot,
even across program revisions. A match can never grant a grade.
No checkpoints or replay values are read by the running simulator."""
from 进度 import *
from 试段 import points
from 接触扇区 import get
from 封存 import reference_rows
from 起点与独立整程 import controller_difference,diff
from 控制身份 import registered
from 压力版本 import check as solver
def test(v,t,old,mode='supported_tilt',j=28,last=43):
    p,g,o=paths(v,t);q,a,c=paths(old,t)
    x,f,r=points(old,t,int(j),int(last),mode)
    program=spec(v);prev=spec(old)
    ref=read(r);reg=ref['plan']
    assert not reg['scored'] and not ref['score'] and not reg['from_tray']
    assert sha(x/'登记.json')==ref['inputs']==read(f/'receipt.json')['registration']
    prior=read(c/'登记.json');here=read(o/'登记.json')
    for k in ['lab','case','quality','scene','motion','recipe','harness','rig','assessment']:
        assert prior[k]==here[k],k
    assert here['from_tray']and here['controller']==program['assembly']['finish/continuous.cpp']
    inp=read(p/'input.json')
    assert not any(inp[k]for k in ('reuse','branch','parent','entry_only','pickup_only','from_grasp'))
    cur=lines(p/'finish/trajectory.csv.forces');assert any(int(i['index'])==int(last)for i in cur)
    offset=sum(int(i['steps']) for i in cur if 0<=int(i['index'])<int(j))
    stage=sum(int(i['steps']) for i in cur if int(j)<=int(i['index'])<=int(last))
    check={}
    for name,label,w,h in [('2.f64','',22,1),('thread.f64','m2_steps.f64',18,1),
        ('trace.csv.guard','trajectory.csv.guard',78,32),('trace.csv.sensing','trajectory.csv.sensing',14,32),
        ('trace.csv.poses','trajectory.csv.poses',31,1),('trace.csv.mesh','trajectory.csv.mesh',4,1)]:
        pre=int(reg['pre_steps'])//h;now=offset//h
        baseline=q/'finish'/label if label else a/name
        full=p/'finish'/label if label else g/name
        A=reference_rows(old,t,baseline,w,0,pre);B=get(old,f/name,w)
        X=reference_rows(v,t,full,w,0,(offset+stage)//h)
        assert len(X)==(offset+stage)//h and len(A)==pre
        assert hashlib.sha256(B).hexdigest()==ref['streams'][name]['sha']
        first=diff(A,X[:now]);local=diff(B,X[now:])
        check[name]=dict(steps_before=now,steps_here=len(X)-now,prior_equal=first==pre==now,
           before_common=first,stage_common=local,stage_equal=local==len(B)==len(X)-now,
           reference=ref['streams'][name]['sha'],observed=hashlib.sha256(X[now:]).hexdigest())
    data=dict(v=v,t=t,old=old,controller=registered(v),primary=sha(o/'登记.json'),reference=sha(c/'登记.json'),
        input=sha(p/'input.json'),sample=sha(r),version_differences=controller_difference(program,prev['assembly'],reg['program']),
        original_solver=solver(prev),current_solver=solver(program),steps_before=offset,steps_here=stage,signals=check,
        continuous_measured_match=all(b['prior_equal']and b['stage_equal']for b in check.values()),
        program_equal=not controller_difference(program,prev['assembly'],reg['program']),grants_score=False,
        reader=sha(Path(__file__)))
    write(o/'起扣逐步核对.json',data)
    print(v,t,offset,stage,data['continuous_measured_match'],list(data['version_differences']))
if __name__=='__main__':
    assert __debug__;test(*sys.argv[1:])
