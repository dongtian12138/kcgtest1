"""Unbroken, ungraded from the penultimate hold or from the final turn.
Verify the physical prefix, CAD screen, final measured pose and 3 s hold.
Keep the identification of the pressure library distinct.
"""
from 进度 import *
from 接触扇区 import get
from 临界复算 import sources
from 起点与独立整程 import diff
from 控制身份 import registered,identity
from 分支复查 import audit
from 步间界限 import pilot
def evaluate():
    v='P60';t='C_L09'
    full='同抓/phase_grid/pivot_rim/C_L09_208_213'
    sub='同抓/phase_grid+sector_load/pivot_rim/C_L09_209_211'
    old='同抓/phase_grid/sector_load/C_L09_208_213'
    ports=[D/v/tag/'记录' for tag in (full,sub,old)]
    docs=[O/v/(tag+'.json')for tag in (full,sub,old)]
    for d,q in zip(ports,docs):
        assert not read(q)['scored']and read(q)['receipt']==sha(d/'receipt.json')
        assert read(d/'receipt.json')['registration']==sha(d.parent/'登记.json')
        assert read(q)['entry']==read(d.parent/'登记.json')
    first,tail,prior=ports
    x,y,out=[read(d)for d in docs]
    k='finish/trajectory.csv.at_208'
    assert x['entry']['signals'][k]==out['entry']['signals'][k]==sha(paths('P65',t)[0]/k)
    for suf in ('','.ctrl'):
        assert sha(first/('trace.csv.rest_209'+suf))==y['entry']['signals']['finish/trajectory.csv.at_209'+suf]
    assert identity(v,x['entry']['program'])==identity(v,y['entry']['program'])==registered('P68')
    sharing=[]
    n=int(lines(first/'trace.csv.forces')[0]['steps'])
    for f,width,hop in sources:
        a,b,c=[get(v,u/f,width)for u in ports]
        prior_common=diff(a,c)
        offset=n if hop==1 else int(np.searchsorted(a[:,0],b[0,0]))
        repeat=diff(a[offset:offset+len(b)],b)
        assert len(b)==repeat and prior_common>=offset
        sharing.append(dict(file=f,prior_common=prior_common,short=repeat,start=offset,hop=hop))
    states=get(v,first/'thread.f64',18);f=get(v,first/'2.f64',22)
    gates=audit(v,first,f,x)
    assert not read(first/'run.json')['warnings'] and len(states)==len(f)==x['steps']
    z,=lines(first/'trace.csv.qualification');exit_line=lines(first/'trace.csv.departure')[-1]
    assert z['current']=='1' and z['challenge_n']=='600' and float(z['actual_work_J'])>float(z['required_J'])
    assert int(exit_line['packets'])==720 and float(exit_line['min_motion_mm'])>=38.9 and exit_line['observed']=='CLEAR'
    assert gates['unobstructed'] and not gates['alerts_count'] and not f[-23040:,[4,10,16,9,15,21]].any()
    assert (states[-23040:,[9,10,14]]>0).all()and (states[:,13]==128).all()
    assert json.loads((first/'camera/optics.jsonl').read_text().splitlines()[-1])['compatible']
    geometry=O/v/'分段余量'/('-'.join(full.split('/'))+'.json')
    if not geometry.is_file():sp.run([sys.executable,'-B','短段净空.py',v,t,full],check=True)
    g=read(geometry);assert g['trace']==sha(docs[0])
    b=pilot(v,t,full,210)
    valid=bool(g['eligible_distal_screen'] and b['within_sample_box_clear'])
    data=dict(program=registered('P68'),code=sha(Path(__file__)),official=False,supply=t,trigger=208,
        original_solver=spec(v)['assembly']['physics/coupling.hpp'],main_solver=spec('P68')['assembly']['physics/coupling.hpp'],
        source=sha(docs[0]),reference=sha(docs[2]),transfer=sha(docs[1]),continuous_steps=x['steps'],coverage=gates,
        same=sharing,work_J=float(z['actual_work_J']),required_J=float(z['required_J']),min_stop_N=states[-23040:,10].min(),
        min_thread_N=states[-23040:,9].min(),departure=exit_line,peak=x['peak'],mean100=x['mean100'],arm_clearance=g,
        sweep=b,short_verified=valid)
    write(O/'P68/正旋至撤手.json',data)
    print('ungraded full last grip',x['steps'],np.round(x['peak'],3),'hold',round(data['min_stop_N'],4),'clearance',g['lower_mm'],valid)
if __name__=='__main__':assert __debug__;evaluate()
