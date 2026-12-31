"""Identify the first point at which the stroke-level work condition
could change a command. A failed trajectory is never reassigned. Run the
new program from the tray for the final comparison."""
from 支点 import *
from 指令与驱动 import raw
from 单次做功 import generate
import math,numpy as np
def diagnose(u,group,key,final=False):
    area=u/'统一闭环'/group/key/'记录'
    file=lambda k:area/('trace.csv.'+k)
    def rows(k):return table(file(k))
    previous=u/'统一闭环/实验/proportional/原提案.json'
    revised=u/'统一闭环/实验/stroke/原提案.json'
    a=read(previous);b=read(revised);src='finish/continuous.cpp'
    assert set(a)==set(b)and [k for k in a if a[k]!=b[k]]==[src]
    proto=(previous.parent/'模型'/src).read_text()
    assert generate(proto)==(revised.parent/'模型'/src).read_text()
    # Search *all* control uses of the work condition. The separate
    # preload check and per-grasp energy criterion remain independent.
    uses=[z.strip()for z in proto.splitlines()if 'high_work()'in z]
    assert len(uses)==3 and ['inspect' if 'provisional.'in z else 'settle'if'!high_work()'in z else 'decision'for z in uses]==['inspect','settle','decision']
    assert 'attained()'in proto[proto.index('const bool inspect_open'):proto.index('bool center_open=')]
    opened={int(x['turn']):x for x in rows('regrasp')};qual={int(x['turn']):x for x in rows('qualification')}
    pulses={int(x['turn']):x for x in rows('reserve')};offsets={int(x['index']):x for x in rows('lock')}
    data=raw(file('sensing'),14);checks=[]
    for j in sorted(opened):
        if j not in qual or j not in pulses or j not in offsets:
            if final:raise ValueError(('missing',j))
            continue
        q=qual[j];x=opened[j];p=pulses[j]
        if p['active']!='1':continue
        n=int(q['challenge_n']);extra=int(q['settle_blocks'])
        if n!=600:
            assert x['valid']==x['release']=='0';continue
        t=data[data[:,1]==j+2][:600]
        if len(t)<600:
            assert not final;continue
        base=float(offsets[j]['open_Nm']);sigma=float(offsets[j]['sigma_Nm'])
        service=.55+3*sigma
        above=float(q['actual_work_J'])>float(q['required_J'])
        eff=float(t[180:360,3].mean())-base
        assert abs(eff-float(q['moving_Nm']))<1.e-8
        work=float(np.dot(np.deg2rad(-np.diff(t[:,5])),.5*(t[1:,3]+t[:-1,3])-base))
        E=service*math.radians(max(0.,t[0,5]-t[-24:,5].mean())+.20)
        originally=eff>service and above
        new=eff>3.*sigma and above
        assert originally==bool(int(q['above_work']))
        settle=bool(extra and work>E and 3.*sigma<eff<=service)
        optical=bool(originally!=new and q['beyond_detent']=='1')
        eligible=bool(optical and q['condition']=='1'and q['eligible']=='1')
        checks.append(dict(turn=j,mid_Nm=eff,work_Nm=float(q['actual_work_J'])/float(q['required_J'])*service,
             shift_at_settle=settle,possible_view_change=optical,possible_grant_change=eligible,
             former=originally,single=new,extra=extra,observed_release=x['release']=='1'))
    changed=[k['turn']for k in checks if k['shift_at_settle'] or k['possible_view_change']]
    if final:
        assert (area/'receipt.json').is_file() and not read(area/'run.json')['warnings']
        write(OUT/'程序触发'/group/(key+'.json'),dict(case=key,old=sha(previous),candidate=sha(revised),
             primary=False,raw=sha(file('sensing')),evidence=sha(area/'receipt.json'),algorithm=sha(Path(__file__)),
             records=checks,command_candidates=changed,report_only=True))
    print(key,len(checks),'work differences',[k['turn']for k in checks if k['former']!=k['single']],'possible decision changes',changed)
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1])
    for group in ['实验/proportional','同握反证/G11/proportional']:
        for p in sorted((u/'统一闭环'/group).glob('A_L*/记录')):
            diagnose(u,group,p.parent.name,(p/'run.json').is_file())
