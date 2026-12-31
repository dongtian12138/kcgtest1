"""Counterfactual gripper landing after an inconclusive loaded stroke.
This unregistered experiment has no right to approve a primary run."""
from 支点 import *
import math
from 策略 import policy as previous
from 续到撤手 import once
from 同参核查 import procedure
from 受力全窗 import raw,COLS,worst
from 同握验算 import digest
import numpy as np,短段,同握反证 as test
def policy(u,name):
    assert name in ('centered','flat_hold')
    m=previous(u,'bounded');k='finish/continuous.cpp'
    if name=='flat_hold':
        h='control/load_guard.hpp';a='                if(closing&&first)base=nominal;'
        m[h]=once(m[h],a,'''                // Do not interpret all wrist torque as tangential load on
                // a smooth barrel. Hold the acquired grip while rotating.
                if(flat_finish&&x.close&&!x.proof)nominal=19.6;
'''+a)
        return m
    a='            window_start=channel.center+sense*.5*r[7]*rad;'
    s=once(m[k],a,a+'''
            // Place the next resisted short stroke about the centre.
            // Only move the empty hand, never twist an attached plug
            // in order to adjust the landing.
            if(sense>0. && !reverse_next && !reg.active && !reg.off_crown &&
               !bridge.bad && !clamp.challenge.violation && high_work()){
                const double extent=std::min(r[7],12.+last_unload[10]);
                window_start=channel.center+.5*extent*rad;
            }''')
    a='''        if(mode==6 && r[2]>0. && flat && clamp.challenge.active &&
           !clamp.challenge.violation && clamp.challenge.moving.n==180 &&
           clamp.challenge.moving.m>3.*reference.sm){'''
    m[k]=once(s,a,'''        const bool short_landing=mode==6 && r[2]>0. && engaged &&
            clamp.challenge.active && !clamp.challenge.violation &&
            std::abs((a.goal[5]-channel.center)/rad-.5*(12.+last_unload[10]))<1.e-6;
        if(short_landing || (mode==6 && r[2]>0. && flat && clamp.challenge.active &&
           !clamp.challenge.violation && clamp.challenge.moving.n==180 &&
           clamp.challenge.moving.m>3.*reference.sm)){''')
    return m

def choose(u,v,t,rule):
    f=u/v/'新策略/联试整程/整程'/t/'finish'
    w=[r for r in table(f/'trajectory.csv.regrasp')if r['valid']==r['balanced']==r['work']=='1'and r['release']=='0']
    events=table(f/'trajectory.csv.events')
    stages=table(f/'trajectory.csv.forces')
    prior=[int(r['turn'])for r in w]
    # A previous unresolved, fully loaded grip followed by actual protection.
    j=next((k for k in prior if any(k+15<=int(e['index'])<=k+20 and int(e['event'])>0 for e in events)),None)
    if j is None:return None
    if rule=='flat_hold':j+=15
    start=sum(int(x['steps'])for x in stages if 0<=int(x['index'])<j)
    before=sum(int(x['steps'])for x in stages if j<=int(x['index'])<j+8)
    return dict(tag=t,stage=j,open=j+5,stable_prefix=before,offset=sum(int(x['steps'])for x in stages if 0<=int(x['index'])<j),
          rev=sum(x['record']=='turn'and float(x['command_deg'])<0 and int(x['index'])<j for x in table(f/'trajectory.csv.policy')),
          station=sha(f/('trajectory.csv.at_'+str(j))),selection='preceding valid work without release before an alarm')
def prepare(u,v,name):
    短段.make(u,name,policy(u,name))
    for c in read(BASE.parent/v/'统一登记.json')['cases']:
        z=procedure(test.prepare,policy=policy,pick=choose)(u,v,name,name,c['tag'],int(name=='centered'))
        if z:print(z.stem)
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]);v=sys.argv[3];name=sys.argv[4]
    if sys.argv[2]=='prepare':prepare(u,v,name)
    if sys.argv[2]=='run':test.launch(u,v,name,sys.argv[5])
    if sys.argv[2]=='read':
        from 回读测功 import observe
        from 指令与驱动 import raw
        plan=read(OUT/'同握反证'/v/name/(sys.argv[5]+'_登记.json'))
        t=plan['selection']['tag'];j=plan['selection']['stage']
        model=u/v/'新策略/联试整程/A/模型'
        req=read(model.parents[1]/'整程'/t/'finish/request.json')
        ref=req['corridor']['parameters'][1];r=math.degrees(ref)
        d=test.root(u,v)/name/sys.argv[5]/'记录'
        a=raw(d/'trace.csv.sensing',14)
        old=a[a[:,1]==j,10][0]-r;span=a[a[:,1]>=j+15,10]-r
        assert len(span)and max(abs(span))<=.5*req['actions'][j][2]+1.e-5
        print('first and next offsets',old,span[0],'range',min(span),max(span))
        procedure(test.report,measure=observe)(u,v,name,sys.argv[5])
