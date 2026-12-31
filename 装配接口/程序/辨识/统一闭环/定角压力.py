"""Falsification of an in-grip change in support: same wrist angle and
digit targets, two unload directions, original protection at all times.
This diagnostic terminates before opening or any decision."""
from 支点 import *
from 续到撤手 import once
from 指令与驱动 import raw
import math,numpy as np
def experiment(s):
    # Keep the entire approach and all 600 original packets. Hold the
    # applied torque angle over the original time allocated to relief.
    a='                if(mode==5&&test.active&&age>brake_end&&!test.violation)'
    s=once(s,a,'                if(mode==5&&test.active&&age>brake_end+3.25&&!test.violation)')
    a='            if(test.active)N+=std::lround((transfer_j::duration+3.25)/dt);'
    s=once(s,a,'            if(test.active)N=std::lround((transfer_j::duration+3.25)/dt);')
    a='                if(test.active && transition.drain){'
    s=once(s,a,'''                if(test.active && age>off && !test.violation){
                    // First hold, then low support, then hold again.
                    const double period=age-off;
                    const double low=table[release.station*COL+19]+3.*reference.sf;
                    const double mixture=smooth((period-.75)/.75)-smooth((period-2.)/.75);
                    const double target=test.target+mixture*(std::min(test.target,reference.ref_f+low)-test.target);
                    const double v=std::clamp(r[3]*(f[2]-target),-r[4],r[4]);
                    a.goal[2]=std::clamp(a.goal[2]+dt*v,start[2],start[2]+r[5]);
                    a.goal[5]=start[5]-test.travel*rad;
                }else if(test.active && transition.drain){''')
    a='                load_report=reg.update(rcv);'
    s=once(s,a,a+'''
                if(!reg.active && mode==5 && test.active && age>transfer_j::duration+.1*settle_blocks){
                    for(int h=0;h<3;h++){
                        // Hold the grip except for genuine protective relief.
                        load_report.act[h]=(reg.model.risk[h]>26.2)?
                          std::min(previous_command[h],load_report.act[h]):previous_command[h];
                    }
                }''')
    return s
def inspect0(U,tag,at):
    p=U/'统一闭环/实验/aba'/(tag+'_'+str(at)+'_'+str(at+2))/'记录'
    old=U/'统一闭环/来源'/tag
    source=OUT/'短段/aba'/(p.parent.name+'.json');v=read(source)
    r=v['signals']['reserve'][-1];lk=v['signals']['lock'][-1]
    rows=table(p/'trace.csv.forces');assert len(rows)==3
    first=sum(int(b['steps'])for b in rows[:2])
    f=raw(p/'trace.csv.sensing',14);s=f[f[:,1]==at+2]
    height=raw(p/'thread.f64',18)[first:];hand=raw(p/'2.f64',22)[first:]
    initial=int(v['streams']['2.f64']['unchanged'])
    print(tag,at,'identical through',initial,'required',first+19200)
    assert initial>=first+19200 and r['active']=='1'
    assert len(s)==1380
    ret=[]
    for sec in [3.25,4.5,5.75]:
        x=s[int(sec*240)-24:int(sec*240)]
        a=x[:,2:4]-np.array([float(lk['open_N']),float(lk['open_Nm'])])
        ret.append(dict(force=float(a[:,0].mean()),moment=float(a[:,1].mean()),angle=float(x[:,5].mean()),
            force_pp=float(np.ptp(a[:,0])),moment_pp=float(np.ptp(a[:,1])),wrist_angle_pp=float(np.ptp(x[:,5])),
            command=x[-1,11:14].tolist(),ring_angle_deg=math.degrees(float(hand[int(7680*sec)-1,3])),
            stop_N=float(height[int(7680*sec)-1,10])))
    A,B,E=ret
    dF=.5*(A['force']+E['force'])-B['force'];dM=B['moment']-.5*(A['moment']+E['moment'])
    doc=dict(source=sha(source),sample=sha(p/'trace.csv.sensing'),code=sha(Path(__file__)),windows=ret,
        dF=dF,dM=dM,F_recovery=E['force']-A['force'],M_recovery=E['moment']-A['moment'],step_count=len(height),score=False)
    write(OUT/'压力观察'/source.name,doc)
    print('A,B,A',[[round(w[k],4)for k in ['force','moment','angle','stop_N']]for w in ret], 'dF dM',round(dF,4),round(dM,4))
if __name__=='__main__':inspect0(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
