"""Mechanism-level proposals. Only sensor and command history can enter
the online policy. Names are offline ablations, never case selectors."""
from pathlib import Path
from 支点 import *
from 续到撤手 import once
def progress(s):
    a='            reverse_next=mark.count>=2. && mark.advance<1.+.35 && mark.stalled>0. &&'
    s=once(s,a,'''            // A queued rewind and the next operating load share a
            // direction decision. Use the newest already observed turn.
            bool feeding=false;
            for(int k=j-1;k>=0;k--)if(table[k*COL]==6.){
                const auto* prev=out+k*COL;
                feeding=prev[16]>0. && prev[0]==0. && prev[19]>=.35 && !loaded_drag;
                break;
            }
            reverse_next=!feeding && mark.count>=2. && mark.advance<1.+.35 && mark.stalled>0. &&''')
    return s
def cap(s):
    anchor='    std::vector<double> scheduled;'
    s=once(s,anchor,anchor+'''
    std::array<bool,3> unload_only{};
''')
    a='            views=-2;positive_gap=false;moving_estimate=0.;reserve_guard={};early_brake=false;motion.begin();'
    s=once(s,a,a+'\n            unload_only={};')
    a='                load_report=reg.update(rcv);'
    return once(s,a,a+'''
                // Once a finger has had to pay out under load, avoid
                // re-storing the same displacement during this stroke.
                if(!reg.active && flat && support)for(int h=0;h<3;h++){
                    if(reg.model.risk[h]>26.2)unload_only[h]=true;
                    if(unload_only[h])load_report.act[h]=std::min(load_report.act[h],previous_command[h]);
                }''')
def policy(U,name):
    m=U/'V10/新策略/联试整程/A/模型';k='finish/continuous.cpp'
    s=(m/k).read_text()
    if name=="aba":
        from 定角压力 import experiment
        return {k:experiment(s)}
    if name in ("power","fixed","power_fixed"):
        from 驱动 import power,fixed
        g="control/load_guard.hpp";p={k:progress(s)}
        if "power" in name:p[k]=power(p[k])
        if "fixed" in name:p[g]=fixed((m/g).read_text())
        return p
    if name=="uniform":
        from 驱动 import power,uniform
        return {k:uniform(power(progress(s)))}
    if name=='single':
        from 驱动 import power,uniform
        from 单握 import one_grip
        return {k:one_grip(uniform(power(progress(s))))}
    if name=='compact':
        from 驱动 import power,uniform,shorter
        from 单握 import one_grip
        return {k:shorter(one_grip(uniform(power(progress(s)))))}
    if name in ("sight","brief"):
        from 视野 import generator
        w='finish/光学接口.py'
        code=policy(U,'compact'if name=='brief'else 'single')
        code[w],code[k]=generator((m/w).read_text(),code[k])
        return code
    if name=='bounded':
        from 执行约束 import bounded
        w='finish/光学接口.py'
        code=policy(U,'brief')
        code[w],code[k]=bounded(code[w],code[k])
        return code
    if name=='baseline'  :return {k:s}
    if name=='feed':return {k:progress(s)}
    if name=='monotone':return {k:cap(progress(s))}
    raise ValueError(name)
