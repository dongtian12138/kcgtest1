"""Counterfactual only. Couple positive finger charging to the existing
wrist-speed fraction. Opening, protective withdrawal and limits are untouched.
Do not treat this proposal as the registered G12 controller."""
from 支点 import *
from 同握估计 import policy as reference
from 续到撤手 import once
import 短段
def policy(u,name):
    assert name in ('shared_rate','shared_rate_only')
    if name=='shared_rate':a=reference(u,'coherent')
    else:
        from 策略 import policy as base
        a=base(u,'bounded')
    k='finish/continuous.cpp';s=a[k]
    s=once(s,'            bool stop=false;\n            const auto packet=',
        '            double drive_fraction=1.;\n            bool stop=false;\n            const auto packet=')
    token='                    removed+=(1.-fraction)*std::max(0.,ramp-previous_ramp);'
    s=once(s,token,'                    drive_fraction=scale_time*fraction;\n'+token)
    token='                load_report=reg.update(rcv);'
    a[k]=once(s,token,token+'''
                // When the drive throttles, scale the original positive
                // rate cap with it. Never clip relief or change an alarm.
                if(!reg.active && drive_fraction<1.)for(int k=0;k<3;k++)
                    load_report.act[k]=std::min(load_report.act[k],
                        previous_command[k]+tripod::dt*.035*drive_fraction);
''')
    return a
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]);name=sys.argv[2]
    短段.make(u,name,policy(u,name))
