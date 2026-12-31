"""Candidate controls replacing equal-share extrapolation and independent
wrist/finger charging. No load, pose or success channel from the solver."""
from 支点 import *
import 协同限速
from 续到撤手 import once
from 单握 import swap
import numpy as np

def nominal(mean,band):
    c=(np.asarray(mean)-band)*(.45*.0236/.120)
    if min(c)<=0:return 0.
    return min(float(c.sum()),2.*float(c.sum()-max(c)))

def assign(s):
    return swap(s,'        // 0.12 m nominal gauge coefficient','    bool eligible(double band)', '''        // Nominal grip allocation only. Traction cannot be inferred
        // from bridge moments. Confirm it with the measured stroke.
        // No digit can be credited for more than the other two combined.
        const double weak=tripod::min3(mean)-band;
        if(weak<=0.)return 0.;
        const double available=3.*(tripod::avg(mean)-band);
        const double largest=tripod::max3(mean)-band;
        const double spread=std::min(available,2.*(available-largest));
        return tripod::mu*(.001*tripod::radius)*spread/.120;
    }
''')
def policy(u,name):
    if name=='stroke':
        from 单次做功 import generate
        a=policy(u,'proportional')
        a['finish/continuous.cpp']=generate(a['finish/continuous.cpp'])
        return a
    assert name in ('pooled','scaled','poolrate','proportional','shared_rate')
    k='finish/continuous.cpp'
    if name=='pooled':a=协同限速.reference(u,'coherent')
    else:a=协同限速.policy(u,'shared_rate')
    if name in ('proportional','scaled'):
        old='''                    load_report.act[k]=std::min(load_report.act[k],
                        previous_command[k]+tripod::dt*.035*drive_fraction);'''
        new='''                    if(load_report.act[k]>previous_command[k])
                        load_report.act[k]=previous_command[k]+drive_fraction*
                           (load_report.act[k]-previous_command[k]);'''
        a[k]=once(a[k],old,new)
        a[k]=once(a[k],'scale the original positive\n                // rate cap with it.','scale the actual positive\n                // position increment with it.')
    if name in ('pooled','poolrate','proportional'):a[k]=assign(a[k])
    return a
