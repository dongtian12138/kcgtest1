"""Evaluate a force-limited pace without changing the safety supervisor.
For the working arc, preserve the short-stroke acceleration exactly, insert
a constant-rate interval inside the L corridor, decelerate with the mirrored
half of that ramp. Unused commanded angle is not accumulated. No phase or
contact truth enters the control path. The conservative variant stops adding
angle at the existing 26.2 N squeeze allocation. All results are diagnostic.
"""
import os,sys,inspect
from pathlib import Path
import 柔顺转角 as ref
from 几何 import once
def revise(src,style):
    raw=ref.turn(src)
    if style=='soft':
        return once(raw,'(tripod::limit-tripod::max3(reg.model.risk))/\n                        (tripod::limit-21.4)',
                         '(26.2-tripod::max3(reg.model.risk))/\n                        (26.2-21.4)')
    if style!='cruise':raise ValueError(style)
    raw=once(raw,'''            v[1]*=std::sqrt(span/v[2]);
            v[2]=span;table=scheduled.data();''','''            // Keep the original stroke limit. The two shoulders take
            // the same time as in the command-limited comparison.
            const double start_time=v[1]*std::sqrt(span/v[2]);
            v[1]=start_time+(v[2]-span)*start_time/(1.875*span);
            table=scheduled.data();''')
    raw=once(raw,'if(mode!=6 || r[2]<=0. || r[2]>17.500000001)','if(mode!=6 || r[2]<=0. || r[2]>table[COL*(at+8)+7]+1.e-9)')
    raw=once(raw,'                double virtual_time=moving,scale_time=1.;', '''                const bool working=support && j==pivot+15;
                const double width=working?17.5:r[2];
                const double ramp_time=working?r[1]/(1.+(r[2]-width)/(1.875*width)):r[1];
                const double cruise=working?r[1]-ramp_time:0.;
                const double peak_rate=1.875*width/ramp_time;
                auto angle_at=[&](double g){
                    if(g<.5*ramp_time)return width*smooth(g/ramp_time);
                    if(g<.5*ramp_time+cruise)return .5*width+peak_rate*(g-.5*ramp_time);
                    return width*smooth((g-cruise)/ramp_time)+peak_rate*cruise;
                };
                double virtual_time=moving,scale_time=1.;''')
    raw=once(raw,'const double envelope=r[2]*smooth((moving+.5*brake_time)/r[1]);','const double envelope=angle_at(moving+.5*brake_time);')
    raw=once(raw,'                const double u=std::clamp(virtual_time/r[1],0.,1.);\n                const double requested_rate=r[2]*30.*u*u*(1.-u)*(1.-u)/r[1];',
        '''                ramp=angle_at(virtual_time)/r[2];
                const double reduced=virtual_time-std::clamp(virtual_time-.5*ramp_time,0.,cruise);
                const double u=std::clamp(reduced/ramp_time,0.,1.);
                const double requested_rate=width*30.*u*u*(1.-u)*(1.-u)/ramp_time;''')
    return raw
def execute(m,r,s,dest,style):
    q=inspect.getsource(ref.run)
    q=q.replace("'compliant'",repr(style)).replace("'compliant/run.json'",repr(style+'/run.json'))
    env=dict(vars(ref),__file__=__file__,turn=lambda x:revise(x,style))
    # Distinct work tree for each branch. Every earlier command is restored
    # from the exact same Station; drift is compared after the experiment.
    exec(compile(q,'<load-line>','exec'),env)
    env['run'](m,r,s,dest)
if __name__=='__main__':
    assert __debug__;execute(*[Path(v).resolve()for v in sys.argv[1:5]],sys.argv[5])
