"""Candidate for an unloaded, tactile registration cycle only.
Use the gap from the three-point mean to the rearmost reconstructed
contact, within a single Hall increment of differential axial travel.
All protective tests, fallback and native checks remain unchanged."""
from 指令 import once
def register(s):
    # Match the same admissible set for normal entry and for a saved
    # activation, including the existing original fixed positions.
    k='    int shoulder=-1;'
    s=once(s,k,'''    constexpr double hall_z=78.03*tripod::tick;
    const auto grip_height=[](double v){
        return v==26.6 || (v>=27.8000 && v<=27.8000+hall_z);
    };
'''+k)
    s=once(s,'(mark.chosen==26.6||mark.chosen==27.8000)','grip_height(mark.chosen)')
    s=once(s,'(mark.chosen!=26.6 && mark.chosen!=27.8000)','!grip_height(mark.chosen)')
    k='        if(mode==12)mark.begin(a.goal[2],a.digits);'
    s=once(s,k,'''        // Before the new registration. Repeated unresolved
        // progress and lost purchase are independent requirements.
        const bool unresolved=mode==12 && mark.high && mark.bearing &&
            mark.chosen>26.6 && !mark.reject && touch.lost && !attained() &&
            mark.increment<=trial.quant && !reg.off_crown && !reg.active && !bridge.bad;
'''+k)
    k='''                            loaded<<j<<','<<step<<','<<mark.advance<<','<<mark.increment<<','<<mark.dispersal
                                  <<','<<mark.chosen<<','<<27.8000<<std::endl;
                            shoulder=j+3;
                            mark.chosen=27.8000;'''
    return once(s,k,'''                            // With no resolvable feed on the next independent
                            // reading, use the least advanced pad as the datum.
                            // The measurement and the proof remain untouched.
                            const double lag=(tripod::max3(mark.cumulative)-
                                     tripod::avg(mark.cumulative))/std::max(1.,mark.samples);
                            const double shift=unresolved && mark.samples>=60. &&
                                 mark.increment<=trial.quant ?
                                 std::clamp(lag,0.,hall_z):0.;
                            const double placement=27.8000+shift;
                            loaded<<j<<','<<step<<','<<mark.advance<<','<<mark.increment<<','<<mark.dispersal
                                  <<','<<mark.chosen<<','<<placement<<std::endl;
                            shoulder=j+3;
                            mark.chosen=placement;''')
