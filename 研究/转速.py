"""Replace only the supported turn's motion. The release vote is independent."""
def rate(key,c,replace):
    if key=='慢行':
        # One staggered pawl pitch over 4 filter time constants+sensor age+brake.
        # r[1] is time at MEAN speed. The quintic's maximum slope is 1.875.
        c=replace(c,'        const double thrust=mode==6?', '''        std::array<double,24> slow{};
        if(support){
            std::copy_n(r,24,slow.begin());
            const double limit=across::tooth/(4.*.045+.010+.5*.180);
            slow[1]=std::max(r[1],1.875*std::abs(r[2])/limit);
            r=slow.data();N=std::lround(r[1]/dt);
        }
        const double thrust=mode==6?''')
    if key in ('阻矩降速','轴压降速'):
        # One thumb-sized change of variable to the planned trajectory.
        # The scalar is 1 in free travel and tends to the proof/drive speed ratio
        # as load rises. Brake duration is scaled with it, never shortened.
        c=replace(c,'        double brake_start=-1.;','''        double brake_start=-1.,phase_s=0.,pace=1.;''')
        signal='(f[5]*.001-reference.ref_m)/.715' if key=='阻矩降速' else '(f[2]-reference.ref_f)/thrust'
        c=replace(c,'                const double moving=std::max(0.,age-build_time);', '''                double moving=std::max(0.,age-build_time);
                if(support && moving>0.){
                    // Feedback changes only the clock and the matching lead speed.
                    // Bound the command rate by the reference 3.75 degree proof.
                    if(brake_start<0. && delivered){
                        const double demand='''+signal+''';
                        const double floor=std::min(1.,(360./96.)/2.25*r[1]/r[2]);
                        pace=std::max(floor,1.-smooth(demand));
                    }
                    phase_s+=dt*pace;
                    moving=phase_s;
                    if(i+1==N && moving<r[1])++N;
                }''')
        c=replace(c,'double speed=requested_rate*scale_time;', 'double speed=requested_rate*scale_time*pace;')
    if key=='顺轴':
        # Give the axial actuator the ability to follow the rising hand at the
        # onset of slip. No further squeeze is requested as resistance builds.
        c=replace(c,'''v=std::clamp((7.62/360.)*speed+.26*(target+reference.ref_f-f[2])
                            +.65*(a.goal[2]-sensor.q[2]),-r[5],r[5]);''','''const double drift=a.goal[2]-sensor.q[2];
                    const double advance=.26*(target+reference.ref_f-f[2]);
                    v=drift+std::clamp(advance,-2.*r[5],r[5]);''')
    return c
