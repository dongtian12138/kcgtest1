"""Plan the angular sector around the upcoming loaded drive. The same
measured clearance and encoder limits constrain every attempt. A re-grip
is never granted extra evidence on the basis of commanded travel."""
from 指令 import once
def sector(s):
    # A previously engaged high-purchase grip remains eligible for its
    # chosen start. Place the immediately preceding clear regrasp on the
    # measured edge only if the following interval can reach compression.
    k='        std::array<double,COL> rewind{};'
    s=once(s,k,'''        if(mode==3 && engaged && r[7]>0. && steering[0]==1. &&
           channel.valid && !reverse_next && !reg.active && !bridge.bad &&
           !mark.high && mark.bearing && !touch.useful && !reg.off_crown){
            // The measurement for the *new* grip is not yet available.
            // Predict up to two nominal strokes from the previous mark.
            const double lead=(7.62/360.)*r[7];
            if(mark.advance+2.*lead>=14.605-7.85){
                const auto* arm=p.servo.m;
                const auto* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                const double room=(p.servo.enc->qpos[6]-soft[12])/rad-4.;
                const double edge=std::min(28.,(a.goal[5]-channel.center)/rad+room);
                if(edge>0.)window_start=channel.center+edge*rad;
            }
        }
'''+k)
    s=once(s,'if(mode==3 && engaged && r[7]>0. && mark.high && touch.useful && channel.valid){',
              'if(mode==3 && engaged && r[7]>0. && mark.bearing && channel.valid){')
    s=once(s,'''                    const double wanted=sweep_limit+(steering[0]==1.?last_unload[10]:0.);
                    const double extent=std::min({motor,cable,wanted});''',
       '''                    // Never stop an observed power stroke merely
                    // because the old nominal movement was 28 degrees.
                    // The original short test and final unload retain
                    // their entire sector, including deceleration.
                    const double extent=steering[0]==1.?std::min(motor,cable):
                        std::min({motor,cable,sweep_limit});''')
    return s

def variant(mode,s):
    if mode=='individual_risk':
        from 均载分支观察 import candidate
        return candidate(s)
    if mode=='gate_readback':
        from 均载分支观察 import instrument
        return instrument(s)
    if mode=='reserve_work':
        # Counterfactual control input only. Do not change the reference
        # work, hold timer, acceptance gate or overload supervisor.
        return once(s,'const double target=service()*rad*(transfer_j::stroke+.20);',
                      'const double target=service()*rad*(transfer_j::stroke+.20)+.003;')
    if mode=='reenter_frame':
        # Direct assignment of the measured inclination instead of
        # interpolation from an earlier experimental frame.
        return s
    if mode=='return_on_rise':
        # One excess term, with the original deadband and displacement
        # limit. Do not wait for the slow proof channel to catch up before
        # releasing a fraction of the stored wrist twist. Do not end the
        # measurement early or relax the independent handoff test.
        return once(s,"""                        const double deficit=std::max(0.,required_moment()-approach_window.crest);
                        const double yield=transport*std::clamp((excess-width-deficit)/(4.*width),0.,1.);""",
                       """                        const double yield=transport*std::clamp((excess-width)/(4.*width),0.,1.);""")
    if mode=='brake_on_load':
        # Braking needs neither proof of success nor the slower
        # stationary confirmation. Release still needs both.
        return once(s,"""                const bool at_limit=measured_start>=0. && recent_packets>=6 &&
                        recent_sum/6.>fixture_reference+3.*std::hypot(reference.sm,reference.sm);""",
                       """                // Stop adding drive at the observed resistance limit.
                // This does not set attained(), arm release, or relax the guard.
                const bool at_limit=support && flat && recent_packets>=6 &&
                        recent_sum/6.>required_moment();""")
    if mode=='survey_transfer':
        src=variant('fresh_rim',variant('float_interval',s))
        return once(src,'            release.station=j;',
            '''            // Consume the rearm stamp after a completed drive
            // reaches the intersection of the two pressure laws.
            // This never qualifies a turn, proof, or final opening.
            if(reg.reset>0. && flat && support && !reg.active && !bridge.bad){
                const double load=.003*tripod::radius*tripod::holding_radial*
                                  std::tan(tripod::working_flank());
                if(approach_window.crest-3.*reference.sm>=load)reg.reset=0.;
            }
            release.station=j;''')
    if mode=='float_interval':
        # Two independently quantized wrist heights can differ by one
        # encoder bin due to rounding alone. A measured rim travel that
        # overlaps the full collar float cannot establish load transfer.
        return once(s,'              mark.advance<2.*article::half;',
                   '''              mark.advance-trial.quant<=2.*article::half;''')
    if mode=='one_rearm':
        src=variant('fresh_rim',s)
        # Consume the current zero-load reset stamp at the end of the
        # first drive. The independent retry counter and history survive.
        return once(src,'            release.station=j;',
         '''            // The pressure command uses the last reset once.
            // The event, trip history and retry rule are unchanged.
            reg.reset=0.;
            release.station=j;''')
    if mode=='fresh_support':
        return variant('fresh_rim',s)
    if mode=='fresh_rim':
        # Invalidate the old placement on overload as before. A new
        # unloaded reference and independent rim observation end the veto.
        # Do not grant any credit towards proof, retries or release.
        a=s.index('                // Rim::sample has just latched one measurement.')
        b=s.index('mark.bearing && !reverse_next && !reg.active &&',a)
        assert 'if(reg.off_crown)' in s[a:b] and 'mark.chosen=tripod::barrel' in s[a:b]
        return s[:a]+'''                // After a verified reset, use the newly accepted
                // tactile datum on the same terms as any other grip.
                if(!settling && mark.phase==2. && !mark.reject){
                    reg.off_crown=0.;
                    if('''+s[b:]
    if mode=='axial_support':
        # Same tilt law, now enabled by three bending bridges; do not
        # wait for the separate 24-packet torque witness. This leaves
        # all motion qualification and hand-off conditions unchanged.
        return once(variant('axial_admittance',s),
          'touch.useful && !touch.lost && tripod::min3(bridge.smooth)>bridge.band()){',
          '!touch.lost && tripod::min3(bridge.smooth)>bridge.band()){')
    if mode=='axial_admittance':
        # One alternative to increasing pressure or reducing angular speed.
        # Move the centre of compliance to the registered pad plane.
        anchor='''            if(reg.anchored&&!reg.active&&((mode==6&&support)||(mode==5&&test.active))){
                for(int k=0;k<2;k++){'''
        s=once(s,anchor,anchor.replace('                for(int k=0;k<2;k++){',
              '                const double unshifted[]={a.goal[0],a.goal[1]};\n                for(int k=0;k<2;k++){'))
        end='''                    a.goal[k]+=dt*std::clamp(speed,-4.,4.);
                }
            }
            if(mode==6&&reg.anchored&&!support&&!reg.active){'''
        return once(s,end,'''                    a.goal[k]+=dt*std::clamp(speed,-4.,4.);
                }
                // Keep the mean feed. When the fingers oppose each other
                // axially, rotate about their common contact plane. Estimate
                // from the last available packet only. Preserve the original
                // speed, grip, work, load protection and end conditions.
                if(mode==6 && flat && support && channel.valid && !bridge.bad &&
                   touch.useful && !touch.lost && tripod::min3(bridge.smooth)>bridge.band()){
                    const auto& e=reg.model;
                    const double h=42.6, R=tripod::radius;
                    const double sigma=std::hypot(1000.*reference.sm,h*reference.sf);
                    const double signal=std::min(tripod::max3(e.axial),-tripod::min3(e.axial));
                    if(!e.uncertain && signal>3.*sigma/R){
                        tripod::V bias{};
                        for(int i=0;i<3;++i)
                            bias=tripod::sum(bias,tripod::scale(-2.*.26*(e.axial[i]-tripod::avg(e.axial))/(3.*R),tripod::t[i]));
                        const auto omega=tripod::apply(tripod::rot(sensor.q),
                            tripod::apply(tripod::rot(channel.offset),bias,true));
                        tripod::V q={a.goal[3],a.goal[4],0.};
                        const double limit=std::max(rad,tripod::norm(q));
                        auto w=tripod::sub(tripod::V{omega[0],omega[1],0.},tripod::scale(2.,q));
                        const double d=dt*std::min(1.,4.*rad/std::max(1.e-9,tripod::norm(w)));
                        auto next=tripod::sum(q,tripod::scale(d,w));
                        next=tripod::scale(std::min(1.,limit/std::max(1.e-9,tripod::norm(next))),next);
                        const double pivot[]={h*(q[1]-next[1]),h*(next[0]-q[0])};
                        for(int k=0;k<2;k++){
                            a.goal[k]=std::clamp(a.goal[k]+pivot[k],unshifted[k]-4.*dt,unshifted[k]+4.*dt);
                            a.goal[3+k]=next[k];
                        }
                    }
                }
            }
            if(mode==6&&reg.anchored&&!support&&!reg.active){''')
    if mode=='flank_pressure':
        # Unscored alternative to a fixed radial preload. Use the existing
        # side-wall pressure law on every supported drive. Keep recontact's
        # other use (permission for rapid torque evidence) exactly as before.
        assert s.count('tripod::recontact')==2
        s=once(s,'        tripod::recontact=unconfirmed_feed ||',
                 '        tripod::recontact=flat && support;\n        const bool early_evidence=unconfirmed_feed ||')
        return once(s,'tripod::recontact && recent_packets>=6?',
                      'early_evidence && recent_packets>=6?')
    if mode=='pace_all_load':
        # Diagnostic only. Use available torque for speed regulation
        # during every loaded approach, even before a stable angular
        # hold is established. Keep the independent guard unchanged.
        if 'const bool unresolved_drive='not in s:s=variant('tangent_equal',s)
        return once(s,'''                    if(unconfirmed_feed && touch.useful && !touch.lost &&
                       !reg.active && !bridge.bad && recent_packets>=6){''',
                     '''                    if(!reg.active && !bridge.bad && recent_packets>=6){''')
    if mode in ('lateral_release','approach_slow','tangent_equal','torque_yield','resultant_share'):
        from 承载减速 import regulate
        return regulate(variant('interval_grip',s),mode)
    if mode=='shared_drive':
        src=variant('interval_grip',s)
        return once(src,'                        const double lift=-(2./3.)*rad*turning_speed*tripod::radius*inertial[k];',
        '''                        // A compressed seal may need differential hand
                        // motion even as the common wrist drive comes to
                        // rest. Use remaining speed for redistribution,
                        // only when a low-pressure re-grip has used up
                        // its common load reserve. Preserve the zero-sum
                        // directions, angular budget and independent trips.
                        const double used=unresolved_drive && repeated_support &&
                            !mark.reject && measured>=compression ?
                            std::clamp((tripod::avg(e.risk)-26.2)/(27.6-26.2),0.,1.):0.;
                        const double rate=turning_speed+used*std::max(0.,transport-turning_speed);
                        const double lift=-(2./3.)*rad*rate*tripod::radius*inertial[k];''')
    if mode=='interval_grip':
        s=variant('observable_drive',s)
        return once(s,'''        // A wrist stroke can exceed the take-up allowance yet leave
        // less nominal feed than a pair of encoder readings can resolve.
        // Use this only to start a new purchase with less squeeze.
        // The wrist is NOT an observation of ring angle or insertion.
        const bool unresolved_drive=motion.n>=24 && motion.loading>=0. &&
            mark.increment<=trial.quant &&
            std::max(0.,motion.seen-across::tooth)*across::lead<=trial.quant;''',
        '''        // Is the nominal stroke compatible with a small rim reading?
        // Two quantized endpoints give a full bin of difference error.
        // Use the intervals only to start with lower pressure. A wrist
        // excursion is never evidence of ring rotation or insertion.
        const double projected=std::max(0.,motion.seen-across::tooth)*across::lead;
        const bool unresolved_drive=motion.n>=24 && motion.loading>=0. &&
            mark.increment<=trial.quant && projected<=mark.increment+trial.quant;''')
    if mode=='observable_drive':
        # For squeeze, the old angular exclusion and axial measurement
        # quantization belong in the same units. Preserve the independent
        # braking test, rearm and proof unchanged.
        if 'const bool rising=fast>'not in s:s=variant('bearing_transfer',s)
        key='        if(mode==6)axial_relief=false;'
        s=once(s,key,'''        // A wrist stroke can exceed the take-up allowance yet leave
        // less nominal feed than a pair of encoder readings can resolve.
        // Use this only to start a new purchase with less squeeze.
        // The wrist is NOT an observation of ring angle or insertion.
        const bool unresolved_drive=motion.n>=24 && motion.loading>=0. &&
            mark.increment<=trial.quant &&
            std::max(0.,motion.seen-across::tooth)*across::lead<=trial.quant;
'''+key)
        return once(s,'(repeated_support && measured<compression)',
                    '(repeated_support && (measured<compression || unresolved_drive))')
    if mode=='lagging_pad':
        from 口沿差动定位 import register
        return register(s if 'const bool rising=fast>'in s else variant('bearing_transfer',s))
    if mode=='fresh_landing':
        # Use one of the existing camera registrations. A long interval
        # of support before loss is not evidence of current support.
        if 'const bool rising=fast>'not in s:s=variant('bearing_transfer',s)
        return once(s,'            const double landing=entry+(touch.reliable()?0.:takeup);',"""            // Discard an old grip phase if independent tactile progress
            // is unresolved on repeated low-feed measurements and the
            // three-point purchase has since been lost. A new grasp then
            // uses the same one-flute take-up as first acquisition.
            const bool reset=touch.lost && mark.stalled>=2. &&
                 mark.increment<=trial.quant && !attained();
            const double landing=entry+(touch.reliable() && !reset?0.:takeup);""")
    if mode=='exchange_phase':
        # The optical return overrides the open-hand prediction. Change
        # its destination once the last purchase is no longer informative.
        if 'const bool rising=fast>'not in s:s=variant('bearing_transfer',s)
        return once(s,'            const double landing=entry+(touch.reliable()?0.:takeup);',"""            // Two unresolved rim readings by themselves do not say a
            // grasp is bad. Require independent loss of three-pad purchase
            // and no completed drive proof. Change the open placement by
            // half of the three-finger / eight-land sector, not the
            // measured ring angle or the available wrist travel.
            const bool lost_face=touch.lost && mark.stalled>=2. &&
                 mark.increment<=trial.quant && !attained();
            const double shift=lost_face?.5*hand_sector:0.;
            const double landing=entry+(touch.reliable()?0.:takeup)-shift;""")
    if mode=='reselect_land':
        # A previously useful purchase may already have failed before
        # the open rewind. Fall back to the existing alternate grasp
        # instead of rewarding it for the length of earlier support.
        if 'const bool rising=fast>'not in s:s=variant('bearing_transfer',s)
        return once(s,'                    if(touch.useful && touch.reliable()){','''                    // A measured loss of purchase overrides old span
                    // only when repeat rim samples cannot resolve feed.
                    // Reuse the ordinary alternate open-hand placement.
                    const bool worn=touch.lost && mark.stalled>=2. &&
                        mark.increment<=trial.quant && !attained();
                    if(touch.useful && touch.reliable() && !worn){''')
    if mode=='bearing_transfer':
        from 载荷回稳 import working
        return working(s if 'bool unsettled_grip=false;'in s else variant('continuous_feed',s))
    if mode=='continuous_feed':
        from 进口卸载 import carry,light_probe
        return carry(light_probe(variant('short_contact',s)))
    if mode in ('seal_transfer','short_contact'):
        from 载荷回稳 import crossing
        from 承载一致性 import short_bearing
        x=crossing(variant('rising_feed',s))
        return short_bearing(x) if mode=='short_contact' else x
    if mode=='rear_plane':
        from 后盘观测动作 import compose
        return compose(variant('light_probe',s))
    if mode=='carry_entry':
        from 进口卸载 import carry
        return carry(variant('light_probe',s))
    if mode=='light_probe':
        from 进口卸载 import light_probe
        return light_probe(variant('grip_timing',s))
    if mode in ('grip_timing','axis_timing'):
        from 载荷回稳 import before_seated
        from 进口卸载 import remember
        x=before_seated(variant('rising_feed',s))
        return remember(x) if mode=='axis_timing' else x
    if mode=='axis_hold':
        from 进口卸载 import remember
        return remember(variant('purchase_ramp',s))
    if mode=='purchase_ramp':
        from 载荷回稳 import before_drive
        return before_drive(variant('rising_feed',s))
    if mode=='retain_room':
        from 载荷回稳 import retain
        return retain(variant('rising_feed',s))
    if mode in ('guided_feed','rising_feed'):
        # Build-time source normalization only. The P73 numerical
        # checkpoint can test the same policy as the preceding sources.
        # Discard the earlier tentative regrasp patch in its entirety.
        from 进口卸载 import loaded,rise
        if 'const double allowed=repeated_support?'in s:
            from 公用 import cmodel
            base=(cmodel('P72')/'finish/continuous.cpp').read_text()
            assert variant('wrist_rise',base)==s
            s=base
        return (loaded if mode=='guided_feed'else rise)(variant('whole_contact',s))
    if mode=='pressure_axis':
        from 进口卸载 import loaded
        return loaded(s)
    if mode=='witness_span':
        return variant('spanning_axis',s)
    if mode=='spanning_axis':
        from 进口卸载 import span
        return span(s)
    if mode=='steady_axis':
        from 进口卸载 import consistent
        return consistent(s)
    if mode=='crest_line':
        from 进口卸载 import line
        return line(s)
    if mode=='crest_nose':
        from 进口卸载 import nose
        return nose(s)
    if mode=='whole_contact':
        from 承载一致性 import whole_contact
        x=variant('lead_guard',s) if 'bool axial_relief=false;' not in s else s
        return whole_contact(x)
    if mode=='crest_seek':
        from 进口卸载 import seek
        return seek(s)
    if mode=='crest_clear':
        from 进口卸载 import clear
        return clear(s)
    if mode=='crest_coast':
        from 进口卸载 import coast
        return coast(s)
    if mode=='crest_yield':
        from 进口卸载 import give
        return give(s)
    if mode=='early_drag':
        from 早期阻转 import early
        return early(s)
    if mode=='support_check':
        from 承载一致性 import select
        x=variant('lead_guard',s) if 'bool axial_relief=false;' not in s else s
        return select(x)
    if mode=='level_first':
        from 测功随载 import level_first
        return level_first(variant('wrist_rise',s))
    if mode=='wrist_rise':
        from 腕矩先行 import project
        return project(variant('measured_step',s))
    if mode=='measured_step':
        # A retreat in the next low-load reading cannot confirm positive
        # screw feed. Keep the same re-contact law for negative increments.
        return once(variant('advance_budget',s),
              'std::abs(mark.increment)<=trial.quant','mark.increment<=trial.quant')
    if mode=='advance_budget':
        from 入口失步 import extend_turn
        return extend_turn(variant('feed_float',s))
    if mode in ('feed_retry','float_open','feed_float'):
        from 重复受载 import retouch,share_recovery
        x=variant('forward_budget',s)
        if mode in ('feed_retry','feed_float'):x=retouch(x)
        return share_recovery(x) if mode!='feed_retry' else x
    if mode=='extend_entry':
        from 入口失步 import extend_turn
        return extend_turn(s)
    if mode in ('light_entry','level_entry','light_level'):
        from 入口失步 import shape
        return shape(s,mode)
    if mode in ('forward_start','forward_budget'):
        from 失载制动 import forward_start
        return forward_start(variant('encoder_release' if mode=='forward_start' else 'encoder_budget',s))
    if mode in ('encoder_release','encoder_budget'):
        from 失载制动 import encoder_release
        from 测功随载 import budget
        x=encoder_release(variant('release_loss',s))
        return budget(x) if mode=='encoder_budget' else x
    if mode in ('hold_plane','held_budget'):
        from 失载制动 import hold_plane
        from 测功随载 import budget
        x=hold_plane(variant('release_loss',s))
        return budget(x) if mode=='held_budget' else x
    if mode in ('guarded_withdrawal','guarded_budget'):
        from 失载制动 import guarded_withdrawal
        from 测功随载 import budget
        x=guarded_withdrawal(variant('release_loss',s))
        return budget(x) if mode=='guarded_budget' else x
    if mode=='release_loss':
        from 失载制动 import release
        s=variant('lead_guard',s) if 'bool axial_relief=false;'not in s else s
        return release(s)
    if mode=='loss_hold':
        # If the existing 3-pad observation has already declared loss
        # then the brake is a dwell. Do not spend any more rotation or
        # command additional squeeze on a flank we can no longer trust.
        s=variant('lead_guard',s) if 'bool axial_relief=false;'not in s else s
        return once(s,'const double recovery=!reacquiring?1.:','const double recovery=touch.lost?0.:!reacquiring?1.:')
    if mode in ('work_cap','work_after_lead','work_after_support'):
        from 测功随载 import budget
        if mode=='work_after_lead':s=variant('lead_guard',s)
        if mode=='work_after_support':s=variant('support_effort',s)
        return budget(s)
    if mode=='tactile_span':
        from 张指退腕 import tactile_span
        return tactile_span(s)
    if mode in ('proof_ceiling','proof_balance','proof_roll','proof_helix'):
        from 测功随载 import pulse
        return pulse(variant('share_lift',s),mode)
    if mode=='lead_guard':
        from 张指退腕 import excess_slide
        return excess_slide(s,mode)
    if mode in ('span_lift',):
        from 张指退腕 import sweep
        return sweep(s,mode)
    if mode in ('share_lift','load_lift'):
        from 张指退腕 import share_lift
        return share_lift(s,mode)
    if mode in ('catch_open','opening_arc'):
        from 张指退腕 import applying
        return applying(s,mode)
    if mode=='direct_flank':
        from 受载换相 import return_control
        return s if 'const bool repeated_support='in s else return_control(s,'support_effort')
    if mode=='cone_preview':
        from 随载握压 import plan
        return plan(s)
    if mode=='free_grip':return s
    if mode in ('support_pair','support_effort','support_grip'):
        from 受载换相 import return_control
        return return_control(s,mode)
    if mode=='loaded_return':
        from 受载换相 import regrip
        return regrip(s)
    if mode in ('overlap_shear','overlap_palm','overlap_both'):
        from 受载换相 import trial
        return trial(s,mode)
    if mode=='supported_tilt':
        from 起扣基准 import supported_tilt
        return supported_tilt(s)
    if mode in ('entry_plane','lead_conflict','feed_witness','plane_witness'):
        from 起扣基准 import align
        return align(s,mode)
    if mode in ('lever_metric','park_axis'):
        # A tilting wrist about a contact centre h below it requires
        # both axial pad travel R*theta and translation h*theta. Use
        # the squared motion norm for a torque-to-rate admittance.
        k='const double rate=.26*std::max(0.,size-3.*sigma)/(tripod::radius*tripod::radius);'
        return once(s,k,'const double rate=.26*std::max(0.,size-3.*sigma)/(tripod::radius*tripod::radius+h*h);'
                        if mode=='lever_metric'else 'const double rate=0.;')
    if mode=='pivot_rim':
        from 抵肩不复压 import orient
        return orient(variant('rebound_lift',s))
    if mode in ('rim_median','rim_radius'):
        from 抵肩不复压 import vote
        return vote(variant('rebound_lift',s),mode.removeprefix('rim_'))
    if mode in ('rim_exchange','rim_between'):
        from 抵肩不复压 import sector
        return sector(variant('rebound_lift',s),mode=='rim_between')
    if mode in ('rim_vote','rim_envelope'):
        from 抵肩不复压 import vote
        return vote(variant('rebound_lift',s),'float' if mode=='rim_vote' else 'spread')
    if mode=='shallower_land':
        from 抵肩不复压 import higher
        return higher(variant('rebound_lift',s))
    if mode=='proof_no_feed':
        from 抵肩不复压 import neutral
        return neutral(variant('rebound_lift',s))
    if mode=='rebound_lift':
        from 松力先抬 import recovery
        return recovery(variant('ready_load',s))
    if mode in ('sector_load','ready_load'):
        from 承力行程 import gate
        return gate(variant('clear_lift',s))
    if mode=='clear_lift':
        from 松力先抬 import early
        return early(variant('guided_unload',s))
    if mode=='guided_unload':
        from 松力先抬 import synchronized
        return synchronized(variant('paired_window',s))
    if mode in ('paired_view','paired_window'):
        from 终检视角 import select
        return select(variant('confirmed_seal' if mode=='paired_view' else 'rim_reserve',s))
    if mode=='rim_reserve':
        from 载荷恢复 import tactile
        return tactile(variant('settled_share',s))
    if mode=='settled_share':
        from 载荷恢复 import settle
        return settle(variant('confirmed_seal',s))
    if mode=='confirmed_seal':
        from 共同带载 import seal_state
        return seal_state(variant('coherent_rate',s))
    if mode=='coherent_rate':
        from 载荷恢复 import gradual
        return gradual(variant('phase_grid',s))
    if mode=='coherent_return':
        from 载荷恢复 import synchronized
        return synchronized(variant('phase_grid',s))
    if mode=='live_support':
        from 共同带载 import release
        return release(variant('phase_grid',s))
    if mode=='takeup_rate':
        from 共同带载 import approach
        return approach(variant('phase_grid',s))
    if mode in ('effort_entry','flank_entry','flank_normal','flank_spring'):return variant('phase_grid',s)
    if mode=='palm_credit':
        from 齿面传力 import purchase
        return purchase(variant('phase_grid',s))
    if mode=='pressure_cone':
        from 齿面传力 import allocate
        return allocate(variant('phase_grid',s))
    if mode.startswith('probe_fall_'):
        from 测功节奏 import unwind
        return unwind(variant(mode.removeprefix('probe_fall_'),s))
    if mode.startswith('probe_early_'):
        from 测功节奏 import pressure_lead
        return pressure_lead(variant(mode.removeprefix('probe_early_'),s))
    if mode=='pressure_lead':
        from 测功节奏 import pressure_lead
        return pressure_lead(variant('phase_grid',s))
    if mode=='common_pose':
        from 视觉落指 import common_pose
        return common_pose(variant('phase_grid',s))
    if mode=='phase_advance':
        from 测功节奏 import ahead
        return ahead(variant('phase_grid',s))
    if mode=='phase_grid':
        from 视觉落指 import observed
        return observed(variant('grip_work',s))
    if mode=='filtered_profile':
        from 先停后卸 import matched
        return matched(variant('filtered_return',s))
    if mode in ('governed','grip_work'):
        from 先停后卸 import filtered,matched
        s=filtered(variant('full_sector',s))
        return matched(s) if mode=='grip_work' else s
    if mode=='steady_profile':
        from 先停后卸 import matched
        return matched(variant('steady_hold',s))
    if mode in ('filtered_return','speed_profile'):
        from 先停后卸 import filtered,matched
        return filtered(variant('support_view',s)) if mode=='filtered_return' else matched(variant('monotone_stop',s))
    if mode in ('indexed_hold','measured_hold'):
        from 先停后卸 import hold
        return hold(variant('indexed_span'if mode=='indexed_hold'else 'full_sector',s))
    if mode=='recovery_power':
        from 连续握持角 import recovery
        return recovery(variant('index_view',s))
    if mode=='delayed_return':
        from 先停后卸 import soft_return
        return soft_return(variant('support_view',s))
    if mode in ('full_sector','full_entry'):
        from 视觉落指 import sector
        return sector(variant('traction_view'if mode=='full_sector'else 'indexed_seal',s))
    if mode in ('steady_hold','shared_hold'):
        from 先停后卸 import hold
        return hold(variant('support_view'if mode=='steady_hold' else 'index_view',s))
    if mode=='traction_view':
        from 视觉落指 import traction
        return traction(variant('seal_mode',s))
    if mode=='shear_rate':
        return variant('index_view',s)
    if mode in ('support_view','support_span','support_seal'):
        from 视觉落指 import demonstrated
        base={'support_view':'monotone_stop','support_span':'flank_span','support_seal':'seal_mode'}[mode]
        return demonstrated(variant(base,s))
    if mode in ('indexed_span','indexed_seal'):
        from 视觉落指 import proposed
        return proposed(variant('flank_span' if mode=='indexed_span'else 'seal_mode',s))
    if mode in ('index_view','seal_view'):
        from 视觉落指 import proposed
        from 连续握持角 import entered
        b=s if 'bool high_effort=false;'in s else variant('monotone_stop',s)
        return proposed(entered(b) if mode=='seal_view' else b)
    if mode=='prewind':
        from 连续握持角 import wind
        return wind(variant('seal_mode',s))
    if mode=='seal_mode':
        from 连续握持角 import entered
        return entered(s if 'double support_from=0.'in s else variant('flank_span',s))
    if mode=='locating_load':
        from 轻载找力 import light
        return light(s if 'double support_from=0.'in s else variant('flank_span',s))
    if mode=='proof_lead':
        from 测功节奏 import ahead
        return ahead(s if 'bool high_effort=false;'in s else variant('monotone_stop',s))
    if mode in ('flank_span','flank_return'):
        from 连续握持角 import choose
        return choose(s if 'bool high_effort=false;'in s else variant('monotone_stop',s),mode=='flank_span')
    if mode in ('neutral','keep_z','hold_turn','positive'):
        from 卸手回退 import unloading
        return unloading(s,mode)
    if mode=='regrip_pitch':
        from 传矩保持 import pitch
        from 换握保持 import renewed
        from 卸手回退 import unloading
        s=renewed(s)
        s=pitch(s)
        return s if 'const bool free_drive='in s else unloading(s,'neutral')
    if mode=='effort_plan':
        from 轴扭分配 import anticipatory
        return anticipatory(variant('joint_transfer',s))
    if mode=='minimum_effort':
        from 轴扭分配 import allocate
        return allocate(variant('joint_transfer',s),mode)
    if mode=='joint_response':
        # Keep the per-finger feedback already used on approach. Remove
        # the late switch to a common 19.6 N spring displacement and its
        # allowance increase. Nominal sensing and every trip are unchanged.
        s=variant('joint_transfer',s)
        return once(s,'''                tripod::braced=mode==6 && flat && touch.useful && !touch.lost &&
                                !reg.active && !bridge.bad;''','''                tripod::braced=false;''')
    if mode=='joint_transfer':
        from 传矩保持 import pitch
        from 卸手回退 import unloading
        s=pitch(s)
        return s if 'const bool free_drive='in s else unloading(s,'neutral')
    if mode=='continuous_drive' and 'const bool settling=mark.phase==2.;'in s and 'reference.opened && mark.bearing))'in s:
        return s
    if mode in ('continuous_drive','continuous_scan'):
        from 连续传力 import stroke
        return stroke(s,mode)
    if mode in ('monotone_stop','moment_servo'):
        from 末端限功 import settle
        return settle(variant('slip_damper',s),mode)
    if mode=='slip_damper':
        from 指间转移 import slip_damper
        return slip_damper(variant('continuous_drive',s))
    if mode=='load_transfer':
        from 指间转移 import strain_release
        return strain_release(variant('continuous_drive',s))
    if mode=='strain_release':
        from 指间转移 import strain_release
        return strain_release(variant('bounded_scan',s))
    if mode=='handover_rate':
        from 指间转移 import budget
        return budget(variant('bounded_scan',s))
    if mode=='inner_land':
        from 换握保持 import inner_land
        return inner_land(variant('bounded_scan',s))
    if mode=='refresh_pose':
        # Continue to remember the latest independently demonstrated
        # three-pad contact in a valley. Proof veto stays latched.
        return once(variant('bounded_scan',s),'if(positive>=24 && !lost){',
                    'if(positive>=24){')
    if mode=='bounded_scan':
        from 传矩保持 import bounded
        from 卸手回退 import unloading
        s=bounded(s)
        return s if 'const bool free_drive='in s else unloading(s,'neutral')
    if mode=='steady_power':
        # One continuous power ceiling from the first established
        # traction, including both the pre-loss and reacquisition phases.
        return once(variant('power_scan',s),'const double power=touch.lost?service()/resisting:1.;',
                   'const double power=touch.useful?service()/resisting:1.;')
    if mode=='paired_power':
        from 传矩保持 import paired_power
        from 卸手回退 import unloading
        s=paired_power(s)
        return s if 'const bool free_drive='in s else unloading(s,'neutral')
    if mode=='scan_swivel':
        from 掌差反馈 import during_scan
        return during_scan(variant('power_scan',s))
    if mode=='palm_balance':
        from 掌差反馈 import unload_strong
        return unload_strong(variant('power_scan',s))
    if mode=='power_scan':
        from 传矩保持 import power_scan
        from 卸手回退 import unloading
        s=power_scan(s)
        return s if 'const bool free_drive='in s else unloading(s,'neutral')
    if mode=='landing':
        from 传矩保持 import landing
        return landing(s)
    if mode=='rolling':
        from 传矩保持 import rolling
        return rolling(s)
    if mode=='resolved':
        from 传矩保持 import resolved
        return resolved(s)
    if mode=='one_pitch':
        from 传矩保持 import pitch
        return pitch(s)
    if mode=='renewed':
        from 换握保持 import renewed
        return renewed(s)
    if mode=='exchange_roles':
        from 换握保持 import exchange_roles
        return exchange_roles(s)
    if mode=='planar_relief':
        from 余力旋进 import planar_relief
        return planar_relief(s)
    if mode=='per_digit':
        from 余力旋进 import per_digit
        return per_digit(s)
    if mode=='elastic_gate':
        from 余力旋进 import elastic
        return elastic(s)
    if mode=='balance_axial':
        from 换握保持 import committed
        s=level(committed(s),from_grip=True)
        return once(s,'                if(flat && support && touch.useful && !touch.lost && !reg.active &&',
                      '                if(flat && support && !touch.lost && !reg.active &&')
    if mode=='committed':
        from 换握保持 import committed
        return committed(s)
    if mode=='fast_share':
        from 余力旋进 import forecast
        return forecast(s,mode)
    if mode=='acquired':
        from 起扣柔顺 import acquired
        return acquired(s)
    if mode=='capture_once':
        from 起扣柔顺 import capture_once
        return capture_once(s)
    if mode=='supported_axis':
        from 起扣柔顺 import coast_recover
        from 连续减载 import power_hold
        if 'held_pressure+share*share*'not in s:s=power_hold(s)
        return coast_recover(s,'smooth_entry')
    if mode in ('resume_turn','smooth_entry'):
        from 起扣柔顺 import coast_recover
        return coast_recover(s,mode)
    if mode in ('axial_only','guide_center','grip_center','tip_center'):
        from 起扣柔顺 import set_axis
        return set_axis(s,mode)
    if mode in ('pivot','tilt','mid_floating'):
        from 起扣柔顺 import balance_axis
        return balance_axis(s,mode)
    if mode in ('arrest','float_rim','side_rim','free_rim'):
        from 起扣柔顺 import admission
        return admission(s,mode)
    if mode=='sector':return sector(s)
    if mode=='repeat_pose':return repeat_pose(s)
    if mode=='register_land':return register_land(s)
    if mode=='maintain':return keep_traction(s)
    if mode=='level':return level(s)
    if mode=='tactile':return tactile(s)
    if mode=='swivel':return swivel(s)
    if mode=='cushion':return swivel(s)
    if mode in ('yield_roll','anticipate_roll','rate_roll','continuous_return','power_hold','torque_change'):
        from 到位收速 import pulse_speed
        from 连续减载 import pace
        s=pulse_speed(s)if 'const double share=16.*u*u*(1.-u)*(1.-u);'not in s else s
        if mode=='torque_change':
            from 连续减载 import torque_change
            return torque_change(s)
        if mode=='power_hold':
            from 连续减载 import power_hold
            return power_hold(s)
        if mode=='continuous_return':
            from 连续减载 import continuous
            return continuous(s)
        return pace(s,mode)
    if mode=='relax':
        from 到位收速 import relax
        return relax(s)
    if mode=='discharge':
        from 到位收速 import discharge
        return discharge(s)
    if mode=='recapture':
        from 到位收速 import recapture
        return recapture(s)
    if mode=='proof_fixed':
        from 到位收速 import proof_fixed
        return proof_fixed(s)
    if mode=='excited':
        from 到位收速 import excited
        return excited(s)
    if mode=='pulse_speed':
        from 到位收速 import pulse_speed
        return pulse_speed(s)
    if mode=='work_budget':
        from 到位收速 import work_budget
        return work_budget(s)
    if mode=='cutover':
        from 到位收速 import cutover
        return cutover(s)
    if mode=='centroid':
        from 切向分配 import traction_centroid
        return traction_centroid(s)
    if mode=='tripod_budget':return swivel(s)
    if mode=='longest':
        from 再握 import longest
        return longest(swivel(s))
    if mode=='supported':return swivel(s)
    if mode=='minimax':
        from 切向分配 import minimax
        return minimax(s)
    if mode=='friction':
        from 摩擦余量 import friction
        return friction(s)
    if mode=='axial_search':
        from 再握 import axial_search
        return axial_search(swivel(s))
    if mode=='cone':return swivel(s)
    if mode=='unwrap':
        from 再握 import unwrap
        return unwrap(swivel(s))
    if mode=='tangent':
        from 切向分配 import tangent
        return tangent(s)
    if mode=='pitch_support':
        from 三指分担 import pitch_support
        return pitch_support(swivel(s))
    if mode=='projected':
        from 三指分担 import projected
        return projected(swivel(s))
    if mode=='elastic':return swivel(s)
    if mode=='divided':
        from 三指分担 import divided
        return divided(swivel(s))
    if mode in ('equalize','shared_duty'):
        from 三指分担 import equalize
        return equalize(swivel(s))
    if mode=='acquire':return acquire(s)
    if mode=='recovery':
        from 再握 import recovery
        return recovery(s)
    if mode=='distribute':
        from 切向分配 import distribute
        return distribute(s)
    if mode=='settle':
        from 握内停驻 import settle
        return settle(s)
    raise KeyError(mode)

def repeat_pose(s):
    # A measured angle alone cannot reproduce a driving grasp. Save
    # the centre correction in the hand coordinates used by the Hall
    # observer, consuming it only while the fingers are open.
    s=once(s,'        double wrist=0.;','''        double wrist=0.;
        tripod::V eccentricity{};''')
    u='wrist=roll;useful=true;'
    assert s.count(u)==2
    s=s.replace(u,'wrist=roll;eccentricity=e.ecc;useful=true;')
    k='        Vec start=a.goal;'
    s=once(s,k,'''        tripod::V active_offset{};
        if(mode==3 && engaged && r[7]>0. && channel.valid && mark.high &&
           touch.useful && !reg.active && !bridge.bad && !reg.off_crown){
            auto target=a.goal;
            target[5]=window_start;
            const auto cmd=channel.command(target,1.);
            const auto p=tripod::apply(tripod::rot(channel.offset),touch.eccentricity,true);
            // Respect the same radial range as the registration filter.
            const auto x=tripod::apply(tripod::rot(cmd),p);
            for(int i=0;i<2;++i)
                active_offset[i]=tripod::bound(reg.adjust[i]+x[i],1.5)-reg.adjust[i];
        }
'''+k)
    return once(s,'start[k]+ramp*(reg.anchor[k]+reg.adjust[k]-start[k]);',
         'start[k]+ramp*(reg.anchor[k]+reg.adjust[k]+active_offset[k]-start[k]);')

def keep_traction(s):
    # On an uninterrupted, supported grip, apply the same motor and
    # optical limits as the first grip instead of a scheduled stroke cap.
    k='''                    const double wanted=sweep_limit+(steering[0]==1.?last_unload[10]:0.);
                    const double extent=std::min({motor,cable,wanted});'''
    return once(s,k,'''                    const double extent=steering[0]==1.?std::min(motor,cable):
                        std::min({motor,cable,sweep_limit});''')

def register_land(s):
    # Lift and unload remain coupled. Use half the known axial free
    # travel as the geometrical allowance for migration off the ridge.
    # The enclosing flange and hand receive a separate mesh check.
    k='27.8000'
    assert s.count(k)==4
    return keep_traction(s.replace(k,'(27.8+article::half)'))

def level(s,from_grip=False):
    # A small angular admittance about the contact plane can redistribute
    # axial traction without trying to increase common pressure. All
    # estimators and over-load responses remain active.
    if not from_grip:s=keep_traction(s)
    k='            double drive_fraction=1.;'
    s=once(s,k,k+'''
            tripod::V centre_shift{};''')
    k='                rotation=r[2]*ramp;'
    s=once(s,k,k+'''
                if(flat && support && touch.useful && !touch.lost && !reg.active &&
                   !bridge.bad && tripod::min3(bridge.smooth)>bridge.band()){
                    // At the three symmetric pad radii, raising a pad
                    // by du = -R*t[i].dtheta unloads its axial reaction.
                    // Distribute the same wrist admittance over the fingers.
                    const auto Z=reg.model.axial;
                    tripod::V omega{};
                    for(int h=0;h<3;++h){
                        const double excess=Z[h]-tripod::avg(Z);
                        const double rate=-(2./(3.*tripod::radius))*(.26/3.)*excess;
                        omega=tripod::sum(omega,tripod::scale(rate,tripod::t[h]));
                    }
                    omega=tripod::apply(tripod::rot(sensor.q),
                          tripod::apply(tripod::rot(channel.offset),omega,true));
                    // Limit the differential stroke to two position ticks.
                    const double radius=.20/tripod::radius;
                    tripod::V next={a.goal[3]+dt*omega[0],a.goal[4]+dt*omega[1],0.};
                    next=tripod::scale(std::min(1.,radius/std::max(1.e-12,tripod::norm(next))),next);
                    centre_shift={-42.6*(next[1]-a.goal[4]),42.6*(next[0]-a.goal[3]),0.};
                    a.goal[3]=next[0];a.goal[4]=next[1];
                }''')
    k='                    a.goal[k]+=dt*std::clamp(speed,-4.,4.);'
    s=once(s,k,'                    a.goal[k]+=dt*std::clamp(speed+centre_shift[k]/dt,-4.,4.);')
    k='                if(spread)a.goal[2]=start[2]-ramp*tripod::hover;'
    return once(s,k,'''                // Recover the nominal wrist angle only as the open hand
                // retracts, before acquiring the next registration.
                if(open_test && flat){
                    a.goal[3]=start[3]*(1.-ramp);a.goal[4]=start[4]*(1.-ramp);
                    a.goal[0]+=42.6*start[4]*ramp;
                    a.goal[1]-=42.6*start[3]*ramp;
                }
'''+k)

def tactile_header(s):
    # Use the service preload to acquire the texture, then the separate
    # stored displacement command in the existing sustained grasp.
    return once(s,'if(turn)nominal=19.6;',
                'if(turn)nominal=braced?19.6:.55/(3.*mu*radius*.001);')

def tactile(s):
    s=keep_traction(s)
    # As traction appears the clamp can recover, but the hand may not
    # continue to increase angular effort when force margin diminishes.
    k='(tripod::limit-26.2),0.,1.);'
    return once(s,k,'(tripod::limit-(touch.useful?26.2:21.4)),0.,1.);')

def swivel(s):
    # The two lateral digits share ONE palm actuator. A small negative
    # swivel transfers forward displacement from F1 to F3 and draws both
    # pads inward. Retire that radial component with the calibrated ratio.
    s=keep_traction(s)
    k='                guards.write((const char*)&rcv,sizeof(rcv));'
    return once(s,k,'''                if(flat && support && touch.useful && !touch.lost &&
                   !reg.active && !bridge.bad && tripod::min3(bridge.smooth)>bridge.band()){
                    const auto& e=reg.model;
                    const double lateral1=e.side[2]-tripod::mu*e.normal[2];
                    const double lateral3=e.side[0]-tripod::mu*e.normal[0];
                    const double baseline=service()/(.003*tripod::radius);
                    constexpr double range=2.*(.45*3.141592653589793/180.);
                    const double aim=range*tripod::bound((lateral1-lateral3)/baseline,1.);
                    const double offset=d->ctrl[7]-palm0;
                    const double velocity=tripod::bound((aim-offset)/(4.*.045),transport*rad);
                    const double change=velocity*tripod::dt;
                    d->ctrl[7]+=change;
                    for(int h:{0,2}){
                        // Never increase squeeze or counter the fast relief.
                        const double relief=std::min(0.,change*9.31/162.82);
                        load_report.act[h]=std::max(.545,load_report.act[h]+relief);
                    }
                }
                if(open_test && flat && !reg.active && !bridge.bad)
                    d->ctrl[7]=palm0+smooth(age/r[1])*(60.*rad-palm0);
'''+k)

def acquire_guard(s):
    k='inline thread_local bool braced=false;'
    s=once(s,k,k+'\ninline thread_local double acquisition_target=0.;')
    k='                    if(turn)nominal=19.6;'
    s=once(s,k,'                    if(turn)nominal=acquisition_target>0.?acquisition_target:19.6;')
    k='                        v=bound((gap-(x.old[k]-x.q[k]))/(4.*tau),approach);'
    return once(s,k,'''                        const double acquire=sense<.55/(3.*mu*radius*.001)?tau:4.*tau;
                        v=bound((gap-(x.old[k]-x.q[k]))/acquire,approach);''')

def acquire(s):
    s=keep_traction(s)
    k='        double brake_start=-1.;'
    s=once(s,k,k+'''
        // There is no nut or depth measurement. Use the registered
        // motion only to decide when to acquire on the lighter setting.
        const bool survey=flat && support && mark.advance>=14.605-7.85;
        double capture=0.;''')
    k='                const double moving=std::max(0.,age-build_time);'
    s=once(s,k,k+'''
                if(survey && delivered && !touch.useful){
                    // Turn lightly until all pads show leverage in excess
                    // of a smooth cylinder. Slow into the facet as the
                    // missing traction develops, instead of increasing
                    // compression in a one-sided slip.
                    const auto& e=reg.model;
                    double least=1.;
                    for(int h=0;h<3;++h)
                        least=std::min(least,(e.side[h]-3.*reference.sm/(tripod::radius*.001))/
                                                      std::max(1.,e.normal[h]));
                    capture=smooth((least-tripod::mu)/(1.-tripod::mu));
                }''')
    k='                motion_rate=speed;' if '                motion_rate=speed;'in s else '                a.goal[5]=start[5]-rad*r[2]*ramp;'
    # Rate changes both the lead term and commanded wrist motion.
    s=once(s,k,'''                if(survey && !touch.useful){
                    const double scale=1.-capture*(1.-tripod::mu);
                    speed*=scale;
                    const double debited=(1.-scale)*(ramp-rotation/r[2]);
                    removed+=debited;
                    ramp-=debited;
                }
'''+k)
    k='                load_report=reg.update(rcv);'
    s=once(s,k,'''                tripod::acquisition_target=0.;
                if(survey && !touch.useful){
                    const double light=service()/(.003*tripod::radius*std::sqrt(tripod::mu));
                    tripod::acquisition_target=light+capture*(19.6-light);
                }
'''+k)
    return s
