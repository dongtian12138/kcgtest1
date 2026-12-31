"""Isolated command proposals for the acquired thread.
All use only history, ordinary force/encoder channels and commanded state.
Neither the selector nor any case identifiers appear in the final code."""
from 公用 import *
def once(s,n,r):
    assert s.count(n)==1,(n,s.count(n))
    return s.replace(n,r)
def trial(v,mode,s):
    if mode=='planar':
        # Reuse the late projected wrist control in all forward turns.
        s=once(s,'((mode==6&&support)||(mode==5&&test.active))','((mode==6)||(mode==5&&test.active))')
        i=s.index('            if(mode==6&&reg.anchored&&!support&&!reg.active){')
        return s[:i]+s[s.index('            if(delivered){',i):]
    if mode=='govern':
        # The old risk/power bound after transfer also applies on approach
        # before a force peak has occurred. The optimizer may not chase
        # missed wrist travel. There is no additional grip pressure.
        return once(s,'                if(support && tripod::flat_finish){','                if((support && tripod::flat_finish)||(!support&&r[2]>0.)){')
    if mode=='spring':
        # Guide-reaction approach. Use the same downward support as
        # registration, compensate the actual servo's unit-rate term.
        k='''                    const double target=thrust*smooth(age/1.5);'''
        s=once(s,'                if(support){\n                    // Compensate','                if(support||(!mark.bearing && r[2]>0.)){\n                    // Compensate')
        return once(s,k,'''                    const double target=(support?thrust*smooth(age/1.5):r[19]);''')
    if mode in ('carry','carry_relief','carry_load'):return sweep(s,mode)
    if mode in ('load','float','reverse'):return early(s,mode)
    if mode in ('reserve','reserve_load','reserve_back'):
        z=sweep(s,'carry_load' if mode=='reserve_load'else'carry')
        if mode=='reserve_back':z=early(z,'reverse')
        return once(z,'                r=engage.data();','                r=engage.data();N=std::lround(r[1]/dt);')
    if mode=='observation':
        key='        if(mode==6 || (mode==9 && j>0 && table[COL*(j-1)]==6)){'
        return once(s,key,"        if(mode==1||mode==4||mode==3||mode==2||mode==12||mode==6 || (mode==9 && j>0 && table[COL*(j-1)]==6)){")
    raise KeyError(mode)
def propose(v,mode):
    data=(cmodel(v)/'finish/continuous.cpp').read_text()
    if v=='P01':return trial(v,mode,data)
    if v!='P02':
        from 整段旋进 import variant
        return variant(mode,data)
    from 调度 import shape
    return shape(mode,data)

def sweep(s,rule):
    # Use the remainder of the measured cable sector in the initial motion.
    # The same displacement agreement must be proven subsequently.
    k='        std::array<double,COL> working{};'
    intent='''        std::array<double,COL> engage{};
        if(mode==6 && !engaged && r[2]>0. && channel.valid && steering[0]==1.){
            const auto* data=p.servo.m;
            const double* bound=data->numeric_data+data->numeric_adr[mj_name2id(data,mjOBJ_NUMERIC,"soft_rad")];
            const double q7=p.servo.enc->qpos[6];
            const double available=std::min(28.+(a.goal[5]-channel.center)/rad,
                                            (bound[13]-q7)/rad-4.);
            if(available>r[2]){
                std::copy_n(r,COL,engage.begin());
                engage[1]*=available/r[2];
                engage[2]=available;
                r=engage.data();
            }
        }
'''
    s=once(s,k,intent+k)
    if rule=='carry':return s
    if rule=='carry_relief':return early(s,'float')
    if rule=='carry_load':return early(s,'load')
    raise KeyError(rule)

def early(s,mode):
    k='                a.goal[2]-=dt*v;\n                sample_height=r[16]>0.;'
    assert mode in ('load','float','reverse')
    if mode=='float':
        # Allow the ring to adopt the entrance track without driving at
        # full screw lead before a material advance has been observed.
        add='''                if(!mark.bearing&&!support&&r[2]>0.){
                    v=std::clamp(.26*(r[19]+reference.ref_f-f[2])+.65*(a.goal[2]-sensor.q[2]),-r[5],r[5]);
                }
'''
    elif mode=='reverse':
        add='''                if(!mark.bearing&&!support&&r[2]>0.){
                    v=std::clamp(.26*(-r[19]+reference.ref_f-f[2])+.65*(a.goal[2]-sensor.q[2]),-r[5],r[5]);
                }
'''
    else:
        add='''                if(!mark.bearing&&!support&&r[2]>0.){
                    const double preload=r[13]*smooth(std::min(1.,age/.75));
                    v=std::clamp((7.62/360.)*speed+.26*(preload+reference.ref_f-f[2])+.65*(a.goal[2]-sensor.q[2]),-r[5],r[5]);
                }
'''
    return once(s,k,add+k)

def memory(s):
    # Exact serialization service only. Restoration is never used by
    # an official start. Save even the all-false 128-bit state so it can
    # be distinguished from a pre-extension checkpoint.
    s=once(s,'if(loading?stream.rdbuf()->sgetc()!=EOF:p.mesh.engaged_starts!=0){',
         'if(!loading || stream.rdbuf()->sgetc()!=EOF){')
    key='        if(loading && stream.peek()!=EOF)throw std::runtime_error("checkpoint trailing bytes");'
    return once(s,key,'''        // Compliant seal history belongs to the integrator.
        // Read/write at checkpoints only, never as a controller signal.
        expect(0x53343132);
        for(int n=0;n<128;++n){
            unsigned char flag=p.interface.reversed[n]?1:0;
            fields(flag);
            if(flag>1)throw std::runtime_error("invalid seal state");
            if(loading)p.interface.reversed[n]=flag!=0;
        }
'''+key)
def candidate(v,base):
    k='finish/continuous.cpp'
    if v=='P02':
        base[k]=trial('P01','reserve_load',base[k])
    else:
        from 选定 import promote
        promote(v,base)
    base['finish/station.hpp']=memory((B/'finish/station.hpp').read_text())
    return base
