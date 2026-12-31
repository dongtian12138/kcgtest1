"""Separate a pre-test scalar grip estimate, the actual 50 ms response,
and the physical support after unloading. The observer never affects motion."""
from 支点 import *
from 指令与驱动 import raw
from 运动测矩 import restored
from 名义可用传矩 import nominal
import math,numpy as np

def estimates(root,base='trace.csv',full=False):
    d=root/'finish' if full else root
    stream=lambda n:d/(base+'.'+n)
    table0=lambda n:table(stream(n))
    g=raw(stream('guard'),78);a=raw(stream('sensing'),14);assert len(a)==len(g)
    guard={x['turn']:x for x in table0('qualification')}
    st={int(x['index']):x for x in table0('lock')}
    results=[]
    for x in table0('preload'):
        j=int(x['turn']);state=guard[str(j)]
        if state['condition']!='1'or state['above_work']!='1':continue
        t=st[j];b=float(x['bridge_band_Nm'])
        q=g[(g[:,1]==j)|(g[:,1]==j+1)][-24:]
        assert len(q)==24 and np.all(np.diff(q[:,0])==32.)
        m=q[:,16:19].mean(0);capacity=(m-b)*(.45*.0236/.120)
        equal=3*max(0.,min(capacity));share=nominal(m,b)
        # Check the nominal scalar cap independently against the decision
        # at a fixed target. The extra participation test is retained.
        trial=.55
        possible=bool(np.min(capacity)>0 and sum(min(float(v),trial/2)for v in capacity)>=trial)
        assert (share>=trial)==possible
        # A stricter fixed-bias cylinder model. Its inconsistency shows
        # why a scalar wrist target alone cannot certify force closure.
        X,Y,Z=[q[:,k:k+3] for k in (43,46,49)]
        requested=Y-Y.mean(1)[:,None]+trial/(3.*.0236)
        cylinder=(np.hypot(requested,Z)<=.45*X)&(requested>=0)&(requested<=trial/(2.*.0236))
        loaded=int(np.all(cylinder,axis=1).sum())
        n0=int(state['approach_n']);n1=int(state['challenge_n']);assert n1==600
        trace=[a[a[:,1]==j][-n0:] if n0 else a[:0],a[a[:,1]==j+2][:n1]]
        measures=[restored(w,float(t['open_Nm']))for w in trace]
        p=int(measures[1]['peak']>=measures[0]['peak']);value=measures[p]
        target=float(state['required_Nm']);assert abs(value['peak']-max(float(state[k])for k in ('approach_peak_Nm','pulse_peak_Nm')))<1.e-8
        chosen=int(trace[p][value['window']['end'],0])
        results.append(dict(turn=j,channel=p,measured_Nm=value['peak'],criterion_Nm=target,window=value['window'],step=chosen,
           capacity_F123_Nm=capacity[::-1].tolist(),equal_Nm=float(equal),allocated_Nm=share,scalar_feasible=possible,
           cylinder_all_of_24=loaded,screened=state['eligible']=='1',brackets=[int(q[0,0]),int(q[-1,0])],
           alternate_before_view=bool(possible and value['peak']>target)))
    return results

def support(root,base,records,full,target,var):
    d=root/'finish'if full else root
    meter=root.with_name(root.name+'-meter')if full else root
    pre=sum((meter/(str(i)+'.f64')).stat().st_size//176 for i in range(2))if full else 0
    data=raw(meter/'2.f64',22)
    split=raw(root/'digits.f32.split',24,4)[pre:].reshape(-1,3,8)[:,::-1]
    tip=raw(root/'digits.f32',24,4)[pre:]
    wire=raw(d/'m2_steps.f64'if full else d/'thread.f64',18)
    assert len(wire)==len(data)==len(split)==len(tip)
    stages=table(d/(base+'.forces'))
    forces={int(row['index']):row for row in stages}
    # The controller reads a delayed sensor packet before stepping.
    # Use only completed steps in a simultaneous nominal physical clock
    # window, without silently compensating the time lag.
    first=int(stages[0]['index'])
    s=raw(d/(base+'.sensing'),14)
    q=raw(d/(base+'.guard'),78)
    assert int(s[0,1])==first
    shift=int(q[0,0])-int(round(q[0,3]*7680))
    if full:assert shift==0
    def window(last,count):
        hi=last-shift-1;lo=hi-32*count
        assert 0<=lo<hi<=len(data)
        y=data[lo:hi];a=split[lo:hi];z=wire[lo:hi]
        geom=-a[:,:,2].astype(float);friction=-a[:,:,3].astype(float)
        truth=y[:,[20,14,8]]*.001
        assert np.max(abs(geom+friction-truth))<2.e-6
        assert np.max(abs(np.linalg.norm(tip[lo:hi,15:].reshape(-1,3,3)[:,::-1].astype(float),axis=2)-y[:,[19,13,7]]))<2.e-5
        return dict(begin=lo,end=hi,duration_ms=1000.*(hi-lo)/7680,
               measured_ring_Nm=float(truth.sum(1).mean()),moment_F123_Nm=truth.mean(0).tolist(),
               facet_Nm=geom.mean(0).tolist(),friction_Nm=friction.mean(0).tolist(),
               normal_F123_N=y[:,[17,11,5]].mean(0).tolist(),force_F123_N=y[:,[19,13,7]].mean(0).tolist(),
               peak_F123_N=y[:,[19,13,7]].max(0).tolist(),ring_contact_steps=(y[:,[17,11,5]]>0).sum(0).tolist(),
               relative_angle_deg=math.degrees(y[-1,3]-y[0,3]),min_stop_N=float(z[:,10].min()),max_stop_N=float(z[:,10].max()))
    permission={int(a['turn']):a['release']=='1'for a in table(d/(base+'.regrasp'))}
    for a in records:
        j=a['turn'];op=forces[j+5]
        a.update(before_test=window(a['brackets'][1],24),under_load=window(a['step'],12),
           final_open_N=float(op['min_stop']),working_teeth_N=float(op['min_thread']),hand_in_open=int(op['hand_contact_steps']),granted=permission[j])
    signs=[a for a in records if a['granted']]
    assert all(q['final_open_N']>0 and q['working_teeth_N']>0 and q['hand_in_open']==0 for q in signs)
    out=dict(observer=sha(Path(__file__)),tag=root.name,control=var,frame='F1 F2 F3',trial=sha(root/('manifest.json' if full else 'receipt.json')),
             raw=sha(meter/'2.f64'),split=sha(root/'digits.f32.split'),reserve_observations=records,
             scope='Scalar grip estimate and stricter uniform-cylinder countercheck use only the preceding 24 feedback samples. Ring moments, force, axial load and contact truth are post hoc. No claim of contact force closure or real friction calibration.')
    write(target,out)
    print(target.stem,'admitted',[(z['turn'],round(z['under_load']['measured_ring_Nm'],3),round(z['final_open_N'],2))for z in signs],
           'unequal',[(z['turn'],round(z['equal_Nm'],3),round(z['allocated_Nm'],3),z['final_open_N'])for z in records if z['equal_Nm']<.55<=z['allocated_Nm']and z['measured_Nm']>z['criterion_Nm']])
def run(u,v,t):
    if v.startswith('G'):
        p=u/v/'新策略/联试整程/整程'/t;name='trajectory.csv';dst=BASE.parent/v/'地面/牵引复算'/(t+'.json')
        full=True
    else:
        p=u/'统一闭环'/v/t/'记录';name='trace.csv';dst=OUT/'承载时窗'/v/(t+'.json')
        full=False
    records=estimates(p,name,full)
    return support(p,name,records,full,dst,v)
if __name__=='__main__':assert __debug__;run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
