"""Candidate for measuring a resisted rotation. Compensate the control filter
only during a resolved forward movement, never change the contact law, force protection or score.
The same-grasp work, transfer and camera veto are still required."""
from 支点 import *
from 续到撤手 import once
from 单握 import swap
import numpy as np,math
K=24;L=12
def generator(src):
    assert src.count('    struct LoadTest {')==1
    src=swap(src,'    struct LoadTest {','    LoadTest approach_window{},pulse_window{};', '''    // One torque window. Compensate the control filter delay only if
    // the command and the encoder both demonstrate forward motion over
    // 24 packets (two angular ticks). Otherwise retain the quiet estimate.
    // Both channels are from the same already delivered wrist transducer.
    struct LoadTest {
        double m[12]{},raw[12]{},roll[24]{},goal[24]{};
        double sum=0.,measured=0.,crest=0.;
        int n=0;
        void sample(double quiet,double input,double actual,double target){
            sum+=quiet-m[n%12];m[n%12]=quiet;
            measured+=input-raw[n%12];raw[n%12]=input;
            roll[n%24]=actual;goal[n%24]=target;
            ++n;
            const bool forward=n>=24 &&
                std::min(roll[n%24]-actual,goal[n%24]-target)>=.20-1.e-8;
            if(n>=12)crest=std::max(crest,(forward?measured:sum)/12.);
        }
    };
''')
    s0='packet.moment-reference.ref_m,(sensor.measured[5]-a.bias[5])*.001-reference.ref_m,packet.roll,a.goal[5]/rad'
    src=once(src,'pulse_window.sample(T);','pulse_window.sample('+s0+');')
    src=once(src,'approach_window.sample(packet.moment-reference.ref_m);','approach_window.sample('+s0+');')
    return src
def policy(u,name):
    from 策略 import policy as parent
    assert name=='transit'
    g=parent(u,'bounded');k='finish/continuous.cpp'
    g[k]=generator(g[k])
    return g

def measure(low,raw,actual,command):
    n=len(raw);assert n==len(low)==len(actual)==len(command)
    if n<L:return dict(peak=0.,unfiltered=0.,filtered=0.,only_moving=0.,window=None,without_motion=None)
    def avg(a):
        c=np.cumsum(np.r_[0.,a]);return (c[L:]-c[:-L])/L
    def point(k):
        first=max(0,k+1-K)
        return dict(end=k,first=first,actual_deg=float(actual[first]-actual[k]),goal_deg=float(command[first]-command[k]))
    moving=np.zeros(n-L+1,dtype=bool)
    if n>=K:
        d=actual[:1-K]-actual[K-1:];c=command[:1-K]-command[K-1:]
        moving[K-L:]=np.minimum(d,c)>=.20-1.e-8
    x=avg(raw);y=avg(low);chosen=np.where(moving,x,y)
    cut=int(chosen.argmax())
    return dict(peak=max(0.,float(chosen[cut])),unfiltered=max(0.,float(x.max())),
         filtered=max(0.,float(y.max())),only_moving=max(0.,float(x[moving].max(initial=0.))),
         window=dict(point(cut+L-1),moving=bool(moving[cut])),without_motion=point(int(x.argmax())+L-1))
def restored(data,center):
    # The velocity channel is irrelevant until packet 24. At this point
    # the raw window covers only rows 12 through 23. The preceding
    # filtered sample for every one of these rows is already available.
    q=data[:,3]-center
    raw=q.copy();raw[1:]+=10.8*np.diff(q)
    return measure(q,raw,data[:,5],data[:,10])

def inputs(ticks,sense):
    # During n in [480,1440) Act::sample accumulates the transducer
    # offset. The first 240 Hz tick is n=8. A slice instead needs the
    # prefix tare, measured from before the slice.
    assert len(ticks)==len(sense) and np.array_equal(ticks[:,0],sense[:,1])
    assert np.max(abs(sense[:,3]-.001*ticks[:,19]))<1.e-10
    assert np.max(abs(sense[:,5]-np.rad2deg(ticks[:,7])))<1.e-7
    zero=float(np.mean(ticks[59:179,13]))
    x=(ticks[:,13]-zero)*.001
    assert np.max(abs(x[180:]-sense[180:,3]-10.8*np.diff(sense[179:,3])))<1.e-10
    return x

def test(u,v,t,complete=False):
    from 保护回读 import sample
    from 指令与驱动 import raw
    location=u/v/'新策略/联试整程/整程'/t;f=location/'finish'
    def path(k):return f/('trajectory.csv.'+k)
    def arr(k,n):
        p=path(k)
        if p.exists():return raw(p,n)
        return sample(p,u/v/'冷存'/t/'索引.json','主试/finish/trajectory.csv.'+k,n)
    a=arr('ticks',29);s=arr('sensing',14);g=arr('guard',78);n=min(len(g),len(a),len(s))
    if complete:
        assert len(a)==len(s)==len(g)and (location/'manifest.json').is_file()
        h=read(location/'manifest.json')
        for name,data in [('ticks',a),('sensing',s),('guard',g)]:
            assert h['finish/trajectory.csv.'+name]==hashlib.sha256(data.view('u1')).hexdigest()
    a=a[:n];g=g[:n];s=s[:n]
    torque=inputs(a,s);assert np.array_equal(g[:,:2],s[:,:2])
    ramp={int(y['index']):y for y in table(path('lock'))}
    pulse={int(y['turn']):y for y in table(path('reserve'))}
    quality={int(y['turn']):y for y in table(path('qualification'))}
    forces={int(y['index']):y for y in table(path('forces'))}
    tests=[];ref=read(OUT/'标尺.json')['reference_Nm']
    for w in table(path('regrasp')):
        j=int(w['turn']);i=int(w['open'])
        if w['valid']!='1' or w['balanced']!='1'or w['work']!='1':continue
        if not complete and (i not in forces or i>s[-1,1]):continue
        x=ramp[j];test=pulse[j];q=quality[j]
        assert test['active']==test['valid']=='1'and test['alarm']=='0'
        active=s[:,1]==j;pre=np.flatnonzero(active&(g[:,3]<=3.)&(s[:,2]-float(x['open_N'])>=.5*float(x['thrust_N'])))
        t0=g[pre[0],3]if len(pre)else 3.
        offset=float(x['open_Nm']);limit=ref+3.*math.sqrt(2.)*float(x['sigma_Nm'])
        modes=[]
        for phase,ix in enumerate((np.flatnonzero(active&(g[:,3]>t0)),np.flatnonzero(s[:,1]==j+2)[:600])):
            assert len(ix)>L and (not phase or len(ix)==600)
            actual=s[ix,5];target=s[ix,10]
            e=measure(s[ix,3]-offset,torque[ix]-offset,actual,target)
            assert abs(restored(s[ix],offset)['peak']-e['peak'])<1.e-9
            if 'approach_peak_Nm'in q:
                recorded=float(q['pulse_peak_Nm'if phase else 'approach_peak_Nm'])
                assert abs(recorded-(e['filtered'] if v=='G11'else e['peak']))<1.e-8
            modes.append(dict(stage=j+2*phase,packets=len(ix),**e))
        measurements={key:max(a[key]for a in modes) for key in ('peak','unfiltered','filtered','only_moving')}
        gates={k:x>limit for k,x in measurements.items()}
        # Offline physical observations never enter the candidate.
        y=forces[i]
        sealed=min(float(y['min_stop']),float(y['min_thread']))>0 and int(y['hand_contact_steps'])==0
        tests.append(dict(turn=j,open=i,calculated=measurements,condition=gates,level_Nm=limit,
             raw_pressure=float(y['min_stop']),continuous_load=sealed,actual_permission=w['release']=='1',
             channels=modes))
    if complete:
        target=BASE.parent/v
        write(OUT/'通道复核'/v/(t+'.json'),dict(software=sha(Path(__file__)),case=t,version=v,
            observed=tests,manifest=sha(location/'manifest.json'),raw=sha(target/'地面/整程'/(t+'.json')),
            rescored=False,scope='Eligible full-work observations only. Recomputing a torque condition does not prove a release or authorize any motion.'))
    return tests
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]).resolve();v=sys.argv[2];explicit=sys.argv[3:]
    plan=read(BASE.parent/v/'统一登记.json')
    for a in plan['cases']:
        t=a['tag']
        if explicit and t not in explicit:continue
        z=test(u,v,t,complete=bool(explicit))
        print(v,t,len(z),[(m['turn'],round(m['raw_pressure'],2),round(m['calculated']['peak'],4)) for m in z if m['condition']['unfiltered']or m['continuous_load']])
