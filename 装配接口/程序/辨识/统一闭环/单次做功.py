"""One loaded stroke, one lower bound on work. The separate detent
screen, direction and signal checks, unloading, protection and paired view
remain mandatory. Simulation truth is used only to challenge the proposal."""
from 支点 import *
from 保护回读 import sample
from 指令与驱动 import raw
from 运动测矩 import restored
from 名义可用传矩 import nominal
from 续到撤手 import once
import numpy as np,math
def generate(s):
    old='        return proof.active && proof.moving.m>service() && proof.work>required_work();'
    return once(s,old,'''        // Compare work over the actual stroke with the service load
        // integrated over measured angle plus encoder uncertainty.
        // The moving window must still be observable above noise.
        return proof.active && proof.moving.m>3.*reference.sm &&
               proof.work>required_work();''')
def observer():
    import inspect,回读测功
    from 正转短段 import travel_inputs
    # Integrate torque and wrist motion independently from the digital logs.
    # The middle time window is checked only for signal observability.
    src=inspect.getsource(回读测功.observe)
    src=once(src,'moving=motion-T,work=energy-work_limit',
        'moving=motion-3.*sm,work=energy-work_limit')
    src=once(src,'work_J=energy,min_work_J=work_limit,',
        'work_J=energy,min_work_J=work_limit,signal_min_Nm=3.*sm,')
    scope=dict(回读测功.observe.__globals__,inputs=travel_inputs)
    exec(compile(src,'<same-stroke work>','exec'),scope)
    return scope['observe']

def audit(root,source,version,name,folder,base,index=None):
    def q(k):return folder/(base+'.'+k)
    def get(k,width):
        if q(k).is_file():return raw(q(k),width)
        return sample(q(k),index,'主试/finish/'+q(k).name,width)
    rows=lambda k:table(q(k))
    s=get('sensing',14);g=get('guard',78)
    assert len(s)==len(g)and np.array_equal(s[:,:2],g[:,:2])
    settings={r['index']:r for r in rows('lock')};a={r['turn']:r for r in rows('qualification')}
    p={r['turn']:r for r in rows('preload')};b={r['turn']:r for r in rows('reserve')}
    forces={r['index']:r for r in rows('forces')}
    summary=[]
    for col in rows('regrasp'):
        if col['valid']!='1':continue
        j=col['turn'];i=int(j)
        if b[j]['active']!='1' or b[j]['valid']!='1' or b[j]['alarm']=='1':continue
        z=settings[j];zero=float(z['open_Nm']);sd=float(z['sigma_Nm'])
        service=.55+3.*sd
        threshold=read(OUT/'标尺.json')['reference_Nm']+3.*math.hypot(sd,sd)
        y=s[s[:,1]==i];w=g[g[:,1]==i];hits=np.flatnonzero((w[:,3]<=3.)&(y[:,2]-float(z['open_N'])>=.5*float(z['thrust_N'])))
        start=w[hits[0],3] if len(hits)else 3.;arm=y[w[:,3]>start]
        test=s[s[:,1]==i+2]
        end=600+24*int(a[j].get('settle_blocks',0))
        if len(test)<end:raise ValueError((name,j,len(test),end))
        pulse=test[:end];delta=float(pulse[0,5]-pulse[-24:,5].mean())
        assert abs(delta-float(b[j]['arm_roll_deg']))<1e-8
        J=float(np.dot(np.deg2rad(-np.diff(pulse[:,5])),.5*(pulse[1:,3]+pulse[:-1,3])-zero))
        assert abs(J-float(b[j]['net_work_J']))<1.e-8
        angle=math.radians(max(0.,delta)+.20);req=angle*service;moving=float(pulse[180:360,3].mean())-zero
        assert abs(moving-float(b[j]['drive_Nm']))<1.e-8
        peak=max(restored(v,zero)['peak']for v in (arm,pulse[:600]))
        prior=g[(g[:,1]==i)|(g[:,1]==i+1)][-24:]
        credit=nominal(prior[:,16:19].mean(0),float(p[j]['bridge_band_Nm']))
        support=bool(peak>threshold and credit>=.55 and J>req)
        old=bool(support and moving>service);new=bool(support and moving>3.*sd)
        if 'actual_work_J'in a[j]:
            assert abs(req-float(a[j]['required_J']))<1.e-8
            assert abs(J-float(a[j]['actual_work_J']))<1.e-8
        # Do not promote this counterfactual indicator to a permission.
        m=forces[col['open']];level=float(m['min_stop']);held=min(level,float(m['min_thread']))>0 and int(m['hand_contact_steps'])==0
        summary.append(dict(turn=i,raw_open=int(col['open']),preload_capacity_Nm=credit,threshold_Nm=threshold,
           measured_Nm=peak,noise_Nm=sd,middle_Nm=moving,nominal_Nm=service,net_work_J=J,required_J=req,
           measured_deg=delta,equivalent_Nm=J/angle,previous=old,proposed=new,additional=new and not old,
           supported=held,min_open_stop_N=level,actual_departure=bool(int(col['release']))))
    out=dict(case=name,reference=sha(source),method=sha(Path(__file__)),eligibility_only=True,episodes=summary,
         input=hashlib.sha256(s.view('u1')).hexdigest(),observer=hashlib.sha256(g.view('u1')).hexdigest())
    write(OUT/'整脉冲反证'/version/(name+'.json'),out)
    failures=[x['turn'] for x in summary if x['proposed']and not x['supported']]
    print(version,name,len(summary),'extra',[(x['turn'],round(x['min_open_stop_N'],2)) for x in summary if x['additional']],'unsupported',failures)
    return summary
def check(u,v):
    if v in ('V10','G11'):
        for x in read(BASE.parent/v/'统一登记.json')['cases']:
            t=x['tag'];d=u/v/'新策略/联试整程/整程'/t
            audit(u,d/'manifest.json',v,t,d/'finish','trajectory.csv',u/v/'冷存'/t/'索引.json')
    else:
        for path in sorted((u/'统一闭环/实验'/v).glob('*/记录/run.json')):
            d=path.parent;audit(u,d/'receipt.json',v,d.parent.name,d,'trace.csv')
if __name__=='__main__':
    assert __debug__
    for v in sys.argv[2:]:check(Path(sys.argv[1]),v)
