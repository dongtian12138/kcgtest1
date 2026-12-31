"""Whole-trial per-finger load at each physics step, including flange contacts.
The 1.92 and 7.68 kHz clocks are integrated exactly as piecewise constant
histories, also at action and acquisition boundaries. No visual downsampling."""
from 支点 import *
from 指令与驱动 import raw
import numpy as np,math
HZ=7680
FRAMES=('pickup','search','finish')
COLS=[19,13,7]
def worst(a,ms):
    if ms==0:
        k=int(np.argmax(a))
        return float(a[k]),k,k+1
    duration=ms*HZ/1000
    full=int(duration);extra=duration-full
    assert len(a)>=full+int(extra>0)
    p=np.cumsum(np.r_[0.,a],dtype=float)
    s=p[full:]-p[:-full]
    if not extra:
        k=int(np.argmax(s));return float(s[k]/duration),k,k+full
    # The optimum has either edge at an observed sampling instant.
    left=s[:-1]+extra*a[full:];right=s[1:]+extra*a[:-full]
    j,k=int(left.argmax()),int(right.argmax())
    if left[j]>=right[k]:return float(left[j]/duration),j,j+duration
    return float(right[k]/duration),k+1-extra,k+1+full

def records(root,meters,p,base,trial):
    logs=[(stage,raw(meters/(str(stage)+'.f64'),22))for stage in ((0,1,2)if trial else (2,))]
    start=0;epochs=[];steps=0
    for i,y in logs:
        width=1 if i==2 else 4
        assert np.max(abs(y[:,1]-width/HZ))<1.e-10
        if start:assert abs(t+width/HZ-y[0,0])<5e-6
        t=float(y[-1,0]);epochs.append((start,start+width*len(y),steps,i,width,y))
        steps+=len(y);start+=width*len(y)
    early=epochs[-1][2]
    dst=raw(root/'digits.f32',24,4)
    split=raw(root/'digits.f32.split',24,4).reshape(-1,3,8)
    hand=raw(root/'digits.f32.hand',54,4).reshape(-1,3,18)
    point=raw(root/'digits.f32.contact',30,4)[:,:27].reshape(-1,3,9)
    assert len(dst)==len(split)==len(hand)==len(point)==steps
    fixed=np.fromfile(root/'digits.f32.fixture','<f8').reshape(-1,18)
    steps_by_motion=table(p/(base+'.forces'))
    actions=[];bound=0
    for a in steps_by_motion:
        i,n=int(a['index']),int(a['steps'])
        if i<0 or not n:continue
        actions.append(dict(first=bound,end=bound+n,index=i,act=int(a['act'])))
        bound+=n
    assert bound==len(epochs[-1][-1])
    def action(i):
        if i<early:return None
        return next(a for a in actions if a['first']<=i-early<a['end'])
    def rec(pos):
        pos=int(pos)
        for lo,hi,s,phase,w,arr in epochs:
            if lo<=pos<hi:
                k=(pos-lo)//w;return dict(stage=phase,stage_step=k,all_step=s+k,tick_7680=pos,clock=float(arr[k,0]),motion=action(s+k))
        raise IndexError(pos)
    data=[];all_max=[]
    for digit,col in enumerate(COLS):
        fi=2-digit;who=4+6*fi
        mask=(fixed[:,3]==fi)&(fixed[:,4]>0.)
        if np.count_nonzero(mask):
            # Sum force vectors at a common time, never add their norms.
            value=dst[:,15+3*fi:18+3*fi].astype(float)
            np.add.at(value,fixed[mask,0].astype(int),fixed[mask,15:18])
            combined=np.linalg.norm(value,axis=1)
            vec=[combined[s:s+len(y)]for _,_,s,_,_,y in epochs]
        else:vec=[y[:,col]for i,y in logs]
        a=np.concatenate([np.repeat(x,w)for x,(_,_,_,_,w,_)in zip(vec,epochs,strict=True)])
        assert np.isfinite(a).all()
        windows={}
        for dur in (0,1,10,100):
            best,b,e=worst(a,dur);start0=math.floor(b);end0=math.ceil(e)
            event=rec(start0+int(np.argmax(a[start0:end0])))
            windows[str(dur)]=dict(N=best,begin=b,end=e,from_step=rec(start0),to_step=rec(end0-1),highest=event)
        event=windows['0']['highest'];idx=event['all_step'];phase=event['stage']
        y=next(z for x,z in logs if x==phase)
        pos=event['stage_step'];g=y[pos,who:who+6];j=split[idx,fi];d=hand[idx,fi];c=point[idx,fi];rate=HZ if phase==2 else HZ//4
        a0=idx-min(pos,rate//240);b0=idx+min(len(y)-pos,rate//240+1)
        # Two adjacent control packets, using only solved physical steps.
        nearby=split[a0:b0,fi,7];sat=float(np.float32(.06*240*.9*.30))
        assert abs(-float(j[2]+j[3])-float(g[4])*.001)<2e-6
        local=dict(phase=FRAMES[phase],F123_object_N=y[pos,COLS].tolist(),ring_points=int(j[7]),
             points_min_max=[int(nearby.min()),int(nearby.max())],point_count_changes=int((np.diff(nearby)!=0).sum()),
             near_first_all_step=a0,near_end_all_step=b0,root_bend_rad=float(d[14]),finger_speed_rad_s=float(d[15]),
             root_rate_rad_s=float(d[17]),bend_virtual_Nm=float(c[4]),object_N=float(g[3]),
             fixture_normal_N=float(g[-1]),object_normal_N=float(g[0]),ring_normal_N=float(g[1]),object_max_point_N=float(g[2]),
             ring_tangent_N=float(j[4]),available_tangent_N=float(j[5]),ring_geometry_Nm=-float(j[2]),ring_friction_Nm=-float(j[3]),
             close_drive_Nm=float(dst[idx,fi+3]),near_positive_limit_steps=int((dst[a0:b0,fi+3]==sat).sum()))
        over=a>30.
        edges=np.diff(np.r_[False,over,False].astype(np.int8))
        begin=np.flatnonzero(edges==1);end=np.flatnonzero(edges==-1)
        if len(begin):
            longest=int((end-begin).argmax());n=int(end[longest]-begin[longest])
            sequence=dict(from_step=rec(begin[longest]),to_step=rec(end[longest]-1),ms=n/7.68)
        else:sequence=None
        data.append(dict(finger='F'+str(1+digit),windows=windows,
            above30_ms=int(over.sum())/7.68,longest=sequence,excess30_Ns=float(np.maximum(0.,a-30.).sum()/HZ),
            local=local))
        all_max.append(windows['0']['N'])
    return dict(reader=sha(Path(__file__)),rate_Hz=HZ,early_steps=early,late_steps=bound,actual_steps=steps,frame='F1 F2 F3',
        all=data,peak_N=all_max,max_N=max(all_max),target_is_reference_only=True,
        details='Fingertip vector norm with simultaneous flange. Short samples are held piecewise constant; tick_7680 identifies a common integration grid, not a measurement rate for all stages.')
def full(u,v,t):
    e=u/v/'新策略/联试整程';d=BASE.parent/v/'地面'
    r=e/'整程'/t;meter=r.with_name(t+'-meter');k=d/'整程'/(t+'.json');creds=read(k)
    assert sha(r/'manifest.json')==creds['receipt']['trial_manifest']
    h=read(r/'manifest.json')
    files=['digits.f32'+x for x in ('','.split','.contact','.hand','.fixture')]+['finish/trajectory.csv.forces']
    for name in files:assert sha(r/name)==h[name]
    monitor=read(meter/'summary.json')
    for i,key in enumerate(('transfer','entry','finish')):assert sha(meter/(str(i)+'.f64'))==monitor['stages'][key]['file_sha256']
    out=records(r,meter,r/'finish','trajectory.csv',True)
    assert creds['steps']==out['actual_steps']
    assert np.max(abs(np.array(out['peak_N'])-np.max([x['peak_N'] for x in creds['simultaneous']],0)))<2e-5
    for j,h0 in enumerate(out['all']):
        for duration in ('1','10','100'):
            w=h0['windows'][duration];bound=max(x['mean_peak_N'][duration][j]for x in creds['simultaneous'])
            assert w['N']>=bound-2e-5
            if w['from_step']['stage']==w['to_step']['stage']:assert abs(w['N']-bound)<2e-5
    out.update(trial=sha(r/'manifest.json'),meters=sha(meter/'summary.json'),source=sha(k),version=v,tag=t)
    write(d/'受力全窗'/k.name,out)
    print(t,[(round(x['windows']['0']['N'],3),round(x['windows']['100']['N'],3),x['windows']['0']['highest']['motion'])for x in out['all']])
def demo(u,f):
    for k in (OUT/'短段核对'/f).glob('A_L??_*.json'):
        x=u/'统一闭环/实验'/f/k.stem/'记录'
        z=records(x,x,x,'trace.csv',False)
        assert abs(z['max_N']-max(read(k)['max_N']))<2e-5
        assert np.max(abs(np.array([y['windows']['100']['N']for y in z['all']])-read(k)['mean100_N']))<2e-5
        print(k.stem,*[(round(y['windows']['0']['N'],2),round(y['windows']['100']['N'],2),y['local']['point_count_changes'])for y in z['all']])
if __name__=='__main__':
    assert __debug__
    u=Path(sys.argv[1]).resolve()
    if len(sys.argv)==3:demo(u,sys.argv[2])
    else:full(u,*sys.argv[2:4])
