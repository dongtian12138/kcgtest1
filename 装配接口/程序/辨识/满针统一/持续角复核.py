"""Offline reconstruction of the common-leverage span from recorded
digital inputs. Do not command from the true angle or use these summaries
as feedback. A sample of approach torque comes from the 24-packet mean.
The previous packet's finger estimate is used, matching the controller.
"""
from 进度 import *
from 临界复算 import sources
from 受力全窗 import worst
from 接触扇区 import get as recover_stream
def part(f,j,s):
    q=lines(f/'trace.csv.forces')
    assert q and any(int(x['index'])==j for x in q)
    before=sum(int(r['steps'])for r in q if 0<=int(r['index'])<j)
    n=int(next(x['steps']for x in q if int(x['index'])==j))
    if s==1:return slice(before,before+n)
    assert s==32
    return slice(before//s,(before+n)//s)

def signals(f,j):
    data={}
    for name,w,s in sources:
        a=recover_stream(f.relative_to(D).parts[0],f/name,w)
        if s!=1:
            # A diagnostic can start at a non-packet-aligned hold.
            i=np.searchsorted(a[:,1],[j,j+1])
            arr=a[i[0]:i[1]]
            assert len(arr) and (arr[:,1]==j).all()
        else:
            idf=part(f,j,s);arr=a[idf]
            assert len(arr)==idf.stop-idf.start
        data[name]=arr
    return data
def assess(v,key,j,run_mode):
    pilot=D/v/key;f=pilot/'记录';config=read(pilot/'登记.json');h=sha(pilot/'登记.json')
    q=next(x for x in lines(f/'trace.csv.qualification') if x['turn']==str(j))
    thrust=next(x for x in lines(f/'trace.csv.preload') if x['turn']==str(j))
    z=signals(f,j);g=z['trace.csv.guard'];s=z['trace.csv.sensing'];a=z['2.f64'];y=z['thread.f64']
    assert np.array_equal(g[:,:2],s[:,:2])and np.all(np.diff(g[:,0])==32)
    # This is an audit. Recover the constant unloaded offset by subtracting
    # the recorded final trailing average. No truth-based initial state.
    bias=float(s[-24:,3].mean()-float(thrust['loaded_Nm']))
    service=float(q['reference_Nm'])
    sigma=(service-.55)/3.
    assert sigma>0 and abs(float(q['required_Nm'])-1.676-3.*math.sqrt(2.)*sigma)<1e-8
    torque=np.convolve(s[:,3]-bias,np.ones(24)/24.,'full')[:len(s)]
    residual=g[:,46:49]-.45*g[:,43:46]
    driven=np.r_[False,(residual[:-1].min(1)>3.*sigma/.0236)]
    # No positive interval can be accumulated before the encoder starts.
    # Start-up bridge loads with zero travel have zero span.
    good=driven&(torque>service)&(np.arange(len(s))>=23)
    roll=s[0,5]-s[:,5]
    current=0;span=0.;last=0.;first=None;history=[]
    for i,valid in enumerate(good):
        current=current+1 if valid else 0
        if current==1:start=i
        if current>=24:
            last=roll[i];span=max(span,last-roll[start])
            if i+1==len(s)or not good[i+1]:
                history.append(dict(begin=int(g[start,0]),end=int(g[i,0]),span=last-roll[start],packets=current))
        if span>=2.18-1e-9 and roll[i]-last>=2.18-1e-9 and first is None:
            first=dict(packet=i,age_s=g[i,3],step=int(g[i,0]),prior_deg=last,advance_deg=roll[i],no_share_deg=roll[i]-last)
    # All other quantities are for offline evaluation only.
    F=a[:,[19,13,7]];total=a[:,[20,14,8]].sum(1)*.001
    tick=part(f,j,1)
    split=recover_stream(v,f/'digits.f32.split',24,4)[tick].reshape(-1,3,8)[:,::-1].astype(float)
    assert np.max(abs(-split[:,:,2:4].sum((1,2))-total))<3e-6
    acc=np.cumsum(np.r_[0.,total]);T=(acc[768:]-acc[:-768])/768.
    w=np.argmax(T);selection=slice(w,w+768)
    events=[r for r in lines(f/'trace.csv.events')if int(r['index'])==j]
    a1=dict(base=v,path=key,action=j,policy=run_mode,registration=h,initial=sha(f/f'trace.csv.at_{j}'),start=sha(pilot/'登记.json'),
       algorithm=config['program']['program'],stream={k:hashlib.sha256(memoryview(v0)).hexdigest()for k,v0 in z.items()},
       unloaded_bias_Nm=bias,service_Nm=service,sd_Nm=sigma,max_shared_deg=span,first_after_pitch=first,
       intervals=history,packets=len(g),steps=len(a),sustained_100ms_Nm=T[w],geom_Nm=(-split[selection,:,2].mean(0)).tolist(),
       friction_Nm=(-split[selection,:,3].mean(0)).tolist(),all_measured_N=F.max(0).tolist(),mean_peak_100ms_N=[worst(x,100)[0]for x in F.T],
       votes=events,shoulder_N=y[:,10].max(),begin_mm=y[0,16],end_mm=y[-1,16],motion_deg=roll[-1],
       sleeve_deg=float(np.rad2deg(a[-1,3]-a[0,3])),bearing_pairs=int(y[:,13].min()),permit=bool(int(q['current'])),test_only=True)
    return a1,z
def compare():
    first='同抓/continuous_drive/'
    cases=[('P57',first+mode+'/C_L13_223_'+str(end),223,mode)for mode,end in [('slip_damper',228),('flank_span',243)]]
    a,b=[assess(*x)for x in cases]
    pre={}
    for k in a[1]:
        p,q=a[1][k],b[1][k];n=min(len(p),len(q))
        dif=np.flatnonzero((p[:n].view('u8')!=q[:n].view('u8')).any(1))
        i=int(dif[0])if len(dif)else n
        pre[k]=dict(identical=i,old=len(p),new=len(q),first_columns=np.flatnonzero(p[i]!=q[i]).tolist()if i<n else [])
    assert a[0]['initial']==b[0]['initial']
    assert a[0]['first_after_pitch']==b[0]['first_after_pitch']
    k=pre['trace.csv.guard']['identical'];assert k==a[0]['first_after_pitch']['packet']
    assert pre['trace.csv.guard']['first_columns']==[64,65,66]
    assert pre['2.f64']['identical']==32*(k+1)
    text=dict(diagnostic_only=True,old=a[0],new=b[0],common=pre,script=sha(Path(__file__)))
    write(O/'P57/连续承载角对照.json',text)
    print(k,[(round(z['max_shared_deg'],3),round(z['end_mm'],5),round(z['motion_deg'],2),np.round(z['all_measured_N'],2),len(z['votes']))for z in [a[0],b[0]]])
def prior():
    items=[]
    for v,x,last in [('P55','05',228),('P56','01',213),('P58','03',243)]:
        q,_=assess(v,'试段/monotone_stop/C_L'+x+'_178_'+str(last),178,'monotone_stop')
        print(x,round(q['max_shared_deg'],3),round(q['end_mm'],4),q['first_after_pitch'])
        items.append(q)
    assert len({q['algorithm'] for q in items})==1
    write(O/'P60/三组共同承载角.json',dict(scored=False,script=sha(Path(__file__)),cases=items))
if __name__=='__main__':assert __debug__;prior();compare()
